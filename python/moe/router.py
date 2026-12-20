import numpy as np

from python.core.schema import NeuronMap
from python.core.tokenizer import SPECIAL_TOKENS, Tokenizer


SPECIAL_COUNT = len(SPECIAL_TOKENS)


def _softmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return np.array([], dtype=np.float64)
    values = values - np.max(values)
    exps = np.exp(values)
    total = exps.sum()
    if total <= 0:
        return np.full(len(values), 1.0 / len(values), dtype=np.float64)
    return exps / total


def featurize_prompt(text: str, tokenizer: Tokenizer) -> np.ndarray:
    """Единая BoW-векторизация промпта для обучения и инференса роутера."""
    V = len(tokenizer)
    vec = np.zeros(V, dtype=np.float32)
    ids = [i for i in tokenizer.encode(text) if i >= SPECIAL_COUNT]
    if not ids:
        return vec
    counts = np.bincount(ids, minlength=V).astype(np.float32)
    total = counts.sum()
    if total > 0:
        counts /= total
    return counts


def train_router(
    examples: list[dict],
    tokenizer: Tokenizer,
    neuron_map: NeuronMap,
    epochs: int = 1000,
    lr: float = 0.03,
    l2: float = 1e-4,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    entries = sorted(neuron_map.entries, key=lambda e: e["id"])
    R = len(entries)
    V = len(tokenizer)
    N = len(examples)

    id_to_row = {entry["id"]: row for row, entry in enumerate(entries)}

    X = np.zeros((N, V), dtype=np.float32)
    Y = np.zeros((N, R), dtype=np.float32)

    for i, ex in enumerate(examples):
        X[i] = featurize_prompt(ex["prompt"], tokenizer)
        rows = sorted({id_to_row[rid] for rid in ex["route_ids"] if rid in id_to_row})
        if rows:
            w = 1.0 / len(rows)
            for r in rows:
                Y[i, r] = w

    valid = (Y.sum(axis=1) > 0) & (X.sum(axis=1) > 0)
    X = X[valid]
    Y = Y[valid]
    N = len(X)
    if N == 0:
        raise ValueError("Router has no valid training examples")

    freqs = Y.sum(axis=0)
    active = freqs > 0
    class_weights = np.zeros(R, dtype=np.float32)
    class_weights[active] = N / (active.sum() * freqs[active])
    sample_weights = (Y * class_weights).sum(axis=1)
    sample_weights /= max(sample_weights.mean(), 1e-8)

    if verbose:
        print(f"Router: {N} examples, {R} experts ({int(active.sum())} active), V={V}")

    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, 0.001, (R, V)).astype(np.float32)
    b = np.zeros(R, dtype=np.float32)

    mW = np.zeros_like(W)
    vW = np.zeros_like(W)
    mb = np.zeros_like(b)
    vb = np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(1, epochs + 1):
        logits = X @ W.T + b
        logits -= logits.max(axis=1, keepdims=True)
        exps = np.exp(logits)
        probs = exps / exps.sum(axis=1, keepdims=True)

        loss = -np.sum(np.sum(Y * np.log(probs + 1e-12), axis=1) * sample_weights) / N
        grad_logits = ((probs - Y) * sample_weights[:, None]) / N

        dW = grad_logits.T @ X + l2 * W
        db = grad_logits.sum(axis=0)

        norm = np.sqrt(np.sum(dW * dW) + np.sum(db * db))
        if norm > 5.0:
            scale = 5.0 / norm
            dW *= scale
            db *= scale

        mW = beta1 * mW + (1 - beta1) * dW
        vW = beta2 * vW + (1 - beta2) * (dW * dW)
        mb = beta1 * mb + (1 - beta1) * db
        vb = beta2 * vb + (1 - beta2) * (db * db)

        c1 = 1 - beta1 ** epoch
        c2 = 1 - beta2 ** epoch

        W -= lr * (mW / c1) / (np.sqrt(vW / c2) + eps)
        b -= lr * (mb / c1) / (np.sqrt(vb / c2) + eps)

        if verbose and (epoch == 1 or epoch % 200 == 0 or epoch == epochs):
            preds = probs.argmax(axis=1)
            # Честная multi-label метрика: попал в любую из допустимых меток примера.
            hit = Y[np.arange(N), preds] > 0
            print(f"  router epoch {epoch:4d} loss {loss:.4f} hit@1 {hit.mean():.3f}")

    return W, b


class LinearRouter:
    def __init__(self, W: np.ndarray, b: np.ndarray, tokenizer: Tokenizer, neuron_map: NeuronMap):
        self.W = np.asarray(W, dtype=np.float32)
        self.b = np.asarray(b, dtype=np.float32)
        self.tokenizer = tokenizer
        self.neuron_map = neuron_map
        self.entries = sorted(neuron_map.entries, key=lambda e: e["id"])
        self.expert_ids = np.array([e["id"] for e in self.entries], dtype=np.int32)

    def weights(self, prompt: str, temperature: float = 1.0) -> np.ndarray:
        vec = featurize_prompt(prompt, self.tokenizer)
        if vec.sum() == 0:
            return np.full(len(self.expert_ids), 1.0 / len(self.expert_ids), dtype=np.float64)
        temp = max(float(temperature), 1e-4)
        logits = (self.W @ vec + self.b) / temp
        return _softmax(logits)

    def select_for_message(
        self,
        prompt: str,
        top_k: int = 2,
        temperature: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Выбирает top_k экспертов один раз на всё сообщение и перенормирует их веса."""
        alpha = self.weights(prompt, temperature=temperature)
        k = max(1, min(int(top_k), len(alpha)))
        top_rows = np.argsort(alpha)[::-1][:k]
        selected_ids = self.expert_ids[top_rows]
        selected_w = alpha[top_rows]
        total = selected_w.sum()
        selected_w = selected_w / total if total > 0 else np.full(k, 1.0 / k, dtype=np.float64)
        return selected_ids, selected_w

