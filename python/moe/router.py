
from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np

from python.core.tokenizer import UNK_ID, Tokenizer


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-values))


def featurize_prompt(
    text: str,
    tokenizer: Tokenizer,
) -> np.ndarray:
    vocab_size = len(tokenizer.vocab)
    vec = np.zeros((vocab_size,), dtype=np.float32)

    ids = [
        i for i in tokenizer.encode(text)
        if i != UNK_ID
    ]

    if not ids:
        return vec

    for i in ids:
        vec[i] += 1.0

    vec /= float(len(ids))
    return vec


def train_router(
    examples: List[dict],
    tokenizer: Tokenizer,
    expert_names: List[str],
    epochs: int = 512,
    lr: float = 0.05,
    l2: float = 1e-4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:

    t0 = time.perf_counter()

    vocab_size = len(tokenizer.vocab)
    num_experts = len(expert_names)

    name_to_id: Dict[str, int] = {
        name: i for i, name in enumerate(expert_names)
    }

    X_rows: List[np.ndarray] = []
    Y_rows: List[np.ndarray] = []

    class_counts = np.zeros(
        (num_experts,),
        dtype=np.float32,
    )

    # Подготовка обучающих данных
    for ex in examples:
        prompt = str(
            ex.get("prompt") or ex.get("text") or ""
        ).strip()

        if not prompt:
            continue

        route = ex.get("route") or []

        if isinstance(route, str):
            route = [route]

        targets = [
            name_to_id[r]
            for r in route
            if r in name_to_id
        ]

        if not targets:
            continue

        x = featurize_prompt(prompt, tokenizer)

        # Multi-hot: каждый нужный эксперт получает 1.0
        y = np.zeros(
            (num_experts,),
            dtype=np.float32,
        )

        for tid in set(targets):
            y[tid] = 1.0
            class_counts[tid] += 1.0

        X_rows.append(x)
        Y_rows.append(y)

    if not X_rows:
        return (
            np.zeros(
                (vocab_size, num_experts),
                dtype=np.float32,
            ),
            np.zeros(
                (num_experts,),
                dtype=np.float32,
            ),
        )

    X = np.vstack(X_rows).astype(np.float32)
    Y = np.vstack(Y_rows).astype(np.float32)

    n = float(X.shape[0])

    # Балансировка редких классов
    inv_freq = np.where(
        class_counts > 0,
        n / (num_experts * np.maximum(class_counts, 1.0)),
        1.0,
    ).astype(np.float32)

    # Вес каждого примера
    sample_w = (Y @ inv_freq).astype(np.float32)

    sample_w /= max(float(sample_w.mean()), 1e-6)

    rng = np.random.default_rng(seed)

    W = rng.normal(
        0.0,
        0.01,
        size=(vocab_size, num_experts),
    ).astype(np.float32)

    b = np.zeros(
        (num_experts,),
        dtype=np.float32,
    )

    # Adam
    mW = np.zeros_like(W)
    vW = np.zeros_like(W)

    mb = np.zeros_like(b)
    vb = np.zeros_like(b)

    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    # Обучение
    for ep in range(1, epochs + 1):

        logits = X @ W + b
        probs = _sigmoid(logits)

        # Multi-label BCE gradient
        diff = (
            (probs - Y)
            * (sample_w[:, None] / n)
        )

        gW = X.T @ diff + l2 * W
        gb = diff.sum(axis=0)

        # Adam moments
        mW = beta1 * mW + (1.0 - beta1) * gW
        vW = beta2 * vW + (1.0 - beta2) * (gW * gW)

        mb = beta1 * mb + (1.0 - beta1) * gb
        vb = beta2 * vb + (1.0 - beta2) * (gb * gb)

        # Bias correction
        b1_corr = 1.0 - beta1 ** ep
        b2_corr = 1.0 - beta2 ** ep

        # Update weights
        W -= lr * (
            (mW / b1_corr)
            / (np.sqrt(vW / b2_corr) + eps)
        )

        b -= lr * (
            (mb / b1_corr)
            / (np.sqrt(vb / b2_corr) + eps)
        )

    # Метрики на обучающем наборе
    logits = X @ W + b
    probs = _sigmoid(logits)

    top1 = np.argmax(probs, axis=1)

    hits = sum(
        1
        for i, pred in enumerate(top1)
        if Y[i, pred] > 0
    )

    hit_at_1 = hits / float(len(Y))

    # Precision@K и Recall@K
    k = min(2, num_experts)

    top_k = np.argsort(
        probs,
        axis=1,
    )[:, -k:]

    precision_sum = 0.0
    recall_sum = 0.0

    for i, selected in enumerate(top_k):
        true_ids = np.flatnonzero(Y[i] > 0)

        if len(selected):
            correct = sum(
                1 for idx in selected
                if Y[i, idx] > 0
            )

            precision_sum += correct / len(selected)
            recall_sum += correct / max(len(true_ids), 1)

    precision_at_k = precision_sum / len(Y)
    recall_at_k = recall_sum / len(Y)

    dt = time.perf_counter() - t0

    print(
        f"Router trained: params={W.size + b.size} | "
        f"hit@1={hit_at_1:.3f} | "
        f"precision@{k}={precision_at_k:.3f} | "
        f"recall@{k}={recall_at_k:.3f} | "
        f"epochs={epochs} | time={dt:.2f}s"
    )

    return W, b


class LinearRouter:

    def __init__(
        self,
        W: np.ndarray,
        b: np.ndarray,
        expert_names: List[str],
        tokenizer: Tokenizer,
    ) -> None:

        self.W = W.astype(np.float32)
        self.b = b.astype(np.float32)

        self.expert_names = list(expert_names)
        self.tokenizer = tokenizer

    def select_for_message(
        self,
        prompt: str,
        top_k: int = 2,
        temperature: float = 1.0,
    ) -> List[Tuple[int, str, float]]:

        x = featurize_prompt(
            prompt,
            self.tokenizer,
        )

        logits = (
            x @ self.W + self.b
        ) / max(float(temperature), 1e-6)

        scores = _sigmoid(logits)

        k = max(
            1,
            min(int(top_k), len(self.expert_names)),
        )

        top_idx = np.argsort(scores)[::-1][:k]

        return [
            (
                int(idx),
                self.expert_names[int(idx)],
                float(scores[idx]),
            )
            for idx in top_idx
        ]

