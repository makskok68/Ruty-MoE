from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np

from python.core.tokenizer import UNK_ID, Tokenizer


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)


def featurize_prompt(text: str, tokenizer: Tokenizer) -> np.ndarray:
    vocab_size = len(tokenizer.vocab)
    vec = np.zeros((vocab_size,), dtype=np.float32)
    ids = [i for i in tokenizer.encode(text) if i != UNK_ID]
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
    epochs: int = 120,
    lr: float = 0.05,
    l2: float = 1e-4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    vocab_size = len(tokenizer.vocab)
    num_experts = len(expert_names)
    name_to_id: Dict[str, int] = {name: i for i, name in enumerate(expert_names)}

    X_rows: List[np.ndarray] = []
    Y_rows: List[np.ndarray] = []
    class_counts = np.zeros((num_experts,), dtype=np.float32)

    for ex in examples:
        prompt = str(ex.get("prompt") or ex.get("text") or "").strip()
        if not prompt:
            continue
        route = ex.get("route") or []
        if isinstance(route, str):
            route = [route]
        targets = [name_to_id[r] for r in route if r in name_to_id]
        if not targets:
            continue

        x = featurize_prompt(prompt, tokenizer)
        y = np.zeros((num_experts,), dtype=np.float32)
        for tid in targets:
            y[tid] = 1.0
            class_counts[tid] += 1.0
        y /= float(len(targets))

        X_rows.append(x)
        Y_rows.append(y)

    if not X_rows:
        return (
            np.zeros((vocab_size, num_experts), dtype=np.float32),
            np.zeros((num_experts,), dtype=np.float32),
        )

    X = np.vstack(X_rows).astype(np.float32)
    Y = np.vstack(Y_rows).astype(np.float32)
    n = float(X.shape[0])

    # Обратно-пропорциональные веса классов, чтобы редкие домены не терялись
    inv_freq = np.where(class_counts > 0, n / (num_experts * class_counts), 1.0)
    sample_w = (Y @ inv_freq).astype(np.float32)
    sample_w = sample_w / np.maximum(sample_w.mean(), 1e-6)

    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, 0.01, size=(vocab_size, num_experts)).astype(np.float32)
    b = np.zeros((num_experts,), dtype=np.float32)

    mW = np.zeros_like(W)
    vW = np.zeros_like(W)
    mb = np.zeros_like(b)
    vb = np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for ep in range(1, epochs + 1):
        logits = X @ W + b
        probs = _softmax(logits)

        diff = (probs - Y) * (sample_w[:, None] / n)
        gW = X.T @ diff + l2 * W
        gb = diff.sum(axis=0)

        mW = beta1 * mW + (1.0 - beta1) * gW
        vW = beta2 * vW + (1.0 - beta2) * (gW * gW)
        mb = beta1 * mb + (1.0 - beta1) * gb
        vb = beta2 * vb + (1.0 - beta2) * (gb * gb)

        b1_corr = 1.0 - beta1**ep
        b2_corr = 1.0 - beta2**ep
        W -= lr * (mW / b1_corr) / (np.sqrt(vW / b2_corr) + eps)
        b -= lr * (mb / b1_corr) / (np.sqrt(vb / b2_corr) + eps)

    preds = np.argmax(X @ W + b, axis=1)
    hits = sum(1 for i, p in enumerate(preds) if Y[i, p] > 0)
    acc = hits / float(len(preds))
    dt = time.perf_counter() - t0
    print(
        f"Router trained: params={W.size + b.size} | hit@1={acc:.3f} | "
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
        x = featurize_prompt(prompt, self.tokenizer)
        logits = (x @ self.W + self.b) / max(float(temperature), 1e-6)
        k = max(1, min(int(top_k), len(self.expert_names)))

        top_idx = np.argsort(logits)[::-1][:k]
        top_weights = _softmax(logits[top_idx])

        return [
            (int(idx), self.expert_names[int(idx)], float(w))
            for idx, w in zip(top_idx, top_weights)
        ]

