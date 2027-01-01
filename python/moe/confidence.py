from __future__ import annotations

import numpy as np

CONFIDENCE_SCALE = 10.0


def expert_confidence(probs: np.ndarray, scale: float = CONFIDENCE_SCALE) -> float:
    """Confidence эксперта в диапазоне 0..scale на основе normalized entropy."""
    probs = np.asarray(probs, dtype=np.float64)
    total = float(probs.sum())
    if total <= 0.0 or probs.size <= 1:
        return 0.0 if total <= 0.0 else scale

    p = probs / total
    p = p[p > 1e-12]
    if p.size <= 1:
        return scale

    entropy = -float(np.sum(p * np.log(p)))
    max_entropy = float(np.log(probs.size))
    if max_entropy <= 0.0:
        return scale

    confidence = scale * (1.0 - entropy / max_entropy)
    return float(np.clip(confidence, 0.0, scale))
