"""Independent row-softmax action-conditioned transition."""

import numpy as np


def action_transition(base: np.ndarray, residual: np.ndarray) -> np.ndarray:
    logits = np.log(np.asarray(base, dtype=np.float64)) + np.asarray(residual, dtype=np.float64)
    logits -= logits.max(axis=-1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=-1, keepdims=True)


def forward_kl(conditioned: np.ndarray, base: np.ndarray) -> float:
    p = np.asarray(conditioned, dtype=np.float64)
    q = np.asarray(base, dtype=np.float64)
    return float(np.sum(p * (np.log(p) - np.log(q)), axis=-1).mean())

