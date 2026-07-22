"""Independent adjacent-mode joint posterior and switch probability."""

import numpy as np


def joint_and_switch(previous: np.ndarray, transition: np.ndarray, likelihood: np.ndarray) -> tuple[np.ndarray, float]:
    joint = np.asarray(previous, dtype=np.float64)[:, None] * np.asarray(transition, dtype=np.float64)
    joint *= np.asarray(likelihood, dtype=np.float64)[None, :]
    joint /= joint.sum()
    return joint, float(1.0 - np.trace(joint))

