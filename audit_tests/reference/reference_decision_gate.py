"""Independent F23-F28 lexicographic decision gate."""

import numpy as np


def decision_gate(short: np.ndarray, collision: np.ndarray, long: np.ndarray, rules: np.ndarray, q: np.ndarray, epsilon_h: float, p_max: float, epsilon_l: float, rule_tolerance: float) -> dict[str, object]:
    short = np.asarray(short, dtype=np.float64)
    collision = np.asarray(collision, dtype=np.float64)
    long = np.asarray(long, dtype=np.float64)
    rules = np.asarray(rules, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    short_mask = (short <= epsilon_h) & (collision <= p_max)
    long_mask = long <= epsilon_l
    safe = short_mask & long_mask
    normalized = np.maximum.reduce((short / epsilon_h, collision / p_max, long / epsilon_l))
    if safe.any():
        safe_indices = np.flatnonzero(safe)
        minimum_rule = rules[safe_indices].min()
        eligible = safe_indices[rules[safe_indices] <= minimum_rule + rule_tolerance]
        selected = int(eligible[np.argmax(q[eligible])])
    else:
        eligible = np.asarray([], dtype=np.int64)
        selected = int(np.argmin(normalized))
    return {"short": short_mask, "long": long_mask, "safe": safe, "eligible": eligible, "normalized": normalized, "selected": selected}
