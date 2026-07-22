"""Independent F11 asymmetric ship-domain calculation."""

import numpy as np


def domain_distance(local_x: float, local_y: float, fore: float, aft: float, port: float, starboard: float) -> float:
    radius_x = fore if local_x >= 0.0 else aft
    # F11 explicitly assigns positive local-y to starboard.
    radius_y = starboard if local_y >= 0.0 else port
    return float(np.sqrt((local_x / radius_x) ** 2 + (local_y / radius_y) ** 2))


def intrusion(local_x: float, local_y: float, fore: float, aft: float, port: float, starboard: float) -> float:
    return float(np.clip(1.0 - domain_distance(local_x, local_y, fore, aft, port, starboard), 0.0, 1.0))

