from __future__ import annotations

import numpy as np
from typing import Any


def calc_angle(a: Any, b: Any, c: Any) -> float:
    """
    Tính góc giữa 3 điểm a, b, c (góc tại điểm b).
    Hỗ trợ cả object có thuộc tính x,y và dict {"x","y"} (hoặc sequence [x,y]).
    """
    def to_xy(p: Any) -> np.ndarray:
        if isinstance(p, dict):
            if "x" in p and "y" in p:
                return np.array([p.get("x", 0), p.get("y", 0)])
            if 0 in p and 1 in p:
                return np.array([p[0], p[1]])
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            return np.array([p[0], p[1]])
        return np.array([getattr(p, "x", 0), getattr(p, "y", 0)])

    a = to_xy(a)
    b = to_xy(b)
    c = to_xy(c)

    ab = np.subtract(a, b)
    bc = np.subtract(b, c)
    
    # A.B = |A||B|cos(x) where x is the angle b/w A and B
    theta = np.arccos(np.dot(ab, bc) / np.multiply(np.linalg.norm(ab), np.linalg.norm(bc)))
    theta = 180 - 180 * theta / np.pi
    return np.round(theta, 2)

