from __future__ import annotations

import numpy as np
from typing import Any


def calc_angle(a: Any, b: Any, c: Any) -> float:
    """
    Tính góc giữa 3 điểm a, b, c (góc tại điểm b).
    
    Args:
        a: Điểm đầu (có thuộc tính x, y)
        b: Điểm giữa (đỉnh góc)
        c: Điểm cuối (có thuộc tính x, y)
    
    Returns:
        Góc tính bằng độ (0-180)
    """
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])

    ab = np.subtract(a, b)
    bc = np.subtract(b, c)
    
    # A.B = |A||B|cos(x) where x is the angle b/w A and B
    theta = np.arccos(np.dot(ab, bc) / np.multiply(np.linalg.norm(ab), np.linalg.norm(bc)))
    theta = 180 - 180 * theta / np.pi
    return np.round(theta, 2)

