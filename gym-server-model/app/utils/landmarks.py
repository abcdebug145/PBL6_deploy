from __future__ import annotations

from typing import Any


def generate_headers(
    important_landmarks: list[str],
    include_label: bool = True,
    include_angles: bool = True,
) -> list[str]:
    """
    Generate headers cho CSV dựa trên danh sách landmarks quan trọng.
    
    Args:
        important_landmarks: Danh sách tên landmarks quan trọng
        include_label: Có bao gồm cột 'label' không (default: True)
    
    Returns:
        List các header columns
    """
    headers = []
    for lm in important_landmarks:
        headers += [
            f"{lm.lower()}_x",
            f"{lm.lower()}_y",
            f"{lm.lower()}_z",
            f"{lm.lower()}_v"
        ]
    
    # Thêm các góc (angle, angle_knee_hip_shoulder, angle_back) - frontend có thể tính sẵn
    if include_angles:
        headers = headers + ["angle", "angle_knee_hip_shoulder", "angle_back"]
    
    if include_label:
        headers = headers + ["label", "video_path"]
    else:
        headers = headers + ["video_path"]
    return headers

