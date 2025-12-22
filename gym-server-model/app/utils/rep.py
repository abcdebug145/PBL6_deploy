from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def pad_sequences(
    sequences: list[np.ndarray],
    maxlen: int,
    padding: str = "post",
    dtype: str = "float32",
) -> np.ndarray:
    """
    Pad sequences về cùng độ dài (tương tự keras.preprocessing.sequence.pad_sequences).
    """
    if not sequences:
        return np.array([], dtype=dtype)

    num_features = sequences[0].shape[1] if len(sequences[0].shape) > 1 else 1
    num_sequences = len(sequences)
    padded = np.zeros((num_sequences, maxlen, num_features), dtype=dtype)

    for i, seq in enumerate(sequences):
        seq_len = len(seq)
        if seq_len >= maxlen:
            if padding == "post":
                padded[i] = seq[:maxlen]
            else:
                padded[i] = seq[-maxlen:]
        else:
            if padding == "post":
                padded[i, :seq_len] = seq
            else:
                padded[i, -seq_len:] = seq

    return padded


def group_into_reps(
    df: pd.DataFrame,
    max_frames: int | None = None,
    exercise_name: str | None = None,
) -> tuple[np.ndarray, list[int]]:
    """
    Gom các frame thành rep và chuẩn bị cho model predict.
    """
    feature_cols = [
        c
        for c in df.columns
        if c not in ["video_path", "rep_id", "frame_id", "label", "stage"]
    ]
    # Bicep/push-up: bỏ angle nếu có
    if exercise_name and ("push" in exercise_name.lower() or "bicep" in exercise_name.lower()):
        feature_cols = [c for c in feature_cols if not c.startswith("angle")]
    # Squat: chỉ lấy 3 góc knee/hip/back, normalize /180
    if exercise_name and "squat" in exercise_name.lower():
        feature_cols = [
            c for c in ["angle", "angle_knee_hip_shoulder", "angle_back"] if c in df.columns
        ]

    logger.info(f"Tìm thấy {len(feature_cols)} đặc trưng")

    grouped = df.groupby(["video_path", "rep_id"])

    X = []
    rep_ids = []

    for (video_path, rep_id), group in grouped:
        sequence = group[feature_cols].values.astype("float32")
        if exercise_name and "squat" in exercise_name.lower():
            sequence = sequence / 180.0
        X.append(sequence)
        rep_ids.append(rep_id)

    if max_frames is None:
        all_lengths = [len(seq) for seq in X]
        max_frames = max(all_lengths) if all_lengths else 0
        logger.info(f"Auto chọn MAX_FRAMES = {max_frames}")

    if max_frames == 0:
        return np.array([]), []

    X_padded = pad_sequences(X, maxlen=max_frames, padding="post", dtype="float32")
    logger.info(f"Grouped {len(X)} reps, padded to {max_frames} frames, {len(feature_cols)} features.")
    return X_padded, rep_ids


