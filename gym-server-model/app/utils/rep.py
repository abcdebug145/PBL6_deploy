from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def pad_sequences(sequences: list[np.ndarray], maxlen: int, padding: str = 'post', dtype: str = 'float32') -> np.ndarray:
    """
    Pad sequences để có cùng độ dài (thay thế tensorflow.keras.preprocessing.sequence.pad_sequences).
    
    Args:
        sequences: List các numpy arrays với độ dài khác nhau
        maxlen: Độ dài tối đa (sequences dài hơn sẽ bị truncate)
        padding: 'pre' hoặc 'post' (thêm 0 ở đầu hay cuối)
        dtype: Kiểu dữ liệu của output
    
    Returns:
        Numpy array shape (num_sequences, maxlen, num_features)
    """
    if not sequences:
        return np.array([], dtype=dtype)
    
    # Lấy số features từ sequence đầu tiên
    num_features = sequences[0].shape[1] if len(sequences[0].shape) > 1 else 1
    
    # Tạo array output
    num_sequences = len(sequences)
    padded = np.zeros((num_sequences, maxlen, num_features), dtype=dtype)
    
    for i, seq in enumerate(sequences):
        seq_len = len(seq)
        
        if seq_len >= maxlen:
            # Truncate nếu quá dài
            if padding == 'post':
                padded[i] = seq[:maxlen]
            else:  # pre
                padded[i] = seq[-maxlen:]
        else:
            # Pad nếu quá ngắn
            if padding == 'post':
                padded[i, :seq_len] = seq
            else:  # pre
                padded[i, -seq_len:] = seq
    
    return padded


def group_into_reps(df: pd.DataFrame, max_frames: int | None = None, exercise_name: str | None = None) -> tuple[np.ndarray, list[int]]:
    """
    Gom các frame thành rep và chuẩn bị cho model predict.
    
    Args:
        df: DataFrame đã có frame_id và rep_id
        max_frames: Độ dài tối đa của rep (nếu None thì tự động lấy max)
    
    Returns:
        Tuple (X, rep_ids) với:
        - X: Numpy array shape (num_reps, max_frames, num_features)
        - rep_ids: List các rep_id tương ứng
    """
    # Lấy danh sách các cột đặc trưng (bỏ metadata)
    feature_cols = [
        c for c in df.columns 
        if c not in ['video_path', 'rep_id', 'frame_id', 'label', 'stage']
    ]
    # Với push-up và bicep: chỉ dùng landmarks, bỏ toàn bộ các cột angle*
    if exercise_name and ("push" in exercise_name.lower() or "bicep" in exercise_name.lower()):
        feature_cols = [c for c in feature_cols if not c.startswith('angle')]
    
    logger.info(f"Tìm thấy {len(feature_cols)} đặc trưng")

    # Group theo video_path và rep_id
    grouped = df.groupby(['video_path', 'rep_id'])

    X = []
    rep_ids = []

    for (video_path, rep_id), group in grouped:
        # Lấy sequence các đặc trưng
        sequence = group[feature_cols].values.astype('float32')
        X.append(sequence)
        rep_ids.append(rep_id)

    # Xác định max_frames
    if max_frames is None:
        all_lengths = [len(seq) for seq in X]
        max_frames = max(all_lengths) if all_lengths else 0
        logger.info(f"Auto chọn MAX_FRAMES = {max_frames}")

    if max_frames == 0:
        return np.array([]), []

    # Padding
    logger.info(f"Padding dữ liệu về độ dài cố định: {max_frames} frames...")
    X_padded = pad_sequences(X, maxlen=max_frames, padding='post', dtype='float32')

    logger.info(f"Grouped {len(X)} reps, padded to {max_frames} frames, {len(feature_cols)} features.")
    return X_padded, rep_ids

