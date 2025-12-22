from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..exercises.bicep_curl import IMPORTANT_LMS
from ..services.exercise_registry import get_exercise_config
from ..utils.landmarks import generate_headers
from ..utils.rep import group_into_reps
from ..utils.stage import add_frame_and_rep_ids, process_stages, smooth_stages

logger = logging.getLogger(__name__)


class KeypointProcessor:
    """Process keypoints data from frontend keypoints stream."""

    def __init__(
        self,
        exercise_name: str | None = None,
        important_landmarks: list[str] | None = None,
        fps: int = 30,
        max_frames: int | None = None,
    ):
        self.exercise_name = exercise_name
        if important_landmarks is not None:
            self.important_landmarks = important_landmarks
        elif exercise_name:
            try:
                cfg = get_exercise_config(exercise_name)
                self.important_landmarks = cfg["important_landmarks"]
            except Exception:
                self.important_landmarks = IMPORTANT_LMS
        else:
            self.important_landmarks = IMPORTANT_LMS
        self.fps = fps
        self.max_frames = max_frames

    def process_keypoints(
        self, keypoints_data: list[list[float]], video_filename: str
    ) -> dict[str, Any]:
        """
        Process keypoints data from frontend keypoints stream.
        
        Args:
            keypoints_data: List of keypoint rows, each row is [x, y, z, v, ...] + video_path
            video_filename: Name of the video file
        
        Returns:
            Dictionary with processed data
        """
        logger.info(f"Bắt đầu xử lý {len(keypoints_data)} keypoints từ frontend")

        # Convert keypoints to DataFrame
        # Bỏ các cột góc cho bicep và push-up; chỉ giữ landmarks + video_path
        include_angles = True
        if self.exercise_name and ("bicep" in self.exercise_name.lower() or "push" in self.exercise_name.lower()):
            include_angles = False
        headers = generate_headers(self.important_landmarks, include_label=False, include_angles=include_angles)
        expected_len = len(headers)

        # Chuẩn hóa số cột: bicep/push-up chỉ nhận landmarks + video_path (không góc)
        cleaned_rows = []
        for idx, row in enumerate(keypoints_data):
            if len(row) < expected_len:
                raise ValueError(
                    f"Row {idx} thiếu dữ liệu: cần {expected_len} giá trị, nhận {len(row)}. "
                    "Bicep/push-up chỉ cần landmarks ×4 (_x,_y,_z,_v) + video_path; không gửi góc."
                )
            if len(row) > expected_len:
                logger.warning(
                    f"Row {idx} dư {len(row) - expected_len} giá trị; sẽ cắt bớt để khớp header."
                )
                row = row[:expected_len]
            cleaned_rows.append(row)

        df = pd.DataFrame(cleaned_rows, columns=headers)

        logger.info(f"Created DataFrame with {len(df)} rows and {len(df.columns)} columns")

        # Process stages, smooth (trừ push-up/bicep), add frame/rep IDs
        df = process_stages(df, exercise_name=self.exercise_name)
        # Bỏ smooth cho push-up, bicep
        if not (self.exercise_name and ("push" in self.exercise_name.lower() or "bicep" in self.exercise_name.lower())):
            df = smooth_stages(df)
        df = add_frame_and_rep_ids(df, exercise_name=self.exercise_name)

        # Loại bỏ các frame không thuộc rep (rep_id NaN hoặc stage BELOW_THRESH)
        df_group = df.copy()
        if 'rep_id' in df_group.columns:
            df_group = df_group[df_group['rep_id'].notna()]
        if 'stage' in df_group.columns:
            df_group = df_group[~df_group['stage'].isin(['BELOW_THRESH', 'DROP'])]

        # Group into reps
        X, rep_ids = group_into_reps(df_group, max_frames=self.max_frames, exercise_name=self.exercise_name)

        num_reps = len(X)
        logger.info(f"Hoàn tất! Phát hiện {num_reps} rep(s)")

        return {
            'df': df_group,
            'X': X,
            'rep_ids': rep_ids,
            'fps': self.fps,
            'num_reps': num_reps,
            'max_frames': X.shape[1] if len(X) > 0 else 0,
            'num_features': X.shape[2] if len(X) > 0 else 0,
        }

