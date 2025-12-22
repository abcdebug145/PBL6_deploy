from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .angles import calc_angle

PUSHUP_DOWN_THRESHOLD = 130  # tương đương depth_threshold + 30 (100+30)
PUSHUP_UP_THRESHOLD = 160

logger = logging.getLogger(__name__)


def detect_view(row: dict) -> str:
    """
    Xác định view (left/right) dựa vào visibility của elbow
    """
    left_elbow_v = row.get('left_elbow_v', 0) if isinstance(row, dict) else 0
    right_elbow_v = row.get('right_elbow_v', 0) if isinstance(row, dict) else 0
    return 'left' if left_elbow_v > right_elbow_v else 'right'


def process_stages(df: pd.DataFrame, side: str | None = None, exercise_name: str | None = None) -> pd.DataFrame:
    """
    Tính góc và xác định stage (up/down) cho từng frame.
    Nếu angle và angle_knee_hip_shoulder đã có trong DataFrame (từ frontend),
    thì sử dụng luôn, không tính lại.
    
    Args:
        df: DataFrame chứa keypoints
        side: 'left' hoặc 'right' (nếu None thì tự động detect)
    
    Returns:
        DataFrame đã được thêm cột angle, angle_knee_hip_shoulder, stage
    """
    df = df.copy()
    
    # Kiểm tra xem angle đã có từ frontend chưa
    has_angles_from_frontend = 'angle' in df.columns and 'angle_knee_hip_shoulder' in df.columns
    
    # Tạo cột mới nếu chưa có
    if 'angle' not in df.columns:
        df['angle'] = np.nan
    if 'angle_knee_hip_shoulder' not in df.columns:
        df['angle_knee_hip_shoulder'] = np.nan
    if 'angle_back' not in df.columns:
        df['angle_back'] = np.nan
    df['stage'] = ''

    # Gộp theo video_path
    grouped_by_video = {video_path: group_df for video_path, group_df in df.groupby('video_path')}

    for video_path, group_df in grouped_by_video.items():
        group_df = group_df.sort_index()
        
        exercise_key = (exercise_name or "").lower()
        
        # === Branch BICEP CURL: theo luồng bạn cung cấp (góc, đạo hàm, stage up/down) ===
        if "bicep" in exercise_key:
            # Bảo đảm các cột tồn tại
            for col in ['angle', 'angle_knee_hip_shoulder']:
                if col not in df.columns:
                    df[col] = np.nan

            def _calc_angle_2d(a, b, c):
                if isinstance(a, dict):
                    a_arr = np.array([a['x'], a['y']])
                    b_arr = np.array([b['x'], b['y']])
                    c_arr = np.array([c['x'], c['y']])
                else:
                    a_arr = np.array([a.x, a.y])
                    b_arr = np.array([b.x, b.y])
                    c_arr = np.array([c.x, c.y])
                ab = a_arr - b_arr
                bc = b_arr - c_arr
                denom = np.linalg.norm(ab) * np.linalg.norm(bc)
                if denom == 0:
                    return np.nan
                theta = np.arccos(np.dot(ab, bc) / denom)
                theta = 180 - 180 * theta / np.pi
                return np.round(theta, 2)

            stage = 'DOWN'  # bắt đầu arm extended
            rep_counter = 0
            frame_counter = 0
            curl_threshold = 40
            reset_threshold = 150
            start_threshold = reset_threshold
            ready_for_rep = False

            for idx, row in group_df.iterrows():
                frame_counter += 1

                # Chọn side theo visibility khuỷu tay (mỗi rep)
                current_side = detect_view({
                    'left_elbow_v': row.get('left_elbow_v', 0),
                    'right_elbow_v': row.get('right_elbow_v', 0),
                }) if 'current_side' not in locals() else current_side

                if current_side == 'right':
                    shoulder = {'x': row['right_shoulder_x'], 'y': row['right_shoulder_y']}
                    elbow = {'x': row['right_elbow_x'], 'y': row['right_elbow_y']}
                    wrist = {'x': row['right_wrist_x'], 'y': row['right_wrist_y']}
                    hip = {'x': row['right_hip_x'], 'y': row['right_hip_y']}
                    knee = {'x': row['right_knee_x'], 'y': row['right_knee_y']}
                else:
                    shoulder = {'x': row['left_shoulder_x'], 'y': row['left_shoulder_y']}
                    elbow = {'x': row['left_elbow_x'], 'y': row['left_elbow_y']}
                    wrist = {'x': row['left_wrist_x'], 'y': row['left_wrist_y']}
                    hip = {'x': row['left_hip_x'], 'y': row['left_hip_y']}
                    knee = {'x': row['left_knee_x'], 'y': row['left_knee_y']}

                # Tính góc khuỷu tay và góc hông-gối
                elbow_angle = _calc_angle_2d(shoulder, elbow, wrist)
                hip_angle = _calc_angle_2d(shoulder, hip, knee)
                df.at[idx, 'angle'] = elbow_angle
                df.at[idx, 'angle_wrist_elbow_shoulder'] = elbow_angle
                df.at[idx, 'angle_knee_hip_shoulder'] = hip_angle
                df.at[idx, 'frame_id'] = frame_counter

                # Gate bắt đầu rep
                if elbow_angle >= start_threshold:
                    ready_for_rep = True
                if not ready_for_rep:
                    df.at[idx, 'stage'] = 'DROP'
                    df.at[idx, 'rep_id'] = rep_counter
                    continue

                prev_stage = stage
                # Stage machine
                if elbow_angle < curl_threshold + 30:
                    stage = 'UP'
                if elbow_angle > reset_threshold and prev_stage == 'UP':
                    rep_counter += 1
                    current_side = None
                    stage = 'DOWN'

                df.at[idx, 'stage'] = stage
                df.at[idx, 'rep_id'] = rep_counter

            continue
        
        # === Branch mặc định: curl cũ / push-up ===
        # Khởi tạo stage ban đầu
        stage = 'up'
        
        # Lưu trữ 3 góc gần nhất để phát hiện sự thay đổi hướng (dùng cho curl)
        angle_history = []

        # Push-up: bám sát logic đếm rep mà bạn cung cấp
        rep_counter = 0 if ("push" in (exercise_name or "").lower()) else None
        current_side = None

        for idx, row in group_df.iterrows():
            # Detect side cho từng frame (thay đổi logic xác định side)
            # So sánh visibility của elbow để quyết định dùng bên nào
            if current_side is None:
                current_side = detect_view({
                    'left_elbow_v': row.get('left_elbow_v', 0),
                    'right_elbow_v': row.get('right_elbow_v', 0),
                })

            if current_side == 'right':
                shoulder = _create_point(row, 'right_shoulder')
                elbow = _create_point(row, 'right_elbow')
                wrist = _create_point(row, 'right_wrist')
                knee = _create_point(row, 'right_knee')
                hip = _create_point(row, 'right_hip')
            else:
                shoulder = _create_point(row, 'left_shoulder')
                elbow = _create_point(row, 'left_elbow')
                wrist = _create_point(row, 'left_wrist')
                knee = _create_point(row, 'left_knee')
                hip = _create_point(row, 'left_hip')

            # Tính góc nếu chưa có từ frontend
            if not has_angles_from_frontend or pd.isna(df.at[idx, 'angle']):
                angle = calc_angle(shoulder, elbow, wrist)
                df.at[idx, 'angle'] = angle
            else:
                angle = df.at[idx, 'angle']
            
            if not has_angles_from_frontend or pd.isna(df.at[idx, 'angle_knee_hip_shoulder']):
                angle_knee_hip_shoulder = calc_angle(knee, hip, shoulder)
                df.at[idx, 'angle_knee_hip_shoulder'] = angle_knee_hip_shoulder
            else:
                angle_knee_hip_shoulder = df.at[idx, 'angle_knee_hip_shoulder']

            exercise_key = (exercise_name or "").lower()
            if "push" in exercise_key:
                # Logic push-up: DOWN khi góc < 130 (depth_threshold+30), hoàn thành rep khi từ DOWN lên >160
                prev_stage = stage
                if angle < PUSHUP_DOWN_THRESHOLD:
                    stage = 'DOWN'
                if angle > PUSHUP_UP_THRESHOLD and prev_stage == 'DOWN':
                    rep_counter += 1
                    stage = 'UP'
                    current_side = None  # reset side cho rep mới
                df.at[idx, 'stage'] = stage
                df.at[idx, 'rep_id'] = rep_counter
            else:
                # Mặc định: logic curl với đảo hướng
                angle_history.append(angle)
                if len(angle_history) >= 3:
                    angles = angle_history[-3:]
                    diff1 = angles[1] - angles[0]
                    diff2 = angles[2] - angles[1]
                    if diff1 < 0 and diff2 > 0 and stage == 'up':
                        stage = 'down'
                    elif diff1 > 0 and diff2 < 0 and stage == 'down':
                        stage = 'up'

                df.at[idx, 'stage'] = stage

    return df


def _create_point(row: pd.Series, prefix: str) -> Any:
    """Tạo object point từ row với prefix (ví dụ: 'left_shoulder')"""
    return type('obj', (object,), {
        'x': row[f'{prefix}_x'],
        'y': row[f'{prefix}_y'],
        'z': row[f'{prefix}_z']
    })()


def smooth_stages(df: pd.DataFrame, min_stage_length: int = 4, max_iterations: int = 20) -> pd.DataFrame:
    """
    Làm mượt stage bằng cách loại bỏ stage lạc lõng.
    
    Args:
        df: DataFrame có cột stage
        min_stage_length: Độ dài tối thiểu của stage để không bị coi là lạc lõng
        max_iterations: Số vòng lặp tối đa
    
    Returns:
        DataFrame với stage đã được làm mượt
    """
    df = df.copy()
    grouped_by_video = {video_path: group_df for video_path, group_df in df.groupby('video_path')}
    
    logger.info(f"Đã gom nhóm {len(grouped_by_video)} video")
    
    df['stage_smoothed'] = df['stage'].copy()
    
    total_changes_global = 0
    iteration = 0

    while True:
        iteration += 1
        changes_this_round = 0

        if iteration > max_iterations:
            logger.warning(f"Đạt giới hạn {max_iterations} vòng lặp, dừng lại")
            break

        for video_path, group_df in grouped_by_video.items():
            group_df = group_df.sort_index()
            indices = group_df.index.tolist()
            stage_list = df.loc[indices, 'stage_smoothed'].tolist()

            if len(stage_list) == 0:
                continue

            # Run-length encoding
            runs = []
            current_stage = stage_list[0]
            start_idx = 0
            length = 1

            for i in range(1, len(stage_list)):
                if stage_list[i] == current_stage:
                    length += 1
                else:
                    runs.append((current_stage, start_idx, length))
                    current_stage = stage_list[i]
                    start_idx = i
                    length = 1
            runs.append((current_stage, start_idx, length))

            # Duyệt từng chuỗi để tìm và sửa lạc lõng
            for run_idx in range(len(runs)):
                stage_val, start, length = runs[run_idx]

                if length >= min_stage_length:
                    continue

                # Xác định stage thay thế
                prev_stage = runs[run_idx-1][0] if run_idx > 0 else None
                next_stage = runs[run_idx+1][0] if run_idx < len(runs)-1 else None

                replace_with = None
                if prev_stage is not None and next_stage is not None:
                    if prev_stage == next_stage:
                        replace_with = prev_stage
                elif prev_stage is not None:
                    replace_with = prev_stage
                elif next_stage is not None:
                    replace_with = next_stage

                if replace_with is not None and replace_with != stage_val:
                    for j in range(start, start + length):
                        real_idx = indices[j]
                        df.at[real_idx, 'stage_smoothed'] = replace_with

                    changes_this_round += length
                    video_name = os.path.basename(video_path)
                    logger.debug(
                        f"{video_name}: Đổi {length} frame '{stage_val}' → '{replace_with}' "
                        f"tại vị trí {start}~{start+length-1}"
                    )

        total_changes_global += changes_this_round

        if changes_this_round == 0:
            logger.info(f"Hoàn tất! Không còn stage lạc lõng sau {iteration} vòng lặp.")
            logger.info(f"Tổng cộng đã sửa {total_changes_global} frame lạc lõng")
            break

    # Cập nhật cột stage chính thức
    df['stage'] = df['stage_smoothed'].copy()
    df = df.drop('stage_smoothed', axis=1)

    return df


def add_frame_and_rep_ids(df: pd.DataFrame, exercise_name: str | None = None) -> pd.DataFrame:
    """
    Tính frame_id (thứ tự frame trong từng video) và rep_id (số rep đã hoàn thành).
    
    Args:
        df: DataFrame có cột stage và video_path
    
    Returns:
        DataFrame đã được thêm cột frame_id và rep_id
    """
    df = df.copy()
    if 'frame_id' not in df.columns:
        df['frame_id'] = np.nan
    if 'rep_id' not in df.columns:
        df['rep_id'] = np.nan

    # Với bicep và push-up đã tính rep_id trước đó
    if exercise_name and ("bicep" in exercise_name.lower() or "push" in exercise_name.lower()):
        df['frame_id'] = df['frame_id'].fillna(0).astype(int)
        # Giữ nguyên rep_id đã tính, chỉ điền 0 cho giá trị thiếu
        df['rep_id'] = df['rep_id'].fillna(method='ffill').fillna(0).astype(int)
        return df

    for video_path, group_df in df.groupby('video_path'):
        group_df = group_df.sort_index()
        rep_counter = 0
        prev_stage = None

        for order, idx in enumerate(group_df.index):
            df.at[idx, 'frame_id'] = order

            current_stage = df.at[idx, 'stage']
            if prev_stage == 'down' and current_stage == 'up':
                # Curl default: yêu cầu biên độ góc đủ lớn
                angle = df.at[idx, 'angle'] if 'angle' in df.columns else np.nan
                if pd.notna(angle) and (angle >= 162 or angle < 40):
                    rep_counter += 1

            df.at[idx, 'rep_id'] = rep_counter
            prev_stage = current_stage

    df['frame_id'] = df['frame_id'].astype(int)
    df['rep_id'] = df['rep_id'].astype(int)

    return df

