from __future__ import annotations

import numpy as np
import pandas as pd

# === Helpers ===


def calc_angle(a, b, c) -> float:
    """
    Tính góc tại điểm b được tạo bởi 3 điểm a-b-c (2D).
    a, b, c: object có thuộc tính x, y hoặc dict {'x','y'} (hoặc sequence [x,y]).
    """
    def to_xy(p):
        if isinstance(p, dict):
            if "x" in p and "y" in p:
                return np.array([p.get("x", 0), p.get("y", 0)])
            # nếu dict không có x/y, thử key 0/1
            if 0 in p and 1 in p:
                return np.array([p[0], p[1]])
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            return np.array([p[0], p[1]])
        return np.array([getattr(p, "x", 0), getattr(p, "y", 0)])

    a_point = to_xy(a)
    b_point = to_xy(b)
    c_point = to_xy(c)

    ab = np.subtract(a_point, b_point)
    bc = np.subtract(b_point, c_point)

    denom = np.linalg.norm(ab) * np.linalg.norm(bc)
    if denom == 0:
        return np.nan

    theta = np.arccos(np.dot(ab, bc) / denom)
    theta = 180 - 180 * theta / np.pi

    return np.round(theta, 2)


def detect_view(row: pd.Series) -> str:
    """Xác định view (left/right) dựa vào visibility của elbow."""
    left_elbow_v = row.get("left_elbow_v", 0)
    right_elbow_v = row.get("right_elbow_v", 0)
    return "left" if left_elbow_v > right_elbow_v else "right"


# === Core bicep rep processing ===


def process_video_reps(
    video_df: pd.DataFrame,
    curl_threshold: float = 40,
    reset_threshold: float = 150,
    start_threshold: float | None = 165,
    debug: bool = False,
) -> pd.DataFrame:
    """
    Xử lý một video để xác định rep bicep dựa trên góc khuỷu tay.
    """
    video_df = video_df.copy().sort_index()
    start_threshold = reset_threshold if start_threshold is None else start_threshold

    # Khởi tạo các cột mới
    for col in [
        "angle",
        "angle_wrist_elbow_shoulder",
        "angle_shoulder_hip_knee",
        "stage",
        "rep_id",
        "frame_id",
    ]:
        if col not in video_df.columns:
            video_df[col] = np.nan

    stage = "DOWN"  # arm extended
    current_side = None
    rep_counter = 0
    frame_count = 0
    ready_for_rep = False

    for idx, row in video_df.iterrows():
        frame_count += 1

        # Xác định side cho rep mới
        if current_side is None:
            current_side = detect_view(row)
            if debug:
                print(f"[Frame {frame_count}] Side detected: {current_side}")

        # Lấy landmarks theo side
        if current_side == "right":
            shoulder = {"x": row["right_shoulder_x"], "y": row["right_shoulder_y"]}
            elbow = {"x": row["right_elbow_x"], "y": row["right_elbow_y"]}
            wrist = {"x": row["right_wrist_x"], "y": row["right_wrist_y"]}
            hip = {"x": row["right_hip_x"], "y": row["right_hip_y"]}
            knee = {"x": row["right_knee_x"], "y": row["right_knee_y"]}
        else:
            shoulder = {"x": row["left_shoulder_x"], "y": row["left_shoulder_y"]}
            elbow = {"x": row["left_elbow_x"], "y": row["left_elbow_y"]}
            wrist = {"x": row["left_wrist_x"], "y": row["left_wrist_y"]}
            hip = {"x": row["left_hip_x"], "y": row["left_hip_y"]}
            knee = {"x": row["left_knee_x"], "y": row["left_knee_y"]}

        # Tính góc
        elbow_angle = calc_angle(shoulder, elbow, wrist)
        hip_angle = calc_angle(shoulder, hip, knee)

        video_df.at[idx, "angle"] = elbow_angle
        video_df.at[idx, "angle_wrist_elbow_shoulder"] = elbow_angle
        video_df.at[idx, "angle_shoulder_hip_knee"] = hip_angle
        video_df.at[idx, "frame_id"] = frame_count

        # Gate bắt đầu rep
        if elbow_angle >= start_threshold:
            ready_for_rep = True
        if not ready_for_rep:
            video_df.at[idx, "stage"] = "DROP"
            video_df.at[idx, "rep_id"] = rep_counter
            continue

        prev_stage = stage

        # Stage lên
        if elbow_angle < curl_threshold + 30:
            stage = "UP"
            if debug and prev_stage != "UP":
                print(f"[Frame {frame_count}] ✓ Entered UP stage (angle: {elbow_angle:.1f}°)")

        # Hoàn thành rep khi từ UP về DOWN
        if elbow_angle > reset_threshold and prev_stage == "UP":
            rep_counter += 1
            if debug:
                print(f"[Frame {frame_count}] 🎯 REP {rep_counter} COMPLETED! (angle: {elbow_angle:.1f}°)")
            current_side = None
            stage = "DOWN"

        video_df.at[idx, "stage"] = stage
        video_df.at[idx, "rep_id"] = rep_counter

    # Loại frame DROP
    video_df = video_df[video_df["stage"] != "DROP"]
    return video_df


# === API used by KeypointProcessor ===


def process_stages(df: pd.DataFrame, exercise_name: str | None = None, **kwargs) -> pd.DataFrame:
    """
    Bọc process theo bài tập. Hiện hỗ trợ bicep curl theo logic trên.
    """
    exercise_key = (exercise_name or "").lower()
    if "bicep" in exercise_key:
        return process_video_reps(df)
    if "push" in exercise_key:
        # Logic push-up dựa trên góc khuỷu tay (UP/DOWN) với ngưỡng depth/reset.
        depth_threshold = 100
        reset_threshold = 160

        df = df.copy().sort_index()
        for col in ["angle", "angle_wrist_elbow_shoulder", "stage", "rep_id", "frame_id"]:
            if col not in df.columns:
                df[col] = np.nan

        stage = "UP"
        current_side = None
        rep_counter = 0
        frame_counter = 0

        for idx, row in df.iterrows():
            frame_counter += 1

            # Xác định side cho rep mới
            if current_side is None:
                current_side = detect_view(row)

            # Chọn landmarks theo side
            if current_side == "right":
                shoulder = {"x": row["right_shoulder_x"], "y": row["right_shoulder_y"]}
                elbow = {"x": row["right_elbow_x"], "y": row["right_elbow_y"]}
                wrist = {"x": row["right_wrist_x"], "y": row["right_wrist_y"]}
            else:
                shoulder = {"x": row["left_shoulder_x"], "y": row["left_shoulder_y"]}
                elbow = {"x": row["left_elbow_x"], "y": row["left_elbow_y"]}
                wrist = {"x": row["left_wrist_x"], "y": row["left_wrist_y"]}

            # Tính góc khuỷu tay
            elbow_angle = calc_angle(shoulder, elbow, wrist)
            df.at[idx, "angle"] = elbow_angle
            df.at[idx, "angle_wrist_elbow_shoulder"] = elbow_angle
            df.at[idx, "frame_id"] = frame_counter

            prev_stage = stage

            if elbow_angle < depth_threshold + 30:
                stage = "DOWN"

            if elbow_angle > reset_threshold and prev_stage == "DOWN":
                rep_counter += 1
                current_side = None
                stage = "UP"

            df.at[idx, "stage"] = stage
            df.at[idx, "rep_id"] = rep_counter

        return df
    if "squat" in exercise_key:
        df = df.copy().sort_index()
        for col in ["angle", "angle_knee_hip_shoulder", "angle_back", "stage", "rep_id", "frame_id"]:
            if col not in df.columns:
                df[col] = np.nan

        stage = None
        current_side = None
        rep_counter = 0
        frame_counter = 0
        up_threshold = 165
        down_threshold = 145
        start_threshold = up_threshold
        ready_for_rep = False

        class VerticalPoint:
            def __init__(self, hip_point):
                self.x = hip_point["x"]
                self.y = hip_point["y"] - 0.3
                self.z = hip_point.get("z", 0)

        for idx, row in df.iterrows():
            frame_counter += 1

            if current_side is None:
                current_side = detect_view(row)

            if current_side == "right":
                shoulder = {"x": row["right_shoulder_x"], "y": row["right_shoulder_y"]}
                hip = {"x": row["right_hip_x"], "y": row["right_hip_y"], "z": row.get("right_hip_z", 0)}
                knee = {"x": row["right_knee_x"], "y": row["right_knee_y"], "z": row.get("right_knee_z", 0)}
                ankle = {"x": row["right_ankle_x"], "y": row["right_ankle_y"], "z": row.get("right_ankle_z", 0)}
            else:
                shoulder = {"x": row["left_shoulder_x"], "y": row["left_shoulder_y"]}
                hip = {"x": row["left_hip_x"], "y": row["left_hip_y"], "z": row.get("left_hip_z", 0)}
                knee = {"x": row["left_knee_x"], "y": row["left_knee_y"], "z": row.get("left_knee_z", 0)}
                ankle = {"x": row["left_ankle_x"], "y": row["left_ankle_y"], "z": row.get("left_ankle_z", 0)}

            vertical_point = VerticalPoint(hip)

            knee_angle = calc_angle(hip, knee, ankle)
            hip_angle = calc_angle(shoulder, hip, knee)
            back_angle = calc_angle(vertical_point, hip, shoulder)

            df.at[idx, "angle"] = knee_angle
            df.at[idx, "angle_knee_hip_shoulder"] = hip_angle
            df.at[idx, "angle_back"] = back_angle
            df.at[idx, "frame_id"] = frame_counter

            if knee_angle >= start_threshold:
                ready_for_rep = True
            if not ready_for_rep:
                df.at[idx, "stage"] = "DROP"
                df.at[idx, "rep_id"] = rep_counter
                continue

            if stage is None:
                stage = "up" if knee_angle > up_threshold else "down" if knee_angle < down_threshold else "up"
                df.at[idx, "stage"] = stage
                df.at[idx, "rep_id"] = rep_counter
                continue

            prev_stage = stage
            new_stage = stage
            if knee_angle > up_threshold:
                new_stage = "up"
            elif knee_angle < down_threshold:
                new_stage = "down"

            if new_stage != stage:
                if stage == "down" and new_stage == "up":
                    rep_counter += 1
                    current_side = None
                stage = new_stage

            df.at[idx, "stage"] = stage
            df.at[idx, "rep_id"] = rep_counter

        df = df[df["stage"] != "DROP"]
        return df
    # Bài khác: trả về nguyên trạng, stage empty
    df = df.copy()
    if "stage" not in df.columns:
        df["stage"] = ""
    if "rep_id" not in df.columns:
        df["rep_id"] = 0
    if "frame_id" not in df.columns:
        df["frame_id"] = range(len(df))
    return df


def smooth_stages(df: pd.DataFrame, *args, **kwargs) -> pd.DataFrame:
    """Placeholder: không làm mượt."""
    return df


def add_frame_and_rep_ids(df: pd.DataFrame, exercise_name: str | None = None) -> pd.DataFrame:
    """
    Placeholder: dữ liệu đã có frame_id/rep_id từ process_stages.
    """
    return df


