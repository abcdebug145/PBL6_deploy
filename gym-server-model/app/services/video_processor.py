"""
Xử lý video để trích xuất keypoints bằng MediaPipe.
Được hợp nhất từ service MediaPipe cũ để chạy chung backend.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from ..services.exercise_registry import get_exercise_config
from ..utils.angles import calc_angle

logger = logging.getLogger(__name__)


class VideoProcessor:
    """Process video files to extract keypoints using MediaPipe."""

    def __init__(self, exercise_name: str = "Bicep Curl"):
        """
        Initialize VideoProcessor.
        
        Args:
            exercise_name: Name of the exercise (determines which landmarks to extract)
        """
        self.exercise_name = exercise_name
        # Load landmarks từ config bài tập
        try:
            exercise_cfg = get_exercise_config(exercise_name)
            self.important_landmarks = exercise_cfg["important_landmarks"]
        except Exception:
            # fallback: dùng bộ bicep mặc định nếu không tìm thấy
            from ..exercises.bicep_curl import IMPORTANT_LMS as BICEP_LMS
            self.important_landmarks = BICEP_LMS  # pragma: no cover
        
        # Initialize MediaPipe Pose
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def extract_keypoints_from_video(
        self, video_path: str | Path, target_fps: int = 30
    ) -> dict[str, Any]:
        """
        Extract keypoints from video file.
        
        Args:
            video_path: Path to video file
            target_fps: Target FPS for extraction (default: 30)
        
        Returns:
            Dictionary containing:
            - keypoints: List of keypoint rows (each row is a list of values)
            - fps: Actual FPS of the video
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        logger.info(f"Processing video: {video_path}")

        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        # Get video properties
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        logger.info(
            f"Video properties: {video_width}x{video_height}, "
            f"{original_fps:.2f} fps, {total_frames} frames"
        )

        # Calculate frame interval for target FPS
        frame_interval = max(1, int(original_fps / target_fps))

        keypoints = []
        frame_count = 0
        processed_frame_count = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # Process every Nth frame based on target FPS
                if frame_count % frame_interval == 0:
                    # Convert BGR to RGB
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    # Process frame with MediaPipe
                    results = self.pose.process(rgb_frame)

                    if results.pose_landmarks:
                        # Extract keypoints for important landmarks
                        row = []
                        landmarks_dict = {}

                        for lm_name in self.important_landmarks:
                            # Get landmark index from MediaPipe
                            lm_idx = self._get_landmark_index(lm_name)
                            if lm_idx is not None and lm_idx < len(results.pose_landmarks.landmark):
                                landmark = results.pose_landmarks.landmark[lm_idx]
                                row.append(landmark.x)
                                row.append(landmark.y)
                                row.append(landmark.z)
                                row.append(landmark.visibility)

                                landmarks_dict[lm_name] = {
                                    "x": landmark.x,
                                    "y": landmark.y,
                                    "z": landmark.z,
                                    "visibility": landmark.visibility,
                                }
                            else:
                                row.extend([0, 0, 0, 0])
                                landmarks_dict[lm_name] = {
                                    "x": 0,
                                    "y": 0,
                                    "z": 0,
                                    "visibility": 0,
                                }

                        # Calculate angles
                        angle = self._calculate_angle(landmarks_dict)
                        angle_knee_hip_shoulder = self._calculate_angle_knee_hip_shoulder(
                            landmarks_dict
                        )
                        angle_back = self._calculate_back_angle(landmarks_dict)

                        row.append(angle)
                        row.append(angle_knee_hip_shoulder)
                        row.append(angle_back)

                        # Add video_path (filename)
                        row.append(video_path.name)

                        keypoints.append(row)
                        processed_frame_count += 1

                frame_count += 1

        finally:
            cap.release()
            self.pose.close()

        logger.info(
            f"Extracted {processed_frame_count} keypoints from {frame_count} frames "
            f"(target FPS: {target_fps}, original FPS: {original_fps:.2f})"
        )

        return {
            "keypoints": keypoints,
            "fps": target_fps,
        }

    def annotate_video_with_skeleton(
        self, video_path: str | Path, output_path: str | Path | None = None
    ) -> str:
        """
        Annotate video with MediaPipe skeleton and save to output file.
        
        Args:
            video_path: Path to input video file
            output_path: Path to output video file (if None, creates temp file)
        
        Returns:
            Path to annotated video file
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        logger.info(f"Annotating video with skeleton: {video_path}")

        # Create output path if not provided
        if output_path is None:
            import tempfile
            output_path = Path(tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name)
        else:
            output_path = Path(output_path)

        # Create new pose instance for annotation (since previous one was closed)
        pose_annotator = self.mp_pose.Pose(
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30  # Default to 30 if 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(f"Video properties: {width}x{height}, {fps} fps, {total_frames} frames")

        # Create video writer - use H264 codec for better browser compatibility
        # Try different codecs based on what's available
        fourcc_options = ['avc1', 'H264', 'mp4v', 'XVID']
        out = None
        for codec in fourcc_options:
            try:
                fourcc = cv2.VideoWriter_fourcc(*codec)
                out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
                if out.isOpened():
                    logger.info(f"Using codec: {codec} for annotated video")
                    break
                else:
                    if out:
                        out.release()
                    out = None
            except Exception as e:
                logger.warning(f"Failed to use codec {codec}: {e}")
                if out:
                    out.release()
                out = None
                continue
        
        if out is None or not out.isOpened():
            raise ValueError("Could not create video writer with any available codec")

        frame_count = 0

        try:
            keep_frames_only = bool(frame_labels_dict)  # chỉ giữ frame có label nếu có frame_labels
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # Nếu chỉ giữ frame có label và frame hiện tại không có label -> bỏ qua
                if keep_frames_only and frame_count not in frame_labels_dict:
                    frame_count += 1
                    continue

                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Process frame with MediaPipe
                results = pose_annotator.process(rgb_frame)

                # Draw skeleton on frame
                if results.pose_landmarks:
                    # Draw pose landmarks and connections
                    self.mp_drawing.draw_landmarks(
                        frame,
                        results.pose_landmarks,
                        self.mp_pose.POSE_CONNECTIONS,
                        self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                        self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2),
                    )

                # Write frame to output video
                out.write(frame)
                frame_count += 1

        finally:
            cap.release()
            out.release()
            pose_annotator.close()

        logger.info(f"Annotated video saved to: {output_path} ({frame_count} frames)")

        return str(output_path)

    def annotate_video_with_error_skeleton(
        self,
        video_path: str | Path,
        frame_labels: list[dict],
        fps: int = 30,
        output_path: str | Path | None = None,
    ) -> str:
        """
        Annotate video with skeleton, coloring error segments in red.
        
        Args:
            video_path: Path to input video file
            frame_labels: List of frame labels with affected_segments
            fps: FPS of the video
            output_path: Path to output video file (if None, creates temp file)
        
        Returns:
            Path to annotated video file
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        logger.info(f"Annotating video with error skeleton: {video_path}")

        # Create output path if not provided
        if output_path is None:
            import tempfile
            output_path = Path(tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name)
        else:
            output_path = Path(output_path)

        # Create frame_labels lookup by frame index
        frame_labels_dict = {}
        for fl in frame_labels:
            frame_idx = fl.get("frame")
            if frame_idx is not None:
                frame_labels_dict[frame_idx] = fl

        # Create new pose instance
        pose_annotator = self.mp_pose.Pose(
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        # Get video properties
        video_fps = int(cap.get(cv2.CAP_PROP_FPS)) or fps
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(f"Video properties: {width}x{height}, {video_fps} fps, {total_frames} frames")

        # Create video writer
        fourcc_options = ['avc1', 'H264', 'mp4v', 'XVID']
        out = None
        for codec in fourcc_options:
            try:
                fourcc = cv2.VideoWriter_fourcc(*codec)
                out = cv2.VideoWriter(str(output_path), fourcc, video_fps, (width, height))
                if out.isOpened():
                    logger.info(f"Using codec: {codec} for error-annotated video")
                    break
                else:
                    if out:
                        out.release()
                    out = None
            except Exception as e:
                logger.warning(f"Failed to use codec {codec}: {e}")
                if out:
                    out.release()
                out = None
                continue

        if out is None or not out.isOpened():
            raise ValueError("Could not create video writer with any available codec")

        frame_count = 0

        # Define connections for error segments (vẽ cả hai bên)
        ARM_CONNECTIONS = [(15, 13), (13, 11), (16, 14), (14, 12)]
        BACK_CONNECTIONS = [(11, 23), (23, 25), (12, 24), (24, 26)]

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Process frame with MediaPipe
                results = pose_annotator.process(rgb_frame)

                # Draw skeleton on frame
                if results.pose_landmarks:
                    # Get frame label for current frame (frame_count là index frame trong video)
                    current_frame_label = frame_labels_dict.get(frame_count)
                    affected_segments = current_frame_label.get("affected_segments", []) if current_frame_label else []

                    landmarks = results.pose_landmarks.landmark

                    # Draw all connections in green first
                    self.mp_drawing.draw_landmarks(
                        frame,
                        results.pose_landmarks,
                        self.mp_pose.POSE_CONNECTIONS,
                        self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                        self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2),
                    )

                    # Overlay red connections for error segments (vẽ cả hai bên)
                    if "wrist-elbow-shoulder" in affected_segments:
                        for start_idx, end_idx in ARM_CONNECTIONS:
                            if (start_idx < len(landmarks) and end_idx < len(landmarks) and
                                landmarks[start_idx].visibility > 0.5 and landmarks[end_idx].visibility > 0.5):
                                start_point = (
                                    int(landmarks[start_idx].x * width),
                                    int(landmarks[start_idx].y * height),
                                )
                                end_point = (
                                    int(landmarks[end_idx].x * width),
                                    int(landmarks[end_idx].y * height),
                                )
                                cv2.line(frame, start_point, end_point, (0, 0, 255), 3)  # Red, thicker
                                cv2.circle(frame, start_point, 4, (0, 0, 255), -1)
                                cv2.circle(frame, end_point, 4, (0, 0, 255), -1)

                    if "shoulder-hip-knee" in affected_segments:
                        for start_idx, end_idx in BACK_CONNECTIONS:
                            if (start_idx < len(landmarks) and end_idx < len(landmarks) and
                                landmarks[start_idx].visibility > 0.5 and landmarks[end_idx].visibility > 0.5):
                                start_point = (
                                    int(landmarks[start_idx].x * width),
                                    int(landmarks[start_idx].y * height),
                                )
                                end_point = (
                                    int(landmarks[end_idx].x * width),
                                    int(landmarks[end_idx].y * height),
                                )
                                cv2.line(frame, start_point, end_point, (0, 0, 255), 3)  # Red, thicker
                                cv2.circle(frame, start_point, 4, (0, 0, 255), -1)
                                cv2.circle(frame, end_point, 4, (0, 0, 255), -1)

                # Write frame to output video
                out.write(frame)
                frame_count += 1

        finally:
            cap.release()
            out.release()
            pose_annotator.close()

        logger.info(f"Error-annotated video saved to: {output_path} ({frame_count} frames)")

        return str(output_path)

    def _get_landmark_index(self, landmark_name: str) -> int | None:
        """Get MediaPipe landmark index from landmark name."""
        lm = self.mp_pose.PoseLandmark
        landmark_map = {
            "NOSE": lm.NOSE,
            "LEFT_EYE_INNER": lm.LEFT_EYE_INNER,
            "LEFT_EYE": lm.LEFT_EYE,
            "LEFT_EYE_OUTER": lm.LEFT_EYE_OUTER,
            "RIGHT_EYE_INNER": lm.RIGHT_EYE_INNER,
            "RIGHT_EYE": lm.RIGHT_EYE,
            "RIGHT_EYE_OUTER": lm.RIGHT_EYE_OUTER,
            "LEFT_EAR": lm.LEFT_EAR,
            "RIGHT_EAR": lm.RIGHT_EAR,
            "MOUTH_LEFT": lm.MOUTH_LEFT,
            "MOUTH_RIGHT": lm.MOUTH_RIGHT,
            "LEFT_SHOULDER": lm.LEFT_SHOULDER,
            "RIGHT_SHOULDER": lm.RIGHT_SHOULDER,
            "LEFT_ELBOW": lm.LEFT_ELBOW,
            "RIGHT_ELBOW": lm.RIGHT_ELBOW,
            "LEFT_WRIST": lm.LEFT_WRIST,
            "RIGHT_WRIST": lm.RIGHT_WRIST,
            "LEFT_PINKY": lm.LEFT_PINKY,
            "RIGHT_PINKY": lm.RIGHT_PINKY,
            "LEFT_INDEX": lm.LEFT_INDEX,
            "RIGHT_INDEX": lm.RIGHT_INDEX,
            "LEFT_THUMB": lm.LEFT_THUMB,
            "RIGHT_THUMB": lm.RIGHT_THUMB,
            "LEFT_HIP": lm.LEFT_HIP,
            "RIGHT_HIP": lm.RIGHT_HIP,
            "LEFT_KNEE": lm.LEFT_KNEE,
            "RIGHT_KNEE": lm.RIGHT_KNEE,
            "LEFT_ANKLE": lm.LEFT_ANKLE,
            "RIGHT_ANKLE": lm.RIGHT_ANKLE,
            "LEFT_HEEL": lm.LEFT_HEEL,
            "RIGHT_HEEL": lm.RIGHT_HEEL,
            "LEFT_FOOT_INDEX": lm.LEFT_FOOT_INDEX,
            "RIGHT_FOOT_INDEX": lm.RIGHT_FOOT_INDEX,
        }
        return landmark_map.get(landmark_name)

    def _calculate_angle(self, landmarks_dict: dict) -> float:
        """Calculate angle (wrist-elbow-shoulder) based on detected side."""
        # Detect side based on elbow visibility
        left_elbow_v = landmarks_dict.get("LEFT_ELBOW", {}).get("visibility", 0)
        right_elbow_v = landmarks_dict.get("RIGHT_ELBOW", {}).get("visibility", 0)
        side = "left" if left_elbow_v > right_elbow_v else "right"

        if side == "left":
            shoulder = landmarks_dict.get("LEFT_SHOULDER", {})
            elbow = landmarks_dict.get("LEFT_ELBOW", {})
            wrist = landmarks_dict.get("LEFT_WRIST", {})
        else:
            shoulder = landmarks_dict.get("RIGHT_SHOULDER", {})
            elbow = landmarks_dict.get("RIGHT_ELBOW", {})
            wrist = landmarks_dict.get("RIGHT_WRIST", {})

        if (
            shoulder.get("visibility", 0) > 0
            and elbow.get("visibility", 0) > 0
            and wrist.get("visibility", 0) > 0
        ):
            # Create point objects
            shoulder_point = type("obj", (object,), {
                "x": shoulder["x"],
                "y": shoulder["y"],
                "z": shoulder["z"],
            })()
            elbow_point = type("obj", (object,), {
                "x": elbow["x"],
                "y": elbow["y"],
                "z": elbow["z"],
            })()
            wrist_point = type("obj", (object,), {
                "x": wrist["x"],
                "y": wrist["y"],
                "z": wrist["z"],
            })()

            return calc_angle(shoulder_point, elbow_point, wrist_point)

        return 0.0

    def _calculate_angle_knee_hip_shoulder(self, landmarks_dict: dict) -> float:
        """Calculate angle (knee-hip-shoulder)."""
        # Detect side based on elbow visibility
        left_elbow_v = landmarks_dict.get("LEFT_ELBOW", {}).get("visibility", 0)
        right_elbow_v = landmarks_dict.get("RIGHT_ELBOW", {}).get("visibility", 0)
        side = "left" if left_elbow_v > right_elbow_v else "right"

        if side == "left":
            knee = landmarks_dict.get("LEFT_KNEE", {})
            hip = landmarks_dict.get("LEFT_HIP", {})
            shoulder = landmarks_dict.get("LEFT_SHOULDER", {})
        else:
            knee = landmarks_dict.get("RIGHT_KNEE", {})
            hip = landmarks_dict.get("RIGHT_HIP", {})
            shoulder = landmarks_dict.get("RIGHT_SHOULDER", {})

        if (
            knee.get("visibility", 0) > 0
            and hip.get("visibility", 0) > 0
            and shoulder.get("visibility", 0) > 0
        ):
            # Create point objects
            knee_point = type("obj", (object,), {
                "x": knee["x"],
                "y": knee["y"],
                "z": knee["z"],
            })()
            hip_point = type("obj", (object,), {
                "x": hip["x"],
                "y": hip["y"],
                "z": hip["z"],
            })()
            shoulder_point = type("obj", (object,), {
                "x": shoulder["x"],
                "y": shoulder["y"],
                "z": shoulder["z"],
            })()

            return calc_angle(knee_point, hip_point, shoulder_point)

        return 0.0

    def _calculate_back_angle(self, landmarks_dict: dict) -> float:
        """Calculate back angle (vertical-hip-shoulder)."""
        # Pick side based on shoulder/hip visibility
        left_vis = (
            landmarks_dict.get("LEFT_SHOULDER", {}).get("visibility", 0)
            + landmarks_dict.get("LEFT_HIP", {}).get("visibility", 0)
        ) / 2
        right_vis = (
            landmarks_dict.get("RIGHT_SHOULDER", {}).get("visibility", 0)
            + landmarks_dict.get("RIGHT_HIP", {}).get("visibility", 0)
        ) / 2
        if right_vis > left_vis:
            hip = landmarks_dict.get("RIGHT_HIP", {})
            shoulder = landmarks_dict.get("RIGHT_SHOULDER", {})
        else:
            hip = landmarks_dict.get("LEFT_HIP", {})
            shoulder = landmarks_dict.get("LEFT_SHOULDER", {})

        if hip.get("visibility", 0) > 0 and shoulder.get("visibility", 0) > 0:
            hip_point = type("obj", (object,), {"x": hip["x"], "y": hip["y"], "z": hip["z"]})()
            shoulder_point = type("obj", (object,), {"x": shoulder["x"], "y": shoulder["y"], "z": shoulder["z"]})()

            class VerticalPoint:
                def __init__(self, hip_p):
                    self.x = hip_p.x
                    self.y = hip_p.y - 0.3
                    self.z = hip_p.z
                    self.visibility = 1.0

            vertical_point = VerticalPoint(hip_point)
            return calc_angle(vertical_point, hip_point, shoulder_point)

        return 0.0


