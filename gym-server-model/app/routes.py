from __future__ import annotations

import base64
import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from flask import Blueprint, current_app, jsonify, request
from werkzeug.exceptions import BadRequest
from werkzeug.utils import secure_filename

from .services.exercise_registry import get_model_path, get_exercise_config
from .services.keypoint_processor import KeypointProcessor
from .services.model_predictor import ModelPredictor
from .services.video_processor import VideoProcessor

api_bp = Blueprint("api", __name__)
logger = logging.getLogger(__name__)


@api_bp.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "ok", "service": "gym-backend"})


@api_bp.route("/extract-keypoints", methods=["POST"])
def extract_keypoints():
    """
    Trích xuất keypoints từ video (MediaPipe) - gộp chung backend.
    """
    if "video" not in request.files:
        raise BadRequest("No video file provided")

    video_file = request.files["video"]
    if video_file.filename == "":
        raise BadRequest("No video file selected")

    exercise_name = request.args.get("exercise")
    if not exercise_name:
        raise BadRequest("Exercise query parameter is required")

    try:
        logger.info(f"Received video upload: {video_file.filename} for exercise: {exercise_name}")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            video_file.save(tmp_file.name)
            tmp_video_path = tmp_file.name

        try:
            processor = VideoProcessor(exercise_name=exercise_name)
            result = processor.extract_keypoints_from_video(tmp_video_path)

            logger.info(
                f"Extracted {len(result['keypoints'])} keypoints from video: {video_file.filename}"
            )

            return jsonify({
                "keypoints": result["keypoints"],
                "fps": result["fps"],
                "video_filename": secure_filename(video_file.filename),
            }), 200

        finally:
            try:
                Path(tmp_video_path).unlink()
            except Exception as e:
                logger.warning(f"Failed to delete temp file {tmp_video_path}: {e}")

    except Exception as e:
        logger.error(f"Error extracting keypoints: {str(e)}", exc_info=True)
        raise BadRequest(f"Failed to extract keypoints: {str(e)}")


@api_bp.route("/analyze-video", methods=["POST"])
def analyze_video():
    """
    Một API duy nhất: nhận video, trích keypoints, xử lý + predict và trả kết quả (kèm video annotate nếu có).
    """
    if "video" not in request.files:
        raise BadRequest("No video file provided")

    video_file = request.files["video"]
    if video_file.filename == "":
        raise BadRequest("No video file selected")

    exercise_name = request.args.get("exercise")
    if not exercise_name:
        raise BadRequest("Exercise query parameter is required")

    try:
        logger.info(f"Analyze-video upload: {video_file.filename} for exercise: {exercise_name}")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            video_file.save(tmp_file.name)
            tmp_video_path = tmp_file.name

        annotated_video_base64 = None

        try:
            # 1) Extract keypoints
            vp = VideoProcessor(exercise_name=exercise_name)
            kp_result = vp.extract_keypoints_from_video(tmp_video_path)
            keypoints = kp_result["keypoints"]
            fps = kp_result["fps"]

            # 2) Process keypoints + staging + reps
            exercise_cfg = get_exercise_config(exercise_name)
            model_path = exercise_cfg["model_path"]
            label_map = exercise_cfg.get("label_map")

            predictor = ModelPredictor(model_path, label_map=label_map)

            model_input_shape = predictor.model.input_shape
            max_frames = model_input_shape[1] if len(model_input_shape) >= 2 else None

            processor = KeypointProcessor(exercise_name=exercise_name, fps=fps, max_frames=max_frames)
            result = processor.process_keypoints(keypoints, video_file.filename)

            # 3) Predict
            errors = []
            issues = []
            rep_labels = []
            frame_labels = []

            if result['num_reps'] > 0:
                try:
                    predictions = predictor.predict_with_confidence(result['X'])

                    df = result['df']
                    fps_out = result['fps']

                    logger.info(f"Model predicted {len(predictions)} rep(s) for exercise={exercise_name}")

                    for pred in predictions:
                        rep_id = pred['rep_id']
                        label = pred['label']
                        confidence = pred['confidence']

                        rep_frames = df[df['rep_id'] == rep_id]
                        if len(rep_frames) == 0:
                            continue

                        frame_ids = rep_frames['frame_id'].values
                        frame_start = int(frame_ids.min())
                        frame_end = int(frame_ids.max())

                        time_start = frame_start / fps_out
                        time_end = frame_end / fps_out

                        rep_label_entry = {
                            "rep_id": rep_id,
                            "rep_number": rep_id,  # bắt đầu từ 0
                            "label": label,
                            "confidence": round(confidence, 3),
                            "frame_start": frame_start,
                            "frame_end": frame_end,
                            "time_start": round(time_start, 3),
                            "time_end": round(time_end, 3),
                            "num_frames": len(frame_ids),
                        }
                        rep_labels.append(rep_label_entry)

                        affected_segments = []
                        if label in ['arm']:
                            affected_segments = ["wrist-elbow-shoulder"]
                        elif label in ['back']:
                            affected_segments = ["shoulder-hip-knee"]
                        elif label in ['arm_back', 'back_arm']:
                            affected_segments = ["wrist-elbow-shoulder", "shoulder-hip-knee"]
                        elif label in ['HongCao', 'VongLung', 'Correct']:
                            # Push-up lỗi/và cả Correct: tô shoulder-hip-knee (Correct sẽ không hiển thị do lọc ở FE)
                            affected_segments = ["shoulder-hip-knee"]
                        elif label in ['error_depth', 'error_back']:
                            affected_segments = ["shoulder-hip-knee"]

                        error_entry = {
                            "frame": frame_start,
                            "label": label,
                            "time": round(time_start, 3),
                            "confidence": round(confidence, 3),
                            "rep_id": rep_id,
                            "affected_segments": affected_segments,
                        }
                        errors.append(error_entry)

                        issue_entry = {
                            "time": round(time_start, 3),
                            "description": f"Rep {rep_id + 1}: Phát hiện lỗi {label} (độ tin cậy: {confidence:.1%})",
                        }
                        issues.append(issue_entry)

                        for frame_id in frame_ids:
                            frame_label_data = {
                                "frame": int(frame_id),
                                "label": label,
                                "time": round(frame_id / fps_out, 3),
                            }
                            if label not in ['correct', 'Correct']:
                                frame_label_data["affected_segments"] = affected_segments
                            frame_labels.append(frame_label_data)

                    rep_labels.sort(key=lambda x: x['rep_id'])
                    logger.info(f"Predictions completed: {len(errors)} error(s), {len(rep_labels)} rep(s) labeled")

                except Exception as pred_error:
                    logger.error(f"Error during prediction: {str(pred_error)}", exc_info=True)
                    errors.append({"message": f"Model prediction failed: {str(pred_error)}"})

            is_bicep = "bicep" in exercise_name.lower()
            skip_video = request.args.get("no_video") == "true"

            # 4) Annotate video nếu có frame_labels (có thể tắt bằng no_video=true)
            if frame_labels and not skip_video:
                try:
                    annotated_video_path = vp.annotate_video_with_error_skeleton(tmp_video_path, frame_labels, fps)
                    if Path(annotated_video_path).exists():
                        with open(annotated_video_path, 'rb') as f:
                            video_data = f.read()
                            annotated_video_base64 = base64.b64encode(video_data).decode('utf-8')
                        try:
                            Path(annotated_video_path).unlink()
                        except Exception as e:
                            logger.warning(f"Failed to delete annotated video temp file {annotated_video_path}: {e}")
                except Exception as ann_error:
                    logger.warning(f"Annotate video failed: {str(ann_error)}")

            response_payload = {
                "exercise": exercise_name,
                "fps": float(result.get('fps', fps)),
                "rep_labels": rep_labels,      # label theo rep
                "frame_labels": frame_labels,  # label theo frame (để vẽ)
                "num_reps": result.get('num_reps', 0),
                "video_filename": secure_filename(video_file.filename),
            }

            if annotated_video_base64 and not skip_video:
                response_payload["annotated_video"] = {
                    "base64": annotated_video_base64,
                    "content_type": "video/mp4",
                }

            return jsonify(response_payload), 200

        finally:
            try:
                Path(tmp_video_path).unlink()
            except Exception as e:
                logger.warning(f"Failed to delete temp file {tmp_video_path}: {e}")

    except Exception as e:
        logger.error(f"Error analyzing video: {str(e)}", exc_info=True)
        raise BadRequest(f"Failed to analyze video: {str(e)}")


@api_bp.route("/extract-keypoints-realtime", methods=["POST"])
def extract_keypoints_realtime():
    """
    Trích xuất keypoints từ frames realtime (base64 image).
    """
    exercise_name = request.args.get("exercise")
    if not exercise_name:
        raise BadRequest("Exercise query parameter is required")

    data = request.get_json()
    if not data or "frames" not in data:
        raise BadRequest("Missing 'frames' in request data")

    frames = data["frames"]
    if not frames or len(frames) == 0:
        raise BadRequest("No frames provided")

    try:
        logger.info(f"Received {len(frames)} frames for real-time processing: {exercise_name}")

        import cv2
        import numpy as np

        processor = VideoProcessor(exercise_name=exercise_name)
        keypoints = []

        for frame_data in frames:
            try:
                image_data = frame_data.get("image", "")
                if not image_data or not image_data.startswith("data:image"):
                    continue

                base64_data = image_data.split(",")[1]
                image_bytes = base64.b64decode(base64_data)

                nparr = np.frombuffer(image_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if frame is None:
                    continue

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = processor.pose.process(rgb_frame)

                if results.pose_landmarks:
                    row = []
                    landmarks_dict = {}

                    for lm_name in processor.important_landmarks:
                        lm_idx = processor._get_landmark_index(lm_name)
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
                            landmarks_dict[lm_name] = {"x": 0, "y": 0, "z": 0, "visibility": 0}

                    angle = processor._calculate_angle(landmarks_dict)
                    angle_knee_hip_shoulder = processor._calculate_angle_knee_hip_shoulder(landmarks_dict)

                    row.append(angle)
                    row.append(angle_knee_hip_shoulder)
                    row.append("realtime_camera.mp4")

                    keypoints.append(row)
                else:
                    num_features = len(processor.important_landmarks) * 4 + 2 + 1
                    keypoints.append([0] * num_features)

            except Exception as frame_error:
                logger.warning(f"Error processing frame: {str(frame_error)}")
                continue

        logger.info(f"Extracted {len(keypoints)} keypoints from {len(frames)} frames")

        return jsonify({
            "keypoints": keypoints,
            "fps": 30.0,
        }), 200

    except Exception as e:
        logger.error(f"Error extracting keypoints from real-time frames: {str(e)}", exc_info=True)
        raise BadRequest(f"Failed to extract keypoints: {str(e)}")


@api_bp.route("/annotate-video-with-errors", methods=["POST"])
def annotate_video_with_errors():
    """
    Annotate video with skeleton + highlight lỗi (đỏ).
    """
    if "video" not in request.files:
        raise BadRequest("No video file provided")

    video_file = request.files["video"]
    if video_file.filename == "":
        raise BadRequest("No video file selected")

    frame_labels = []
    fps = 30

    if "frame_labels" in request.form:
        import json
        try:
            frame_labels = json.loads(request.form["frame_labels"])
        except Exception as e:
            logger.warning(f"Failed to parse frame_labels from FormData: {e}")

    if not frame_labels:
        data = request.get_json(silent=True) or {}
        frame_labels = data.get("frame_labels", [])
        fps = data.get("fps", 30)

    if "fps" in request.form:
        try:
            fps = float(request.form["fps"])
        except Exception:
            pass

    if not frame_labels:
        raise BadRequest("frame_labels is required (in FormData as 'frame_labels' JSON string or in request body)")

    try:
        logger.info(f"Received video annotation request: {video_file.filename} with {len(frame_labels)} frame labels")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            video_file.save(tmp_file.name)
            tmp_video_path = tmp_file.name

        try:
            processor = VideoProcessor()
            annotated_video_path = processor.annotate_video_with_error_skeleton(
                tmp_video_path, frame_labels, fps
            )

            if not Path(annotated_video_path).exists():
                raise FileNotFoundError(f"Annotated video file not created: {annotated_video_path}")

            file_size = Path(annotated_video_path).stat().st_size
            if file_size == 0:
                raise ValueError(f"Annotated video file is empty: {annotated_video_path}")

            logger.info(f"Error-annotated video created: {annotated_video_path} ({file_size} bytes)")

            with open(annotated_video_path, 'rb') as f:
                video_data = f.read()
                video_base64 = base64.b64encode(video_data).decode('utf-8')

            try:
                Path(annotated_video_path).unlink()
            except Exception as e:
                logger.warning(f"Failed to delete annotated video temp file {annotated_video_path}: {e}")

            return jsonify({
                "annotated_video": {
                    "base64": video_base64,
                    "content_type": "video/mp4",
                },
            }), 200

        finally:
            try:
                Path(tmp_video_path).unlink()
            except Exception as e:
                logger.warning(f"Failed to delete temp file {tmp_video_path}: {e}")

    except Exception as e:
        logger.error(f"Error annotating video with errors: {str(e)}", exc_info=True)
        raise BadRequest(f"Failed to annotate video: {str(e)}")


@api_bp.route("/process-keypoints", methods=["POST"])
def process_keypoints():
    """
    Process keypoints endpoint.
    Accepts keypoints data from MediaPipe service and processes them.
    """
    # Get exercise name from query parameter
    exercise_name = request.args.get("exercise")
    if not exercise_name:
        raise BadRequest("Exercise query parameter is required.")

    # Get JSON data
    data = request.get_json()
    if not data:
        raise BadRequest("Missing JSON data")

    keypoints_data = data.get("keypoints")
    if not keypoints_data:
        raise BadRequest("Missing 'keypoints' in request data")

    video_filename = data.get("video_filename", "uploaded_video.mp4")

    try:
        logger.info(
            f"Received keypoints from MediaPipe service: {len(keypoints_data)} frames for exercise: {exercise_name}"
        )

        # Load model để lấy max_frames từ input shape
        exercise_cfg = get_exercise_config(exercise_name)
        model_path = exercise_cfg["model_path"]
        label_map = exercise_cfg.get("label_map")
        predictor = ModelPredictor(model_path, label_map=label_map)
        
        # Lấy max_frames từ model input shape (ví dụ: (None, 90, 46) -> 90)
        model_input_shape = predictor.model.input_shape
        max_frames = model_input_shape[1] if len(model_input_shape) >= 2 else None
        
        if max_frames is None:
            logger.warning("Không thể lấy max_frames từ model, sử dụng None (auto)")
        else:
            logger.info(f"Sử dụng MAX_FRAMES = {max_frames} từ model input shape")
        
        # Process keypoints: convert to DataFrame, calculate stages, group into reps
        processor = KeypointProcessor(exercise_name=exercise_name, fps=30, max_frames=max_frames)
        result = processor.process_keypoints(keypoints_data, video_filename)

        logger.info(
            f"Keypoints processed: {result['num_reps']} rep(s) detected, "
            f"{result['max_frames']} max frames, {result['num_features']} features"
        )

        # Load model and predict
        errors = []
        issues = []
        rep_labels = []
        frame_labels = []  # Frame-level labels để vẽ skeleton màu đỏ

        if result['num_reps'] > 0:
            try:
                # Predict using already loaded model
                predictions = predictor.predict_with_confidence(result['X'])

                # Convert predictions to errors/issues format expected by frontend
                df = result['df']
                fps = result['fps']

                for pred in predictions:
                    rep_id = pred['rep_id']
                    label = pred['label']
                    confidence = pred['confidence']

                    # Find frames for this rep
                    rep_frames = df[df['rep_id'] == rep_id]
                    if len(rep_frames) == 0:
                        continue

                    # Get frame_id range for this rep
                    frame_ids = rep_frames['frame_id'].values
                    frame_start = int(frame_ids.min())
                    frame_end = int(frame_ids.max())

                    # Calculate time from frame_id and fps
                    time_start = frame_start / fps
                    time_end = frame_end / fps

                    # Tạo entry cho rep_labels
                    rep_label_entry = {
                        "rep_id": rep_id,
                        "rep_number": rep_id,  # bắt đầu từ 0
                        "label": label,
                        "confidence": round(confidence, 3),
                        "frame_start": frame_start,
                        "frame_end": frame_end,
                        "time_start": round(time_start, 3),
                        "time_end": round(time_end, 3),
                        "num_frames": len(frame_ids),
                    }
                    rep_labels.append(rep_label_entry)

                    # Xác định affected_segments dựa trên label
                    affected_segments = []
                    if label == 'arm':
                        affected_segments = ["wrist-elbow-shoulder"]
                    elif label == 'back':
                        affected_segments = ["shoulder-hip-knee"]
                    elif label in ['arm_back', 'back_arm']:  # Nếu có label kết hợp
                        affected_segments = ["wrist-elbow-shoulder", "shoulder-hip-knee"]

                    # Create error entry (chỉ tạo cho rep lỗi, nhưng vẫn giữ rep_label cho tất cả)
                    error_entry = {
                        "frame": frame_start,
                        "label": label,
                        "time": round(time_start, 3),
                        "confidence": round(confidence, 3),
                        "rep_id": rep_id,
                        "affected_segments": affected_segments,
                    }
                    errors.append(error_entry)

                    # Create issue entry
                    issue_entry = {
                        "time": round(time_start, 3),
                        "description": f"Rep {rep_id + 1}: Phát hiện lỗi {label} (độ tin cậy: {confidence:.1%})",
                    }
                    issues.append(issue_entry)

                    # Tạo frame_labels cho tất cả frames trong rep này (kể cả correct)
                    for frame_id in frame_ids:
                        frame_label_data = {
                            "frame": int(frame_id),
                            "label": label,
                            "time": round(frame_id / fps, 3),
                        }
                        # Chỉ thêm affected_segments nếu có lỗi
                        if label != 'correct':
                            frame_label_data["affected_segments"] = affected_segments
                        frame_labels.append(frame_label_data)

                # Sắp xếp rep_labels theo rep_id
                rep_labels.sort(key=lambda x: x['rep_id'])

                logger.info(f"Predictions completed: {len(errors)} error(s) found, {len(rep_labels)} rep(s) labeled")

            except Exception as pred_error:
                logger.error(f"Error during prediction: {str(pred_error)}", exc_info=True)
                errors.append({
                    "message": f"Model prediction failed: {str(pred_error)}"
                })

        # Prepare response payload - trả về rep và frame_labels để vẽ skeleton
        response_payload = {
            "exercise": exercise_name,
            "fps": float(result['fps']),
            "rep_labels": rep_labels,
            "frame_labels": frame_labels,  # Frame-level labels với affected_segments
            "num_reps": result['num_reps'],
        }

        return jsonify(response_payload), 200

    except Exception as e:
        logger.error(f"Error processing keypoints: {str(e)}", exc_info=True)
        raise BadRequest(f"Failed to process keypoints: {str(e)}")


@api_bp.route("/predict", methods=["POST"])
def predict():
    """
    Predict endpoint.
    Receives processed data (X array) and returns predictions.
    """
    try:
        data = request.get_json()
        if not data:
            raise BadRequest("Missing JSON data")
        
        # Get exercise name
        exercise_name = data.get("exercise")
        if not exercise_name:
            raise BadRequest("Missing 'exercise' in request data")
        
        # Get X array (reps data)
        X_data = data.get("X")
        if X_data is None:
            raise BadRequest("Missing 'X' in request data")
        
        # Convert to numpy array
        X = np.array(X_data, dtype=np.float32)
        
        logger.info(f"Received prediction request for {exercise_name}: {len(X)} rep(s)")
        
        # Get model path and load
        try:
            model_path = get_model_path(exercise_name)
            logger.info(f"Model path: {model_path} (type: {type(model_path)})")
            predictor = ModelPredictor(model_path)
        except Exception as model_error:
            logger.error(f"Error loading model: {str(model_error)}", exc_info=True)
            raise BadRequest(f"Model loading failed: {str(model_error)}")
        
        # Predict
        try:
            predictions = predictor.predict_with_confidence(X)
        except Exception as pred_error:
            logger.error(f"Error during prediction: {str(pred_error)}", exc_info=True)
            raise BadRequest(f"Prediction failed: {str(pred_error)}")
        
        return jsonify({
            "exercise": exercise_name,
            "predictions": predictions,
            "num_reps": len(predictions)
        }), 200
        
    except Exception as e:
        logger.error(f"Error in prediction: {str(e)}", exc_info=True)
        raise BadRequest(f"Prediction failed: {str(e)}")


