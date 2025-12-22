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
                "errors": errors,              # thêm lại cho FE timeline
                "issues": issues,              # mô tả lỗi (nếu cần)
                "num_reps": len(rep_labels),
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
