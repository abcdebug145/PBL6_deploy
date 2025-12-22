from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..exercises.bicep_curl import IMPORTANT_LMS as BICEP_LMS
from ..exercises.pushup import IMPORTANT_LMS as PUSHUP_LMS
from ..utils.mediapipe_landmarks import ALL_LANDMARKS


def get_exercise_config(exercise_name: str) -> dict:
    """
    Trả về config bài tập gồm model_path và important_landmarks.
    """
    config = Config()
    models_dir = config.MODELS_DIR

    exercise_key = (exercise_name or "").lower()

    exercise_config_map = {
        "bicep curl": {
            "model": "biceps_curl_model2.h5",
            "landmarks": BICEP_LMS,
            "label_map": {0: "correct", 1: "arm", 2: "back"},
        },
        "push up": {
            "model": "pushup_model.h5",
            "landmarks": PUSHUP_LMS,
            "label_map": {0: "Correct", 1: "HongCao", 2: "VongLung"},
        },
        "push-up": {
            "model": "pushup_model.h5",
            "landmarks": PUSHUP_LMS,
            "label_map": {0: "Correct", 1: "HongCao", 2: "VongLung"},
        },
        "squat": {
            "model": "squat_model.h5",
            "landmarks": ALL_LANDMARKS,
            # Nhãn squat: correct / lỗi lưng / lỗi độ sâu
            "label_map": {0: "correct", 1: "error_back", 2: "error_depth"},
        },
    }

    # Chuẩn hóa key (ví dụ "Push Up" -> "push up")
    normalized_key = exercise_key.replace("_", " ").replace("-", " ").strip()
    model_key = normalized_key
    if model_key not in exercise_config_map:
        raise ValueError(f"Model not found for exercise: {exercise_name}")

    entry = exercise_config_map[model_key]
    model_path = models_dir / entry["model"]
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    return {
        "model_path": model_path,
        "important_landmarks": entry["landmarks"],
        "label_map": entry.get("label_map"),
    }


def get_model_path(exercise_name: str) -> Path:
    """Giữ tương thích cũ: chỉ trả model_path."""
    return get_exercise_config(exercise_name)["model_path"]


