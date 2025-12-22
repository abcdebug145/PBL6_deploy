from __future__ import annotations

import os
from pathlib import Path


class Config:
    BASE_DIR = Path(__file__).resolve().parent.parent
    MODELS_DIR = BASE_DIR / "models"
    
    # CORS origins
    _cors_origins = os.environ.get("CORS_ORIGINS", "http://localhost:3000")
    CORS_ORIGINS = [
        origin.strip()
        for origin in _cors_origins.split(",")
        if origin.strip()
    ] or ["*"]


