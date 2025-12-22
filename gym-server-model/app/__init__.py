from flask import Flask
from flask_cors import CORS

from .config import Config


def create_app() -> Flask:
    """
    Flask application factory for Backend Service.
    """
    app = Flask(__name__)
    app.config.from_object(Config)
    
    # CORS configuration
    CORS(
        app,
        resources={r"/api/*": {"origins": app.config["CORS_ORIGINS"]}},
        supports_credentials=False,
        methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
        max_age=3600,
    )
    
    # Register blueprints
    from .routes import api_bp
    app.register_blueprint(api_bp, url_prefix="/api")
    
    return app


