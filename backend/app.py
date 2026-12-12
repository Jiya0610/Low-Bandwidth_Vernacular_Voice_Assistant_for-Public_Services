"""
Flask Application Entrypoint
----------------------------
Initializes the modular STT, Language Processor, TTS, and Conversation Manager
services and registers the /api voice routes.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify
from flask_cors import CORS

from backend.modules.application_manager import ApplicationManager
from backend.modules.conversation_manager import ConversationManager
from backend.modules.database import DatabaseManager
from backend.modules.language_processor import LanguageProcessor
from backend.modules.nlp_processor import NLPProcessor
from backend.modules.pdf_generator import PDFGenerator
from backend.modules.scheme_manager import SchemeManager
from backend.modules.speech_to_text import SpeechToTextEngine
from backend.modules.text_to_speech import TextToSpeechEngine
from backend.routes.application_routes import application_bp
from backend.routes.nlp_routes import nlp_bp
from backend.routes.scheme_routes import scheme_bp
from backend.routes.voice_routes import voice_bp


load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def create_app(test_config: dict | None = None) -> Flask:
    """Application factory for the Vernacular Voice Assistant backend."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max audio upload
    if test_config:
        app.config.update(test_config)

    CORS(app, resources={r"/api/*": {"origins": "*"}})

    cache_dir = Path(app.config.get("TTS_CACHE_DIR", Path(__file__).resolve().parent / "cache" / "tts"))
    models_dir = Path(app.config.get("MODELS_DIR", Path(__file__).resolve().parent / "models"))
    generated_forms_dir = Path(
        app.config.get("GENERATED_FORMS_DIR", Path(__file__).resolve().parent / "generated_forms")
    )

    db_manager = app.config.get("DB_MANAGER") or DatabaseManager(app.config.get("DATABASE_URL"))
    db_manager.init_db_and_seed()
    scheme_manager = SchemeManager(db_manager)
    pdf_generator = PDFGenerator(output_dir=generated_forms_dir)
    application_manager = ApplicationManager(db_manager, scheme_manager, pdf_generator)

    language_processor = app.config.get("NLP_SERVICE") or LanguageProcessor()
    objective2_nlp = app.config.get("OBJECTIVE2_NLP_SERVICE") or NLPProcessor(models_dir=models_dir)
    if app.config.get("NLP_SERVICE") is None:
        language_processor.register_service_handler(objective2_nlp.as_service_handler())

    app.extensions["voice_services"] = {
        "stt": app.config.get("STT_SERVICE") or SpeechToTextEngine(models_dir=models_dir),
        "nlp": language_processor,
        "objective2_nlp": objective2_nlp,
        "tts": app.config.get("TTS_SERVICE") or TextToSpeechEngine(cache_dir=cache_dir, models_dir=models_dir),
        "conv": app.config.get("CONV_SERVICE") or ConversationManager(),
        "db": db_manager,
        "scheme_manager": scheme_manager,
        "application_manager": application_manager,
    }

    app.register_blueprint(voice_bp)
    app.register_blueprint(nlp_bp)
    app.register_blueprint(scheme_bp)
    app.register_blueprint(application_bp)

    @app.get("/")
    def index():
        return jsonify(
            {
                "service": "Low-Bandwidth Vernacular Voice Assistant for Public Services",
                "objective": "Objectives 1, 2 & 3: Voice Interaction + NLP + Automated Form Filling",
                "health_endpoint": "/api/health",
                "database_backend": db_manager.backend_type,
            }
        )

    return app


if __name__ == "__main__":
    application = create_app()
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    application.run(host=host, port=port, debug=debug)
