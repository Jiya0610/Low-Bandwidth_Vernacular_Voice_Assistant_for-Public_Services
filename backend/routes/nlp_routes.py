"""
NLP & Intent Recognition REST API Routes
----------------------------------------
Exposes Objective 2 endpoints without altering Objective 1 voice routes:
  - POST /api/nlp/analyze : Run intent classification + entity extraction + response generation
  - GET  /api/nlp/intents : List supported intents, model status, and evaluation metrics
"""

from __future__ import annotations

import json
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request

from backend.modules.language_processor import SUPPORTED_LANGUAGES


nlp_bp = Blueprint("nlp_api", __name__, url_prefix="/api/nlp")


@nlp_bp.post("/analyze")
def analyze_text():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    language = payload.get("language", "mr")

    if language not in SUPPORTED_LANGUAGES:
        return jsonify({"success": False, "error_message": f"Unsupported language: {language}"}), 400
    if not text:
        return jsonify({"success": False, "error_message": "Text is required."}), 400

    nlp_engine = current_app.extensions["voice_services"].get("objective2_nlp")
    if nlp_engine is None:
        return jsonify({"success": False, "error_message": "Objective 2 NLP engine is not initialized."}), 503

    result = nlp_engine.analyze(text, language=language)
    return jsonify({"success": True, **result.to_dict()})


@nlp_bp.get("/intents")
def list_intents():
    nlp_engine = current_app.extensions["voice_services"].get("objective2_nlp")
    status = nlp_engine.get_status() if nlp_engine else {}

    metrics = None
    models_dir = Path(current_app.config.get("MODELS_DIR", Path(__file__).resolve().parent.parent / "models"))
    metrics_path = models_dir / "intent_eval_metrics.json"
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = None

    return jsonify({"status": status, "evaluation_metrics": metrics})
