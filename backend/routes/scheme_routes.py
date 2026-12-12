"""
Government Scheme REST API Routes
---------------------------------
  - GET /api/schemes              : List available schemes in selected language
  - GET /api/schemes/<scheme_id>  : Get scheme details and ordered questions
"""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request


scheme_bp = Blueprint("scheme_api", __name__, url_prefix="/api/schemes")


@scheme_bp.get("")
def list_schemes():
    language = request.args.get("language", "mr")
    scheme_mgr = current_app.extensions["voice_services"]["scheme_manager"]
    return jsonify({"schemes": scheme_mgr.list_schemes(language=language)})


@scheme_bp.get("/<scheme_id>")
def get_scheme(scheme_id: str):
    language = request.args.get("language", "mr")
    scheme_mgr = current_app.extensions["voice_services"]["scheme_manager"]
    scheme = scheme_mgr.get_scheme(scheme_id, language=language)
    if not scheme:
        return jsonify({"error": f"Scheme '{scheme_id}' not found."}), 404
    return jsonify({"scheme": scheme})
