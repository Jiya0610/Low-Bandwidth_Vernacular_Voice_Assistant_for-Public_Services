"""
Application Form-Filling & PDF REST API Routes
----------------------------------------------
  - POST /api/applications/start
  - GET  /api/applications
  - GET  /api/applications/<application_id>
  - POST /api/applications/<application_id>/answer
  - PUT  /api/applications/<application_id>/fields/<field_name>
  - POST /api/applications/<application_id>/review
  - POST /api/applications/<application_id>/save-draft
  - GET  /api/applications/<application_id>/pdf
"""

from __future__ import annotations

import logging
import tempfile

from flask import Blueprint, current_app, jsonify, request, send_file

from backend.utils.audio_processing import (
    cleanup_temp_dir,
    preprocess_and_validate_audio,
)


logger = logging.getLogger(__name__)

application_bp = Blueprint("application_api", __name__, url_prefix="/api/applications")


def _services():
    ext = current_app.extensions["voice_services"]
    return (
        ext["stt"],
        ext["objective2_nlp"],
        ext["tts"],
        ext["application_manager"],
    )


def _tts_url(tts_engine, text: str, language: str) -> str | None:
    if not text:
        return None
    res = tts_engine.synthesize(text, language=language, use_cache=True)
    return f"/api/audio/{res.filename}" if res.success and res.filename else None


@application_bp.get("")
def list_applications():
    _, _, _, app_mgr = _services()
    language = request.args.get("language", "mr")
    user_id = request.args.get("user_id")
    return jsonify({"applications": app_mgr.list_applications(user_id=user_id, language=language)})


@application_bp.post("/start")
def start_application():
    _, _, tts, app_mgr = _services()
    payload = request.get_json(silent=True) or {}
    scheme_id = payload.get("scheme_id") or payload.get("scheme_code") or "pm_kisan"
    language = payload.get("language", "mr")
    user_id = payload.get("user_id", "anonymous_citizen")

    try:
        app_state = app_mgr.start_application(scheme_id, language=language, user_id=user_id)
    except ValueError as exc:
        return jsonify({"success": False, "error_message": str(exc)}), 400

    first_q = app_state.get("current_question")
    prompt = first_q["question"] if first_q else ""
    audio_url = _tts_url(tts, prompt, app_state["language"])

    return jsonify(
        {
            "success": True,
            "application": app_state,
            "assistant_prompt": prompt,
            "audio_url": audio_url,
        }
    ), 201


@application_bp.get("/<application_id>")
def get_application(application_id: str):
    _, _, tts, app_mgr = _services()
    language = request.args.get("language")
    try:
        app_state = app_mgr.get_application(application_id, language=language)
    except LookupError as exc:
        return jsonify({"success": False, "error_message": str(exc)}), 404

    current_q = app_state.get("current_question")
    prompt = current_q["question"] if current_q else ""
    return jsonify(
        {
            "success": True,
            "application": app_state,
            "assistant_prompt": prompt,
            "audio_url": _tts_url(tts, prompt, app_state["language"]),
        }
    )


@application_bp.post("/<application_id>/answer")
def submit_answer(application_id: str):
    stt, nlp2, tts, app_mgr = _services()

    # Determine language from form or JSON
    if "audio" in request.files:
        language = request.form.get("language", "mr")
        audio_file = request.files["audio"]
        raw_bytes = audio_file.read()
        filename = audio_file.filename or "answer.webm"
        work_dir = tempfile.mkdtemp(prefix="voice_form_")
        try:
            audio_check = preprocess_and_validate_audio(
                raw_bytes, original_filename=filename, work_dir=work_dir
            )
            if not audio_check.valid or not audio_check.wav_path:
                return jsonify(
                    {
                        "success": False,
                        "accepted": False,
                        "needs_retry": True,
                        "error_code": audio_check.error_code,
                        "error_message": audio_check.error_message,
                    }
                ), 200

            stt_result = stt.transcribe(audio_check.wav_path, language=language)
            if not stt_result.success:
                return jsonify(
                    {
                        "success": False,
                        "accepted": False,
                        "needs_retry": True,
                        "error_code": stt_result.error_code,
                        "error_message": stt_result.error_message,
                    }
                ), 200
            recognized_text = stt_result.text
        finally:
            cleanup_temp_dir(work_dir)
    else:
        payload = request.get_json(silent=True) or {}
        language = payload.get("language")
        recognized_text = (payload.get("text") or "").strip()
        if not recognized_text:
            return jsonify(
                {
                    "success": False,
                    "accepted": False,
                    "error_message": "Either an audio recording or text answer is required.",
                }
            ), 400

    try:
        app_preview = app_mgr.get_application(application_id, language=language)
        effective_lang = app_preview["language"]
        nlp_analysis = nlp2.analyze(recognized_text, language=effective_lang)
        result = app_mgr.process_answer(
            application_id,
            raw_text=recognized_text,
            language=effective_lang,
        )
    except LookupError as exc:
        return jsonify({"success": False, "error_message": str(exc)}), 404

    prompt = result.get("assistant_prompt", "")
    audio_url = _tts_url(tts, prompt, effective_lang)

    return jsonify(
        {
            "success": True,
            "recognized_text": recognized_text,
            "intent": nlp_analysis.intent,
            "intent_confidence": nlp_analysis.confidence,
            "audio_url": audio_url,
            **result,
        }
    )


@application_bp.put("/<application_id>/fields/<field_name>")
def update_field(application_id: str, field_name: str):
    _, _, _, app_mgr = _services()
    payload = request.get_json(silent=True) or {}
    value = payload.get("value", "")
    language = payload.get("language")

    try:
        result = app_mgr.update_field(
            application_id, field_name=field_name, raw_value=value, language=language
        )
    except LookupError as exc:
        return jsonify({"success": False, "error_message": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"success": False, "error_message": str(exc)}), 400

    status_code = 200 if result["accepted"] else 400
    return jsonify({"success": result["accepted"], **result}), status_code


@application_bp.post("/<application_id>/review")
def review_application(application_id: str):
    _, _, _, app_mgr = _services()
    payload = request.get_json(silent=True) or {}
    confirm = bool(payload.get("confirm", False))
    language = payload.get("language")

    try:
        app_state = app_mgr.review_application(application_id, confirm=confirm, language=language)
    except LookupError as exc:
        return jsonify({"success": False, "error_message": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"success": False, "error_message": str(exc)}), 400

    return jsonify({"success": True, "application": app_state})


@application_bp.post("/<application_id>/save-draft")
def save_draft(application_id: str):
    _, _, _, app_mgr = _services()
    payload = request.get_json(silent=True) or {}
    language = payload.get("language")

    try:
        app_state = app_mgr.save_draft(application_id, language=language)
    except LookupError as exc:
        return jsonify({"success": False, "error_message": str(exc)}), 404

    return jsonify({"success": True, "application": app_state})


@application_bp.get("/<application_id>/pdf")
def download_pdf(application_id: str):
    _, _, _, app_mgr = _services()
    language = request.args.get("language")

    try:
        pdf_path = app_mgr.generate_pdf(application_id, language=language)
    except LookupError as exc:
        return jsonify({"success": False, "error_message": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error_message": str(exc)}), 400

    return send_file(
        str(pdf_path),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=pdf_path.name,
    )
