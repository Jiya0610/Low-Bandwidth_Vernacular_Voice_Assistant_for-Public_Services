"""
Voice Assistant REST API Routes
-------------------------------
Exposes modular REST endpoints for:
  - GET  /api/health              : Connectivity + STT/TTS engine readiness
  - GET  /api/languages           : Supported languages & localized UI strings
  - POST /api/welcome             : Localized welcome text + synthesized audio
  - POST /api/voice/interact      : Full audio -> STT -> NLP -> TTS pipeline
  - POST /api/voice/text          : Text-only pipeline for debugging/testing
  - POST /api/conversation/clear  : Reset session conversation history
  - GET  /api/audio/<filename>    : Serve cached/synthesized TTS audio files
"""

from __future__ import annotations

import logging
import os
import socket
import tempfile
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request, send_from_directory

from backend.modules.conversation_manager import ConversationManager
from backend.modules.language_processor import (
    SUPPORTED_LANGUAGES,
    LanguageProcessor,
)
from backend.modules.speech_to_text import SpeechToTextEngine
from backend.modules.text_to_speech import TextToSpeechEngine
from backend.utils.audio_processing import (
    cleanup_temp_dir,
    preprocess_and_validate_audio,
)


logger = logging.getLogger(__name__)

voice_bp = Blueprint("voice_api", __name__, url_prefix="/api")


def _check_internet_connection(timeout: float = 1.0) -> bool:
    """Quick, low-bandwidth connectivity check."""
    try:
        with socket.create_connection(("8.8.8.8", 53), timeout=timeout):
            return True
    except OSError:
        return False


def _get_services() -> tuple[
    SpeechToTextEngine,
    LanguageProcessor,
    TextToSpeechEngine,
    ConversationManager,
]:
    ext = current_app.extensions["voice_services"]
    return ext["stt"], ext["nlp"], ext["tts"], ext["conv"]


def _audio_url_for(filename: str | None) -> str | None:
    if not filename:
        return None
    return f"/api/audio/{filename}"


@voice_bp.get("/health")
def health_check():
    stt, _, tts, _ = _get_services()
    stt_status = stt.get_status()
    tts_status = tts.get_status()
    internet_online = _check_internet_connection()

    full_offline_ready = bool(
        stt_status.get("is_offline_capable") and tts_status.get("all_languages_offline")
    )

    return jsonify(
        {
            "status": "ok",
            "internet_online": internet_online,
            "full_offline_ready": full_offline_ready,
            "stt": stt_status,
            "tts": tts_status,
        }
    )


@voice_bp.get("/languages")
def list_languages():
    _, nlp, _, _ = _get_services()
    languages = []
    for code, meta in SUPPORTED_LANGUAGES.items():
        languages.append(
            {
                **meta,
                "welcome_message": nlp.get_welcome_message(code),
            }
        )
    return jsonify({"languages": languages})


@voice_bp.post("/welcome")
def welcome_message():
    _, nlp, tts, conv = _get_services()
    payload = request.get_json(silent=True) or {}
    language = payload.get("language", "mr")
    session_id = payload.get("session_id")

    if language not in SUPPORTED_LANGUAGES:
        return jsonify({"error": f"Unsupported language: {language}"}), 400

    session = conv.get_or_create_session(session_id, language)
    welcome_text = nlp.get_welcome_message(language)
    tts_result = tts.synthesize(welcome_text, language=language, use_cache=True)

    return jsonify(
        {
            "session_id": session.session_id,
            "language": language,
            "welcome_text": welcome_text,
            "audio_url": _audio_url_for(tts_result.filename) if tts_result.success else None,
            "tts": {
                "success": tts_result.success,
                "engine": tts_result.engine,
                "mode": tts_result.mode,
                "is_offline": tts_result.is_offline,
                "cached": tts_result.cached,
                "error": tts_result.error_message,
            },
        }
    )


@voice_bp.post("/voice/interact")
def voice_interact():
    stt, nlp, tts, conv = _get_services()

    if "audio" not in request.files:
        return jsonify(
            {
                "success": False,
                "error_code": "MISSING_AUDIO",
                "error_message": "No audio file uploaded in request.",
                "needs_retry": True,
            }
        ), 400

    audio_file = request.files["audio"]
    language = request.form.get("language", "mr")
    session_id = request.form.get("session_id")

    if language not in SUPPORTED_LANGUAGES:
        return jsonify(
            {
                "success": False,
                "error_code": "UNSUPPORTED_LANGUAGE",
                "error_message": f"Language '{language}' is not supported.",
            }
        ), 400

    session = conv.get_or_create_session(session_id, language)
    raw_bytes = audio_file.read()
    filename = audio_file.filename or "recording.webm"
    work_dir = tempfile.mkdtemp(prefix="voice_proc_")

    try:
        audio_check = preprocess_and_validate_audio(
            raw_bytes, original_filename=filename, work_dir=work_dir
        )
        if not audio_check.valid or not audio_check.wav_path:
            prompt_text = nlp.get_unclear_prompt(language)
            tts_res = tts.synthesize(prompt_text, language=language, use_cache=True)
            return jsonify(
                {
                    "success": False,
                    "session_id": session.session_id,
                    "language": language,
                    "needs_retry": True,
                    "error_code": audio_check.error_code,
                    "error_message": audio_check.error_message,
                    "assistant_text": prompt_text,
                    "audio_url": _audio_url_for(tts_res.filename) if tts_res.success else None,
                    "audio_metrics": {
                        "duration_sec": audio_check.duration_sec,
                        "rms_level": audio_check.rms_level,
                        "is_silent": audio_check.is_silent,
                    },
                }
            ), 200

        stt_result = stt.transcribe(audio_check.wav_path, language=language)
        if not stt_result.success:
            prompt_text = nlp.get_unclear_prompt(language) if stt_result.unclear_speech else None
            tts_res = (
                tts.synthesize(prompt_text, language=language, use_cache=True)
                if prompt_text
                else None
            )
            return jsonify(
                {
                    "success": False,
                    "session_id": session.session_id,
                    "language": language,
                    "needs_retry": True,
                    "error_code": stt_result.error_code,
                    "error_message": stt_result.error_message,
                    "assistant_text": prompt_text,
                    "audio_url": _audio_url_for(tts_res.filename) if (tts_res and tts_res.success) else None,
                    "stt": {
                        "engine": stt_result.engine,
                        "mode": stt_result.mode,
                        "is_offline": stt_result.is_offline,
                    },
                }
            ), 200

        nlp_result = nlp.process(stt_result.text, selected_language=language)
        tts_result = tts.synthesize(nlp_result.response_text, language=language, use_cache=True)
        audio_url = _audio_url_for(tts_result.filename) if tts_result.success else None

        engine_info = {
            "stt_engine": stt_result.engine,
            "stt_mode": stt_result.mode,
            "stt_offline": stt_result.is_offline,
            "tts_engine": tts_result.engine,
            "tts_mode": tts_result.mode,
            "tts_offline": tts_result.is_offline,
            "tts_cached": tts_result.cached,
        }

        conv.add_turn(
            session_id=session.session_id,
            language=language,
            user_text=nlp_result.original_text,
            assistant_text=nlp_result.response_text,
            audio_url=audio_url,
            intent=nlp_result.intent,
            engine_info=engine_info,
        )

        return jsonify(
            {
                "success": True,
                "session_id": session.session_id,
                "language": language,
                "recognized_text": nlp_result.original_text,
                "assistant_text": nlp_result.response_text,
                "intent": nlp_result.intent,
                "intent_confidence": nlp_result.metadata.get("confidence"),
                "entities": nlp_result.metadata.get("entities"),
                "detected_script": nlp_result.detected_script,
                "needs_retry": nlp_result.needs_retry,
                "audio_url": audio_url,
                "audio_metrics": {
                    "duration_sec": audio_check.duration_sec,
                    "rms_level": audio_check.rms_level,
                    "is_clipped": audio_check.is_clipped,
                },
                "stt": {
                    "engine": stt_result.engine,
                    "mode": stt_result.mode,
                    "is_offline": stt_result.is_offline,
                    "confidence": stt_result.confidence,
                },
                "tts": {
                    "success": tts_result.success,
                    "engine": tts_result.engine,
                    "mode": tts_result.mode,
                    "is_offline": tts_result.is_offline,
                    "cached": tts_result.cached,
                    "error": tts_result.error_message,
                },
            }
        )
    except Exception as exc:
        logger.exception("Unhandled error in /api/voice/interact")
        return jsonify(
            {
                "success": False,
                "error_code": "INTERNAL_ERROR",
                "error_message": f"Unexpected server error while processing voice input: {exc}",
                "needs_retry": True,
            }
        ), 500
    finally:
        cleanup_temp_dir(work_dir)


@voice_bp.post("/voice/text")
def text_interact():
    """
    Process text input directly through LanguageProcessor + TTS.
    Useful for testing multilingual NLP & TTS without a microphone.
    """
    _, nlp, tts, conv = _get_services()
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    language = payload.get("language", "mr")
    session_id = payload.get("session_id")

    if language not in SUPPORTED_LANGUAGES:
        return jsonify({"success": False, "error_message": "Unsupported language."}), 400
    if not text:
        return jsonify({"success": False, "error_message": "Text is required."}), 400

    session = conv.get_or_create_session(session_id, language)
    nlp_result = nlp.process(text, selected_language=language)
    tts_result = tts.synthesize(nlp_result.response_text, language=language, use_cache=True)
    audio_url = _audio_url_for(tts_result.filename) if tts_result.success else None

    conv.add_turn(
        session_id=session.session_id,
        language=language,
        user_text=nlp_result.original_text,
        assistant_text=nlp_result.response_text,
        audio_url=audio_url,
        intent=nlp_result.intent,
    )

    return jsonify(
        {
            "success": True,
            "session_id": session.session_id,
            "language": language,
            "recognized_text": nlp_result.original_text,
            "assistant_text": nlp_result.response_text,
            "intent": nlp_result.intent,
            "audio_url": audio_url,
            "tts": {
                "success": tts_result.success,
                "engine": tts_result.engine,
                "mode": tts_result.mode,
                "is_offline": tts_result.is_offline,
                "cached": tts_result.cached,
                "error": tts_result.error_message,
            },
        }
    )


@voice_bp.post("/conversation/clear")
def clear_conversation():
    _, _, _, conv = _get_services()
    payload = request.get_json(silent=True) or {}
    session_id = payload.get("session_id", "")
    cleared = conv.clear_session(session_id)
    return jsonify({"success": True, "cleared": cleared, "session_id": session_id})


@voice_bp.get("/audio/<path:filename>")
def serve_audio(filename: str):
    _, _, tts, _ = _get_services()
    safe_name = os.path.basename(filename)
    cache_path = Path(tts.cache_dir) / safe_name
    if not cache_path.is_file():
        return jsonify({"error": "Audio file not found."}), 404
    return send_from_directory(str(tts.cache_dir), safe_name)
