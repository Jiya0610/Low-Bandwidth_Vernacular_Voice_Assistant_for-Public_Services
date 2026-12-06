"""
Automated Tests for Objective 1: Multilingual Voice Interaction
-------------------------------------------------------------
Covers audio validation, multilingual text processing (Marathi, Hindi, English),
TTS caching, conversation management, and Flask REST API endpoints.
"""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import pytest

from backend.app import create_app
from backend.modules.language_processor import LanguageProcessor, LanguageProcessResult
from backend.modules.speech_to_text import STTResult
from backend.modules.text_to_speech import TextToSpeechEngine, TTSResult
from backend.utils.audio_processing import cleanup_temp_dir, preprocess_and_validate_audio


def _make_wav_bytes(duration_sec: float = 1.2, freq_hz: float = 440.0, amplitude: float = 0.25) -> bytes:
    """Generate a synthetic 16 kHz mono 16-bit PCM WAV byte buffer."""
    sr = 16000
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    signal = amplitude * np.sin(2 * np.pi * freq_hz * t)
    int16_samples = (np.clip(signal, -1.0, 1.0) * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(int16_samples.tobytes())
    return buf.getvalue()


class _StubSTT:
    """Deterministic STT stub for testing the Flask /api/voice/interact route."""

    def __init__(self, text_by_lang: dict[str, str] | None = None) -> None:
        self.text_by_lang = text_by_lang or {
            "mr": "नमस्कार मला मदत हवी आहे",
            "hi": "नमस्ते मुझे मदद चाहिए",
            "en": "Hello I need help",
        }

    def transcribe(self, wav_path: str, language: str = "mr") -> STTResult:
        return STTResult(
            success=True,
            text=self.text_by_lang.get(language, "Hello"),
            language=language,
            confidence=0.95,
            engine="stub_stt",
            mode="offline_local",
            is_offline=True,
        )

    def get_status(self) -> dict:
        return {
            "active_engine": "stub_stt",
            "mode": "offline_local",
            "is_offline_capable": True,
            "engines": {},
            "supported_languages": ["mr", "hi", "en"],
        }


class _StubTTS:
    """Deterministic TTS stub writing a valid WAV file to cache."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def synthesize(self, text: str, language: str = "mr", use_cache: bool = True) -> TTSResult:
        fname = f"tts_{language}_test.wav"
        fpath = self.cache_dir / fname
        fpath.write_bytes(_make_wav_bytes(duration_sec=0.5, amplitude=0.2))
        return TTSResult(
            success=True,
            filename=fname,
            file_path=str(fpath),
            mime_type="audio/wav",
            language=language,
            engine="stub_tts",
            mode="offline_local",
            is_offline=True,
            cached=False,
        )

    def get_status(self) -> dict:
        return {
            "all_languages_offline": True,
            "any_language_offline": True,
            "per_language": {
                "mr": {"engine": "stub_tts", "mode": "offline_local", "offline": True},
                "hi": {"engine": "stub_tts", "mode": "offline_local", "offline": True},
                "en": {"engine": "stub_tts", "mode": "offline_local", "offline": True},
            },
            "cache_dir": str(self.cache_dir),
            "cached_files_count": 0,
        }


def test_audio_validation_rejects_empty_and_silent():
    empty_res = preprocess_and_validate_audio(b"", "empty.wav")
    assert not empty_res.valid
    assert empty_res.error_code == "EMPTY_AUDIO"

    silent_wav = _make_wav_bytes(duration_sec=1.0, amplitude=0.0)
    silent_res = preprocess_and_validate_audio(silent_wav, "silent.wav")
    assert not silent_res.valid
    assert silent_res.error_code == "AUDIO_SILENT"

    short_wav = _make_wav_bytes(duration_sec=0.1, amplitude=0.2)
    short_res = preprocess_and_validate_audio(short_wav, "short.wav")
    assert not short_res.valid
    assert short_res.error_code == "AUDIO_TOO_SHORT"


def test_audio_validation_accepts_and_normalizes_valid_speech():
    quiet_speech = _make_wav_bytes(duration_sec=1.0, amplitude=0.05)
    res = preprocess_and_validate_audio(quiet_speech, "speech.wav")
    try:
        assert res.valid
        assert res.wav_path is not None
        assert res.duration_sec >= 0.9
        assert res.rms_level > 0.01
    finally:
        cleanup_temp_dir(res.wav_path)


def test_language_processor_preserves_marathi_hindi_english():
    nlp = LanguageProcessor()

    mr_res = nlp.process("नमस्कार, कसे आहात?", "mr")
    assert mr_res.language == "mr"
    assert mr_res.detected_script == "devanagari"
    assert mr_res.intent == "greeting"
    assert mr_res.metadata["translated_to_english"] is False
    assert "नमस्कार" in mr_res.response_text

    hi_res = nlp.process("नमस्ते, मुझे मदद चाहिए", "hi")
    assert hi_res.language == "hi"
    assert hi_res.detected_script == "devanagari"
    assert hi_res.intent == "greeting"
    assert "नमस्ते" in hi_res.response_text

    en_res = nlp.process("help me please", "en")
    assert en_res.language == "en"
    assert en_res.detected_script == "latin"
    assert en_res.intent == "help"

    unclear = nlp.process(" ", "mr")
    assert unclear.needs_retry is True
    assert unclear.intent == "unclear_input"


def test_language_processor_modular_service_extension():
    nlp = LanguageProcessor()

    def ration_card_stub(text: str, lang: str) -> LanguageProcessResult | None:
        if "रेशन" in text and lang == "mr":
            return LanguageProcessResult(
                original_text=text,
                normalized_text=text,
                language=lang,
                detected_script="devanagari",
                intent="ration_card_info",
                response_text="रेशन कार्ड सेवा पुढील टप्प्यात जोडली जाईल.",
            )
        return None

    nlp.register_service_handler(ration_card_stub)
    res = nlp.process("मला रेशन कार्डबद्दल माहिती हवी", "mr")
    assert res.intent == "ration_card_info"
    assert "रेशन कार्ड" in res.response_text


def test_tts_disk_cache_hit(tmp_path: Path):
    tts = TextToSpeechEngine(cache_dir=tmp_path)
    sample_text = "नमस्कार!"
    stem = tts._cache_key(sample_text, "mr")
    cached_wav = tmp_path / f"{stem}.wav"
    cached_wav.write_bytes(_make_wav_bytes(duration_sec=0.4))

    res = tts.synthesize(sample_text, language="mr", use_cache=True)
    assert res.success is True
    assert res.cached is True
    assert res.is_offline is True
    assert res.engine == "disk_cache"


def test_flask_api_end_to_end(tmp_path: Path):
    app = create_app(
        {
            "TESTING": True,
            "TTS_CACHE_DIR": tmp_path,
            "STT_SERVICE": _StubSTT(),
            "TTS_SERVICE": _StubTTS(tmp_path),
        }
    )
    client = app.test_client()

    # 1. Health & Languages
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["full_offline_ready"] is True

    langs = client.get("/api/languages")
    assert langs.status_code == 200
    codes = [item["code"] for item in langs.get_json()["languages"]]
    assert codes == ["mr", "hi", "en"]

    # 2. Welcome
    welcome = client.post("/api/welcome", json={"language": "mr"})
    assert welcome.status_code == 200
    w_data = welcome.get_json()
    session_id = w_data["session_id"]
    assert "नमस्कार" in w_data["welcome_text"]
    assert w_data["audio_url"] is not None

    # 3. Voice interaction in Marathi, Hindi, English
    for lang, expected_phrase in [("mr", "नमस्कार"), ("hi", "नमस्ते"), ("en", "Hello")]:
        wav_bytes = _make_wav_bytes(duration_sec=1.0, amplitude=0.25)
        resp = client.post(
            "/api/voice/interact",
            data={
                "language": lang,
                "session_id": session_id,
                "audio": (io.BytesIO(wav_bytes), "test.wav"),
            },
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["success"] is True
        assert expected_phrase in body["recognized_text"]
        assert body["audio_url"].startswith("/api/audio/")

        # Verify audio file is actually served
        audio_resp = client.get(body["audio_url"])
        assert audio_resp.status_code == 200

    # 4. Silent audio handled gracefully
    silent_bytes = _make_wav_bytes(duration_sec=1.0, amplitude=0.0)
    silent_resp = client.post(
        "/api/voice/interact",
        data={
            "language": "hi",
            "session_id": session_id,
            "audio": (io.BytesIO(silent_bytes), "silent.wav"),
        },
        content_type="multipart/form-data",
    )
    assert silent_resp.status_code == 200
    assert silent_resp.get_json()["needs_retry"] is True

    # 5. Clear conversation
    clear_resp = client.post("/api/conversation/clear", json={"session_id": session_id})
    assert clear_resp.status_code == 200
    assert clear_resp.get_json()["cleared"] is True
