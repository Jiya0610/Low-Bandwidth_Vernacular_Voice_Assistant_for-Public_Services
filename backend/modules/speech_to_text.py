"""
Speech-to-Text (STT) Module
----------------------------
Integrates Indian-language speech recognition with a modular, offline-first
architecture:
  1. AI4Bharat IndicConformer (primary local offline engine)
  2. faster-whisper (secondary local offline multilingual fallback)
  3. Google Web Speech API via SpeechRecognition (explicitly labeled online fallback)

No fake or hardcoded transcriptions are ever returned. If no model is
available or the audio is unclear, a structured error/retry result is returned.
"""

from __future__ import annotations

import logging
import os
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = BASE_DIR / "models"

LANGUAGE_BCP47 = {
    "mr": "mr-IN",
    "hi": "hi-IN",
    "en": "en-IN",
}


@dataclass
class STTResult:
    """Structured output from speech-to-text recognition."""

    success: bool
    text: str = ""
    language: str = "mr"
    confidence: Optional[float] = None
    engine: str = "none"
    mode: str = "unavailable"  # "offline_local" | "online_fallback" | "unavailable"
    is_offline: bool = False
    unclear_speech: bool = False
    error_code: Optional[str] = None
    error_message: Optional[str] = None


class SpeechToTextEngine:
    """
    Modular STT engine supporting Marathi ('mr'), Hindi ('hi'), and English ('en').
    Easily extensible to additional Indian languages by adding entries to
    LANGUAGE_BCP47 and the underlying model's language map.
    """

    INDIC_MODEL_ID = "ai4bharat/indic-conformer-600m-multilingual"

    def __init__(
        self,
        preferred_engine: Optional[str] = None,
        models_dir: Optional[Path] = None,
    ) -> None:
        self.preferred_engine = (
            preferred_engine or os.getenv("STT_ENGINE", "auto")
        ).lower()
        self.models_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        self._indic_model: Any = None
        self._indic_load_error: Optional[str] = None
        self._whisper_model: Any = None
        self._whisper_load_error: Optional[str] = None

    def _local_indic_path(self) -> Path:
        return self.models_dir / "indicconformer"

    def _is_indic_available(self) -> bool:
        try:
            import torch  # noqa: F401
            import torchaudio  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False

        local_dir = self._local_indic_path()
        if local_dir.exists() and any(local_dir.iterdir()):
            return True

        # Check HuggingFace local cache without forcing a network download
        try:
            from transformers import AutoConfig

            AutoConfig.from_pretrained(
                self.INDIC_MODEL_ID,
                trust_remote_code=True,
                local_files_only=True,
            )
            return True
        except Exception:
            return os.getenv("INDICCONFORMER_ALLOW_DOWNLOAD", "false").lower() == "true"

    def _load_indic_model(self) -> Any:
        if self._indic_model is not None:
            return self._indic_model

        from transformers import AutoModel

        local_dir = self._local_indic_path()
        source = str(local_dir) if (local_dir.exists() and any(local_dir.iterdir())) else self.INDIC_MODEL_ID
        allow_download = os.getenv("INDICCONFORMER_ALLOW_DOWNLOAD", "false").lower() == "true"

        logger.info("Loading AI4Bharat IndicConformer from %s", source)
        self._indic_model = AutoModel.from_pretrained(
            source,
            trust_remote_code=True,
            local_files_only=not allow_download and source == self.INDIC_MODEL_ID,
        )
        self._indic_model.eval()
        return self._indic_model

    def _transcribe_indicconformer(self, wav_path: str, language: str) -> STTResult:
        try:
            import torch

            model = self._load_indic_model()
            waveform, sample_rate = self._read_wav_tensor(wav_path)
            if sample_rate != 16000:
                import torchaudio

                waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)

            decoding = os.getenv("INDICCONFORMER_DECODING", "ctc")
            with torch.no_grad():
                transcript = model(waveform, language, decoding)

            text = (transcript[0] if isinstance(transcript, (list, tuple)) else str(transcript)).strip()
            if not text:
                return STTResult(
                    success=False,
                    language=language,
                    engine="indicconformer",
                    mode="offline_local",
                    is_offline=True,
                    unclear_speech=True,
                    error_code="UNCLEAR_SPEECH",
                    error_message="Speech was unclear or too noisy to recognize. Please try again.",
                )

            return STTResult(
                success=True,
                text=text,
                language=language,
                confidence=0.9,
                engine="indicconformer",
                mode="offline_local",
                is_offline=True,
            )
        except Exception as exc:
            self._indic_load_error = str(exc)
            logger.warning("IndicConformer STT failed: %s", exc)
            raise

    @staticmethod
    def _read_wav_tensor(wav_path: str) -> Any:
        import torch

        with wave.open(wav_path, "rb") as wf:
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        audio_np = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        return torch.from_numpy(audio_np).unsqueeze(0), sr

    def _is_whisper_available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return False

        whisper_dir = self.models_dir / "whisper"
        if whisper_dir.exists() and any(whisper_dir.iterdir()):
            return True
        return os.getenv("WHISPER_ALLOW_DOWNLOAD", "true").lower() == "true"

    def _load_whisper_model(self) -> Any:
        if self._whisper_model is not None:
            return self._whisper_model

        from faster_whisper import WhisperModel

        model_size = os.getenv("WHISPER_MODEL_SIZE", "small")
        whisper_dir = self.models_dir / "whisper"
        whisper_dir.mkdir(parents=True, exist_ok=True)
        local_only = os.getenv("WHISPER_ALLOW_DOWNLOAD", "true").lower() != "true"

        logger.info("Loading faster-whisper (%s) from %s", model_size, whisper_dir)
        self._whisper_model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            download_root=str(whisper_dir),
            local_files_only=local_only,
        )
        return self._whisper_model

    def _transcribe_whisper(self, wav_path: str, language: str) -> STTResult:
        model = self._load_whisper_model()
        segments, info = model.transcribe(
            wav_path,
            language=language,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
            beam_size=5,
        )
        parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
        text = " ".join(parts).strip()

        if not text:
            return STTResult(
                success=False,
                language=language,
                engine="faster_whisper",
                mode="offline_local",
                is_offline=True,
                unclear_speech=True,
                error_code="UNCLEAR_SPEECH",
                error_message="Could not understand speech clearly. Please speak slowly and try again.",
            )

        confidence = getattr(info, "language_probability", None)
        return STTResult(
            success=True,
            text=text,
            language=language,
            confidence=round(float(confidence), 3) if confidence is not None else None,
            engine="faster_whisper",
            mode="offline_local",
            is_offline=True,
        )

    @staticmethod
    def _is_speech_recognition_installed() -> bool:
        try:
            import speech_recognition  # noqa: F401
            return True
        except ImportError:
            return False

    def _transcribe_google_online(self, wav_path: str, language: str) -> STTResult:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        recognizer.energy_threshold = 300
        recognizer.dynamic_energy_threshold = True

        with sr.AudioFile(wav_path) as source:
            audio_data = recognizer.record(source)

        bcp47 = LANGUAGE_BCP47.get(language, "en-IN")
        try:
            text = recognizer.recognize_google(audio_data, language=bcp47).strip()
            if not text:
                return STTResult(
                    success=False,
                    language=language,
                    engine="google_speech_online",
                    mode="online_fallback",
                    is_offline=False,
                    unclear_speech=True,
                    error_code="UNCLEAR_SPEECH",
                    error_message="Speech was unclear. Please speak again.",
                )
            return STTResult(
                success=True,
                text=text,
                language=language,
                confidence=None,
                engine="google_speech_online",
                mode="online_fallback",
                is_offline=False,
            )
        except sr.UnknownValueError:
            return STTResult(
                success=False,
                language=language,
                engine="google_speech_online",
                mode="online_fallback",
                is_offline=False,
                unclear_speech=True,
                error_code="UNCLEAR_SPEECH",
                error_message="Could not recognize speech due to unclear audio or background noise. Please retry.",
            )
        except sr.RequestError as exc:
            return STTResult(
                success=False,
                language=language,
                engine="google_speech_online",
                mode="online_fallback",
                is_offline=False,
                error_code="ONLINE_STT_UNAVAILABLE",
                error_message=f"Online STT fallback unreachable (offline or network error): {exc}",
            )

    def transcribe(self, wav_path: str, language: str = "mr") -> STTResult:
        """
        Transcribe a 16 kHz mono WAV file in the selected language ('mr', 'hi', 'en').
        Tries configured/available local models first, then online fallback if needed.
        """
        if language not in LANGUAGE_BCP47:
            return STTResult(
                success=False,
                language=language,
                error_code="UNSUPPORTED_LANGUAGE",
                error_message=f"Language '{language}' is not supported for STT.",
            )

        if not os.path.isfile(wav_path):
            return STTResult(
                success=False,
                language=language,
                error_code="WAV_NOT_FOUND",
                error_message="Processed audio file was not found.",
            )

        order = self._resolve_engine_order()
        last_error: Optional[str] = None

        for engine_name in order:
            if engine_name == "indicconformer" and self._is_indic_available():
                try:
                    return self._transcribe_indicconformer(wav_path, language)
                except Exception as exc:
                    last_error = f"IndicConformer error: {exc}"

            elif engine_name == "faster_whisper" and self._is_whisper_available():
                try:
                    return self._transcribe_whisper(wav_path, language)
                except Exception as exc:
                    last_error = f"faster-whisper error: {exc}"

            elif engine_name == "google_online" and self._is_speech_recognition_installed():
                return self._transcribe_google_online(wav_path, language)

        return STTResult(
            success=False,
            language=language,
            engine="none",
            mode="unavailable",
            is_offline=False,
            error_code="NO_STT_MODEL_AVAILABLE",
            error_message=(
                "No Speech-to-Text engine is currently ready. "
                "Please install dependencies and download AI4Bharat IndicConformer "
                "(or faster-whisper) into backend/models/, or connect to the internet "
                f"for the online fallback. {f'Last error: {last_error}' if last_error else ''}".strip()
            ),
        )

    def _resolve_engine_order(self) -> list[str]:
        if self.preferred_engine in {"indicconformer", "faster_whisper", "google_online"}:
            return [self.preferred_engine]
        return ["indicconformer", "faster_whisper", "google_online"]

    def get_status(self) -> dict[str, Any]:
        """Report honest availability and offline capability of STT engines."""
        indic_ready = self._is_indic_available()
        whisper_ready = self._is_whisper_available()
        google_ready = self._is_speech_recognition_installed()

        if indic_ready:
            active = "indicconformer"
            mode = "offline_local"
        elif whisper_ready:
            active = "faster_whisper"
            mode = "offline_local"
        elif google_ready:
            active = "google_speech_online"
            mode = "online_fallback"
        else:
            active = "none"
            mode = "unavailable"

        return {
            "active_engine": active,
            "mode": mode,
            "is_offline_capable": indic_ready or whisper_ready,
            "engines": {
                "indicconformer": {"available": indic_ready, "offline": True, "preferred": True},
                "faster_whisper": {"available": whisper_ready, "offline": True, "preferred": False},
                "google_speech_online": {"available": google_ready, "offline": False, "preferred": False},
            },
            "supported_languages": list(LANGUAGE_BCP47.keys()),
        }
