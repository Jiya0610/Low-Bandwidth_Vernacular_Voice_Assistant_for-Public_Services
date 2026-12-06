"""
Text-to-Speech (TTS) Module
---------------------------
Synthesizes spoken responses in Marathi ('mr'), Hindi ('hi'), and English ('en')
with disk caching for low-bandwidth / offline resilience:
  1. AI4Bharat Indic-TTS / Indic-Parler-TTS (preferred local offline engine)
  2. pyttsx3 / Windows SAPI5 (local offline fallback for installed OS voices)
  3. gTTS (explicitly labeled online fallback when local Indic voices are absent)

Frequently used responses (welcome messages, greetings, retry prompts) are cached
in backend/cache/tts/ so subsequent plays require zero bandwidth or re-synthesis.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = BASE_DIR / "cache" / "tts"
DEFAULT_MODELS_DIR = BASE_DIR / "models"

GTTS_LANG_MAP = {
    "mr": ("mr", "co.in"),
    "hi": ("hi", "co.in"),
    "en": ("en", "co.in"),
}

VOICE_NAME_HINTS = {
    "mr": ("marathi", "mr-in", "mr_in", "hemant", "kalpana", "aarohi"),
    "hi": ("hindi", "hi-in", "hi_in", "hemant", "kalpana", "swara", "madhur"),
    "en": ("english", "en-in", "en-us", "en-gb", "zira", "david", "ravi", "heera", "mark"),
}


@dataclass
class TTSResult:
    """Structured output from text-to-speech synthesis."""

    success: bool
    filename: Optional[str] = None
    file_path: Optional[str] = None
    mime_type: str = "audio/wav"
    language: str = "mr"
    engine: str = "none"
    mode: str = "unavailable"  # "offline_local" | "online_fallback" | "cached" | "unavailable"
    is_offline: bool = False
    cached: bool = False
    error_code: Optional[str] = None
    error_message: Optional[str] = None


class TextToSpeechEngine:
    """
    Modular TTS engine with disk caching and offline-first fallback chain.
    """

    INDIC_PARLER_ID = "ai4bharat/indic-parler-tts"

    def __init__(
        self,
        preferred_engine: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        models_dir: Optional[Path] = None,
    ) -> None:
        self.preferred_engine = (preferred_engine or os.getenv("TTS_ENGINE", "auto")).lower()
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        self._parler_model: Any = None
        self._parler_tokenizer: Any = None
        self._parler_desc_tokenizer: Any = None

    def _cache_key(self, text: str, language: str) -> str:
        digest = hashlib.sha256(f"{language}::{text.strip()}".encode("utf-8")).hexdigest()[:16]
        return f"tts_{language}_{digest}"

    def _find_cached(self, text: str, language: str) -> Optional[TTSResult]:
        stem = self._cache_key(text, language)
        for ext, mime in ((".wav", "audio/wav"), (".mp3", "audio/mpeg")):
            candidate = self.cache_dir / f"{stem}{ext}"
            if candidate.is_file() and candidate.stat().st_size > 128:
                return TTSResult(
                    success=True,
                    filename=candidate.name,
                    file_path=str(candidate),
                    mime_type=mime,
                    language=language,
                    engine="disk_cache",
                    mode="offline_local",
                    is_offline=True,
                    cached=True,
                )
        return None

    def _is_indic_tts_available(self) -> bool:
        try:
            import parler_tts  # noqa: F401
            import soundfile  # noqa: F401
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False

        local_dir = self.models_dir / "indic_tts"
        if local_dir.exists() and any(local_dir.iterdir()):
            return True

        try:
            from transformers import AutoConfig

            AutoConfig.from_pretrained(self.INDIC_PARLER_ID, local_files_only=True)
            return True
        except Exception:
            return os.getenv("INDICTTS_ALLOW_DOWNLOAD", "false").lower() == "true"

    def _synthesize_indic_tts(self, text: str, language: str, out_wav: Path) -> TTSResult:
        import soundfile as sf
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        local_dir = self.models_dir / "indic_tts"
        source = str(local_dir) if (local_dir.exists() and any(local_dir.iterdir())) else self.INDIC_PARLER_ID
        allow_download = os.getenv("INDICTTS_ALLOW_DOWNLOAD", "false").lower() == "true"
        local_only = not allow_download and source == self.INDIC_PARLER_ID

        if self._parler_model is None:
            self._parler_model = ParlerTTSForConditionalGeneration.from_pretrained(
                source, local_files_only=local_only
            )
            self._parler_tokenizer = AutoTokenizer.from_pretrained(
                source, local_files_only=local_only
            )
            self._parler_desc_tokenizer = AutoTokenizer.from_pretrained(
                self._parler_model.config.text_encoder._name_or_path,
                local_files_only=local_only,
            )

        desc_map = {
            "mr": "A clear, natural Indian speaker speaks Marathi at a moderate pace with no background noise.",
            "hi": "A clear, natural Indian speaker speaks Hindi at a moderate pace with no background noise.",
            "en": "A clear, natural Indian speaker speaks English at a moderate pace with no background noise.",
        }
        description = desc_map.get(language, desc_map["en"])

        desc_inputs = self._parler_desc_tokenizer(description, return_tensors="pt")
        prompt_inputs = self._parler_tokenizer(text, return_tensors="pt")

        with torch.no_grad():
            generation = self._parler_model.generate(
                input_ids=desc_inputs.input_ids,
                attention_mask=desc_inputs.attention_mask,
                prompt_input_ids=prompt_inputs.input_ids,
                prompt_attention_mask=prompt_inputs.attention_mask,
            )
        audio_arr = generation.cpu().numpy().squeeze()
        sf.write(str(out_wav), audio_arr, self._parler_model.config.sampling_rate)

        return TTSResult(
            success=True,
            filename=out_wav.name,
            file_path=str(out_wav),
            mime_type="audio/wav",
            language=language,
            engine="indic_tts",
            mode="offline_local",
            is_offline=True,
            cached=False,
        )

    @staticmethod
    def _init_pyttsx3_engine() -> Any:
        # Ensure comtypes writes generated wrappers to a writable directory
        try:
            import comtypes.client

            gen_dir = os.path.join(tempfile.gettempdir(), "comtypes_gen")
            os.makedirs(gen_dir, exist_ok=True)
            comtypes.client.gen_dir = gen_dir
        except Exception:
            pass

        import pyttsx3

        return pyttsx3.init()

    def _find_sapi_voice_for_language(self, engine: Any, language: str) -> Optional[str]:
        hints = VOICE_NAME_HINTS.get(language, ())
        try:
            voices = engine.getProperty("voices") or []
        except Exception:
            return None

        for voice in voices:
            name_lower = (getattr(voice, "name", "") or "").lower()
            id_lower = (getattr(voice, "id", "") or "").lower()
            langs = " ".join(str(x).lower() for x in (getattr(voice, "languages", None) or []))
            haystack = f"{name_lower} {id_lower} {langs}"
            if any(h in haystack for h in hints):
                return voice.id
        return None

    def _synthesize_pyttsx3(self, text: str, language: str, out_wav: Path) -> Optional[TTSResult]:
        try:
            engine = self._init_pyttsx3_engine()
            voice_id = self._find_sapi_voice_for_language(engine, language)
            if not voice_id:
                # Do not speak Marathi/Hindi text using an English-only SAPI voice
                return None

            engine.setProperty("voice", voice_id)
            engine.setProperty("rate", 160)
            engine.save_to_file(text, str(out_wav))
            engine.runAndWait()

            if out_wav.is_file() and out_wav.stat().st_size > 128:
                return TTSResult(
                    success=True,
                    filename=out_wav.name,
                    file_path=str(out_wav),
                    mime_type="audio/wav",
                    language=language,
                    engine="pyttsx3_sapi5",
                    mode="offline_local",
                    is_offline=True,
                    cached=False,
                )
        except Exception as exc:
            logger.warning("pyttsx3 TTS failed for %s: %s", language, exc)
        return None

    @staticmethod
    def _is_gtts_installed() -> bool:
        try:
            import gtts  # noqa: F401
            return True
        except ImportError:
            return False

    def _synthesize_gtts(self, text: str, language: str, out_mp3: Path) -> TTSResult:
        from gtts import gTTS

        lang_code, tld = GTTS_LANG_MAP.get(language, ("en", "co.in"))
        tts = gTTS(text=text, lang=lang_code, tld=tld, slow=False)
        tts.save(str(out_mp3))

        return TTSResult(
            success=True,
            filename=out_mp3.name,
            file_path=str(out_mp3),
            mime_type="audio/mpeg",
            language=language,
            engine="gtts_online",
            mode="online_fallback",
            is_offline=False,
            cached=False,
        )

    def synthesize(self, text: str, language: str = "mr", use_cache: bool = True) -> TTSResult:
        """
        Convert assistant response text to speech in the selected language.
        Checks local disk cache first, then local Indic-TTS / SAPI5, then gTTS online fallback.
        """
        if language not in GTTS_LANG_MAP:
            return TTSResult(
                success=False,
                language=language,
                error_code="UNSUPPORTED_TTS_LANGUAGE",
                error_message=f"Language '{language}' is not supported for speech output.",
            )

        clean_text = (text or "").strip()
        if not clean_text:
            return TTSResult(
                success=False,
                language=language,
                error_code="EMPTY_TTS_TEXT",
                error_message="Cannot synthesize empty text.",
            )

        if use_cache:
            cached = self._find_cached(clean_text, language)
            if cached is not None:
                return cached

        stem = self._cache_key(clean_text, language)
        out_wav = self.cache_dir / f"{stem}.wav"
        out_mp3 = self.cache_dir / f"{stem}.mp3"
        last_error: Optional[str] = None

        # 1. Preferred local AI4Bharat Indic-TTS
        if self.preferred_engine in {"auto", "indic_tts"} and self._is_indic_tts_available():
            try:
                return self._synthesize_indic_tts(clean_text, language, out_wav)
            except Exception as exc:
                last_error = f"Indic-TTS failed: {exc}"
                logger.warning(last_error)

        # 2. Local offline Windows SAPI5 (if voice for target language is installed)
        if self.preferred_engine in {"auto", "pyttsx3"}:
            sapi_res = self._synthesize_pyttsx3(clean_text, language, out_wav)
            if sapi_res is not None:
                return sapi_res

        # 3. Online fallback (gTTS)
        if self.preferred_engine in {"auto", "gtts_online"} and self._is_gtts_installed():
            try:
                return self._synthesize_gtts(clean_text, language, out_mp3)
            except Exception as exc:
                last_error = f"Online gTTS fallback failed (offline or network error): {exc}"
                logger.warning(last_error)

        return TTSResult(
            success=False,
            language=language,
            engine="none",
            mode="unavailable",
            is_offline=False,
            error_code="TTS_UNAVAILABLE",
            error_message=(
                f"Speech synthesis is currently unavailable for '{language}'. "
                "Install AI4Bharat Indic-TTS for offline Marathi/Hindi voices, or connect to the "
                f"internet with gTTS installed for the online fallback. {last_error or ''}".strip()
            ),
        )

    def get_status(self) -> dict[str, Any]:
        """Report honest TTS availability and offline capability per language."""
        indic_ready = self._is_indic_tts_available()
        gtts_ready = self._is_gtts_installed()

        sapi_languages: dict[str, bool] = {"mr": False, "hi": False, "en": False}
        try:
            eng = self._init_pyttsx3_engine()
            for lang in sapi_languages:
                sapi_languages[lang] = self._find_sapi_voice_for_language(eng, lang) is not None
        except Exception:
            pass

        per_lang = {}
        for lang in ("mr", "hi", "en"):
            if indic_ready:
                per_lang[lang] = {"engine": "indic_tts", "mode": "offline_local", "offline": True}
            elif sapi_languages[lang]:
                per_lang[lang] = {"engine": "pyttsx3_sapi5", "mode": "offline_local", "offline": True}
            elif gtts_ready:
                per_lang[lang] = {"engine": "gtts_online", "mode": "online_fallback", "offline": False}
            else:
                per_lang[lang] = {"engine": "none", "mode": "unavailable", "offline": False}

        all_offline = all(v["offline"] for v in per_lang.values())
        any_offline = any(v["offline"] for v in per_lang.values())

        return {
            "all_languages_offline": all_offline,
            "any_language_offline": any_offline,
            "per_language": per_lang,
            "cache_dir": str(self.cache_dir),
            "cached_files_count": len(list(self.cache_dir.glob("tts_*"))),
        }
