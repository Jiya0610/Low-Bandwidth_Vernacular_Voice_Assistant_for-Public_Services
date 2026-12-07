"""
Natural Language Processing (NLP) Orchestrator Module
-----------------------------------------------------
Processes Marathi, Hindi, and English utterances without translating them
into English:
  1. Normalizes Unicode and whitespace while preserving native script
  2. Classifies user intent via IntentClassifier (TF-IDF + LogisticRegression)
  3. Extracts candidate domain entities via EntityExtractor
  4. Generates a localized response via ResponseManager

Also exposes `as_service_handler()` to plug seamlessly into Objective 1's
LanguageProcessor.register_service_handler(...) extension interface.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from backend.modules.entity_extractor import EntityExtractionResult, EntityExtractor
from backend.modules.intent_classifier import IntentClassifier, IntentPrediction
from backend.modules.language_processor import (
    LanguageProcessResult,
    detect_script,
    normalize_native_text,
)
from backend.modules.response_manager import ResponseManager


@dataclass
class NLPAnalysisResult:
    """Complete Objective 2 NLP pipeline output."""

    original_text: str
    normalized_text: str
    language: str
    detected_script: str
    intent: str
    confidence: float
    is_low_confidence: bool
    top_scores: dict[str, float]
    entities: EntityExtractionResult
    response_text: str
    needs_retry: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_text": self.original_text,
            "normalized_text": self.normalized_text,
            "language": self.language,
            "detected_script": self.detected_script,
            "intent": self.intent,
            "confidence": self.confidence,
            "is_low_confidence": self.is_low_confidence,
            "top_scores": self.top_scores,
            "entities": self.entities.to_dict(),
            "response_text": self.response_text,
            "needs_retry": self.needs_retry,
            "metadata": self.metadata,
        }


def normalize_for_classification(text: str) -> str:
    """Normalize text for TF-IDF classification while preserving Devanagari."""
    nfc = unicodedata.normalize("NFC", text or "")
    cleaned = re.sub(r"[।.,!?;:\"'()\-]+", " ", nfc.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


class NLPProcessor:
    """
    Modular Objective 2 NLP pipeline combining normalization, intent
    classification, entity extraction, and localized response generation.
    """

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        confidence_threshold: Optional[float] = None,
    ) -> None:
        kwargs = {"models_dir": models_dir} if models_dir else {}
        if confidence_threshold is not None:
            kwargs["confidence_threshold"] = confidence_threshold
        self.intent_classifier = IntentClassifier(**kwargs)
        self.entity_extractor = EntityExtractor()
        self.response_manager = ResponseManager()

    def analyze(self, text: str, language: str = "mr") -> NLPAnalysisResult:
        """Run full NLP analysis on recognized speech or text."""
        lang = language if language in {"mr", "hi", "en"} else "en"
        preserved = normalize_native_text(text)
        clf_input = normalize_for_classification(preserved)
        script = detect_script(preserved)

        prediction: IntentPrediction = self.intent_classifier.predict(clf_input)
        entities: EntityExtractionResult = self.entity_extractor.extract(preserved)
        response_text = self.response_manager.generate(
            intent=prediction.intent,
            language=lang,
            entities=entities,
        )

        needs_retry = prediction.intent == "unknown" or prediction.is_low_confidence

        return NLPAnalysisResult(
            original_text=text,
            normalized_text=preserved,
            language=lang,
            detected_script=script,
            intent=prediction.intent,
            confidence=prediction.confidence,
            is_low_confidence=prediction.is_low_confidence,
            top_scores=prediction.top_scores,
            entities=entities,
            response_text=response_text,
            needs_retry=needs_retry,
            metadata={"translated_to_english": False},
        )

    def as_service_handler(self) -> Callable[[str, str], Optional[LanguageProcessResult]]:
        """
        Return a handler compatible with LanguageProcessor.register_service_handler()
        so Objective 1's /api/voice/interact pipeline automatically uses Objective 2 NLP.
        """

        def _handle(text: str, language: str) -> Optional[LanguageProcessResult]:
            analysis = self.analyze(text, language=language)
            return LanguageProcessResult(
                original_text=analysis.original_text,
                normalized_text=analysis.normalized_text,
                language=analysis.language,
                detected_script=analysis.detected_script,
                intent=analysis.intent,
                response_text=analysis.response_text,
                needs_retry=analysis.needs_retry,
                metadata={
                    "translated_to_english": False,
                    "confidence": analysis.confidence,
                    "is_low_confidence": analysis.is_low_confidence,
                    "top_scores": analysis.top_scores,
                    "entities": analysis.entities.to_dict(),
                },
            )

        return _handle

    def get_status(self) -> dict[str, Any]:
        return {
            "nlp_ready": True,
            "intent_model": self.intent_classifier.get_model_info(),
        }
