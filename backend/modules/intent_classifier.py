"""
Intent Classifier Module
------------------------
Loads the trained Scikit-learn TF-IDF vectorizer and Logistic Regression
intent classifier (saved with Joblib) to classify Marathi, Hindi, and English
user requests into 9 supported intents with confidence scores.

If prediction confidence is below `confidence_threshold`, the request is
classified as `unknown` so the assistant politely asks the user to repeat
or clarify.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = BASE_DIR / "models"
DEFAULT_CONFIDENCE_THRESHOLD = float(os.getenv("INTENT_CONFIDENCE_THRESHOLD", "0.22"))

SUPPORTED_INTENTS = (
    "greeting",
    "scheme_information",
    "eligibility_check",
    "required_documents",
    "application_process",
    "agricultural_information",
    "help",
    "goodbye",
    "unknown",
    "start_application",
    "select_scheme",
    "provide_name",
    "provide_mobile",
    "provide_address",
    "provide_land_details",
    "confirm_answer",
    "correct_answer",
    "skip_question",
    "review_application",
    "submit_draft",
)


class FallbackTfidfVectorizer:
    """
    Lightweight word + char_wb TF-IDF vectorizer in pure Python/NumPy.
    Used automatically if host scikit-learn hits a validation bug, while
    exposing the same .fit_transform() / .transform() API.
    """

    def __init__(self, word_ngrams=(1, 2), char_ngrams=(2, 5)) -> None:
        self.word_ngrams = word_ngrams
        self.char_ngrams = char_ngrams
        self.vocab_: dict[str, int] = {}
        self.idf_: Optional[np.ndarray] = None

    def _extract_tokens(self, text: str) -> list[str]:
        words = [w for w in (text or "").lower().split() if w]
        tokens: list[str] = []
        # Word n-grams
        for n in range(self.word_ngrams[0], self.word_ngrams[1] + 1):
            for i in range(len(words) - n + 1):
                tokens.append("w:" + " ".join(words[i : i + n]))
        # Character-wb n-grams
        for w in words:
            padded = f" {w} "
            for n in range(self.char_ngrams[0], self.char_ngrams[1] + 1):
                for i in range(len(padded) - n + 1):
                    tokens.append("c:" + padded[i : i + n])
        return tokens

    def fit_transform(self, texts) -> np.ndarray:
        docs = [self._extract_tokens(t) for t in texts]
        df_counts: dict[str, int] = {}
        for doc in docs:
            for tok in set(doc):
                df_counts[tok] = df_counts.get(tok, 0) + 1
        self.vocab_ = {tok: idx for idx, tok in enumerate(sorted(df_counts.keys()))}
        n_docs = len(docs)
        self.idf_ = np.array(
            [np.log((1.0 + n_docs) / (1.0 + df_counts[tok])) + 1.0 for tok in sorted(df_counts.keys())],
            dtype=np.float32,
        )
        return self.transform(texts)

    def transform(self, texts) -> np.ndarray:
        assert self.idf_ is not None
        rows = list(texts)
        mat = np.zeros((len(rows), len(self.vocab_)), dtype=np.float32)
        for r_idx, text in enumerate(rows):
            counts: dict[int, int] = {}
            for tok in self._extract_tokens(text):
                col = self.vocab_.get(tok)
                if col is not None:
                    counts[col] = counts.get(col, 0) + 1
            for col, cnt in counts.items():
                mat[r_idx, col] = (1.0 + np.log(cnt)) * self.idf_[col]
            norm = np.linalg.norm(mat[r_idx])
            if norm > 0:
                mat[r_idx] /= norm
        return mat


class FallbackLogisticRegression:
    """
    Multinomial Logistic Regression (Softmax + L2) trained with gradient descent
    in NumPy, matching scikit-learn's .fit() / .predict() / .predict_proba() API.
    """

    def __init__(self, lr: float = 0.8, epochs: int = 400, reg: float = 1e-4) -> None:
        self.lr = lr
        self.epochs = epochs
        self.reg = reg
        self.classes_: np.ndarray = np.array([])
        self.weights_: Optional[np.ndarray] = None
        self.bias_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y) -> "FallbackLogisticRegression":
        y_list = list(y)
        self.classes_ = np.array(sorted(set(y_list)))
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[c] for c in y_list])

        n_samples, n_features = X.shape
        n_classes = len(self.classes_)
        self.weights_ = np.zeros((n_features, n_classes), dtype=np.float32)
        self.bias_ = np.zeros(n_classes, dtype=np.float32)

        y_onehot = np.zeros((n_samples, n_classes), dtype=np.float32)
        y_onehot[np.arange(n_samples), y_idx] = 1.0

        # Inverse-frequency class weights for balanced training
        counts = np.bincount(y_idx, minlength=n_classes).astype(np.float32)
        sample_weights = (n_samples / (n_classes * np.maximum(counts, 1.0)))[y_idx][:, None]

        for _ in range(self.epochs):
            logits = X @ self.weights_ + self.bias_
            logits -= np.max(logits, axis=1, keepdims=True)
            exp_scores = np.exp(logits)
            probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

            diff = (probs - y_onehot) * sample_weights / n_samples
            grad_w = X.T @ diff + self.reg * self.weights_
            grad_b = np.sum(diff, axis=0)

            self.weights_ -= self.lr * grad_w
            self.bias_ -= self.lr * grad_b

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.weights_ is not None and self.bias_ is not None
        logits = X @ self.weights_ + self.bias_
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(logits)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


@dataclass
class IntentPrediction:
    """Structured intent classification result with confidence score."""

    intent: str
    confidence: float
    raw_intent: str
    is_low_confidence: bool = False
    top_scores: dict[str, float] = field(default_factory=dict)


class IntentClassifier:
    """
    Scikit-learn TF-IDF + LogisticRegression intent classifier.
    Auto-trains from backend/datasets/intent_dataset.csv if .pkl artifacts
    are missing on first startup.
    """

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        self.confidence_threshold = confidence_threshold
        self.vectorizer_path = self.models_dir / "tfidf_vectorizer.pkl"
        self.classifier_path = self.models_dir / "intent_classifier.pkl"
        self._vectorizer: Any = None
        self._classifier: Any = None

    def _ensure_loaded(self) -> None:
        if self._vectorizer is not None and self._classifier is not None:
            return

        if not self.vectorizer_path.is_file() or not self.classifier_path.is_file():
            logger.info("Intent model artifacts not found; training from dataset...")
            from backend.training.train_intent_model import train_and_save_model

            train_and_save_model(models_dir=self.models_dir)

        self._vectorizer = joblib.load(self.vectorizer_path)
        self._classifier = joblib.load(self.classifier_path)

    def predict(self, normalized_text: str) -> IntentPrediction:
        """Predict intent and confidence score for normalized user text."""
        clean = (normalized_text or "").strip()
        if not clean or len(clean) < 2:
            return IntentPrediction(
                intent="unknown",
                confidence=0.0,
                raw_intent="unknown",
                is_low_confidence=True,
                top_scores={"unknown": 1.0},
            )

        self._ensure_loaded()
        features = self._vectorizer.transform([clean])
        probs = self._classifier.predict_proba(features)[0]
        classes = list(self._classifier.classes_)

        paired = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
        raw_intent, best_prob = paired[0]
        confidence = round(float(best_prob), 4)
        top_scores = {cls: round(float(prob), 4) for cls, prob in paired[:3]}

        is_low_confidence = confidence < self.confidence_threshold
        final_intent = "unknown" if (is_low_confidence or raw_intent == "unknown") else str(raw_intent)

        return IntentPrediction(
            intent=final_intent,
            confidence=confidence,
            raw_intent=str(raw_intent),
            is_low_confidence=is_low_confidence,
            top_scores=top_scores,
        )

    def get_model_info(self) -> dict[str, Any]:
        """Return model artifact paths and supported intent labels."""
        return {
            "model_ready": self.vectorizer_path.is_file() and self.classifier_path.is_file(),
            "vectorizer_path": str(self.vectorizer_path),
            "classifier_path": str(self.classifier_path),
            "confidence_threshold": self.confidence_threshold,
            "supported_intents": list(SUPPORTED_INTENTS),
        }
