"""
Intent Model Training & Evaluation Script
-----------------------------------------
Trains a multilingual intent classifier using:
  - Scikit-learn TF-IDF (word + character-wb n-grams) + LogisticRegression
  - Automatic fallback to NumPy/SciPy TF-IDF + Multinomial Logistic Regression
    if the host scikit-learn build hits an internal validation error

Evaluates Accuracy, Precision, Recall, and F1-score on a stratified test split
and saves artifacts with Joblib to:
  - backend/models/tfidf_vectorizer.pkl
  - backend/models/intent_classifier.pkl
  - backend/models/intent_eval_metrics.json
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion

from backend.modules.intent_classifier import (
    FallbackLogisticRegression,
    FallbackTfidfVectorizer,
)


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = BASE_DIR / "datasets" / "intent_dataset.csv"
DEFAULT_MODELS_DIR = BASE_DIR / "models"


def _normalize_text(text: str) -> str:
    nfc = unicodedata.normalize("NFC", str(text or ""))
    cleaned = re.sub(r"[।.,!?;:\"'()\-]+", " ", nfc.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def build_sklearn_vectorizer() -> FeatureUnion:
    """Combine word and character-boundary TF-IDF features for Indic + English text."""
    return FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b\w+\b|[\u0900-\u097F]+",
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def _fit_pipeline(X_train, y_train, random_state: int):
    try:
        vec = build_sklearn_vectorizer()
        X_vec = vec.fit_transform(X_train)
        clf = LogisticRegression(
            max_iter=1000,
            C=3.0,
            class_weight="balanced",
            random_state=random_state,
        )
        clf.fit(X_vec, y_train)
        return vec, clf, "sklearn_tfidf_logreg"
    except UnboundLocalError:
        vec = FallbackTfidfVectorizer(word_ngrams=(1, 2), char_ngrams=(2, 5))
        X_vec = vec.fit_transform(X_train)
        clf = FallbackLogisticRegression(lr=1.2, epochs=500, reg=1e-4)
        clf.fit(X_vec, y_train)
        return vec, clf, "numpy_tfidf_logreg"


def train_and_save_model(
    dataset_path: Path | None = None,
    models_dir: Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train, evaluate, and persist the intent classification pipeline."""
    csv_path = Path(dataset_path) if dataset_path else DEFAULT_DATASET_PATH
    out_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path, encoding="utf-8")
    df["clean_text"] = df["text"].apply(_normalize_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["intent"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["intent"],
    )

    vectorizer, classifier, backend_used = _fit_pipeline(X_train, y_train, random_state)
    X_test_vec = vectorizer.transform(X_test)
    y_pred = classifier.predict(X_test_vec)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    # Refit on full dataset for production inference while keeping honest holdout metrics
    full_vectorizer, full_classifier, _ = _fit_pipeline(df["clean_text"], df["intent"], random_state)

    vec_path = out_dir / "tfidf_vectorizer.pkl"
    clf_path = out_dir / "intent_classifier.pkl"
    metrics_path = out_dir / "intent_eval_metrics.json"

    joblib.dump(full_vectorizer, vec_path)
    joblib.dump(full_classifier, clf_path)

    metrics = {
        "backend": backend_used,
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "languages": sorted(df["language"].unique().tolist()),
        "intents": sorted(df["intent"].unique().tolist()),
        "holdout_accuracy": round(accuracy, 4),
        "holdout_precision_weighted": round(float(precision), 4),
        "holdout_recall_weighted": round(float(recall), 4),
        "holdout_f1_weighted": round(float(f1), 4),
        "classification_report": report,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    results = train_and_save_model()
    print(f"Backend          : {results['backend']}")
    print(f"Dataset size     : {results['dataset_size']} (train={results['train_size']}, test={results['test_size']})")
    print(f"Holdout Accuracy : {results['holdout_accuracy']:.4f}")
    print(f"Weighted Precision: {results['holdout_precision_weighted']:.4f}")
    print(f"Weighted Recall  : {results['holdout_recall_weighted']:.4f}")
    print(f"Weighted F1-score: {results['holdout_f1_weighted']:.4f}")
    print("Saved intent_classifier.pkl and tfidf_vectorizer.pkl to backend/models/")
