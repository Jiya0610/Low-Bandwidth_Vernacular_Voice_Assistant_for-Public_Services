"""
Objective 2 Automated Tests: NLP, Intent Classification, Entity Extraction,
Response Generation, and End-to-End Voice/NLP Integration.
"""

from __future__ import annotations

import io
import time
import wave
from pathlib import Path

import numpy as np

from backend.app import create_app
from backend.modules.entity_extractor import EntityExtractor
from backend.modules.nlp_processor import NLPProcessor
from backend.tests.test_voice_assistant import _StubSTT, _StubTTS, _make_wav_bytes


def test_intent_classification_marathi_hindi_english():
    nlp = NLPProcessor()

    cases = [
        ("मला शेतकरी योजनेची माहिती हवी आहे", "mr", "scheme_information"),
        ("या योजनेसाठी कोणती कागदपत्रे लागतात?", "mr", "required_documents"),
        ("मी या योजनेसाठी पात्र आहे का?", "mr", "eligibility_check"),
        ("मला मदत हवी आहे", "mr", "help"),
        ("मुझे सरकारी योजना की जानकारी चाहिए", "hi", "scheme_information"),
        ("मुझे कौन से दस्तावेज चाहिए?", "hi", "required_documents"),
        ("आवेदन कैसे करें", "hi", "application_process"),
        ("Hello", "en", "greeting"),
        ("What documents are required for this scheme", "en", "required_documents"),
        ("Thank you goodbye", "en", "goodbye"),
    ]

    for text, lang, expected_intent in cases:
        res = nlp.analyze(text, language=lang)
        assert res.intent == expected_intent, f"Failed for '{text}': got {res.intent} ({res.confidence})"
        assert 0.0 <= res.confidence <= 1.0
        assert res.metadata["translated_to_english"] is False


def test_low_confidence_and_unknown_requests():
    nlp = NLPProcessor(confidence_threshold=0.45)

    unknown_res = nlp.analyze("xyzzy blorp qwerty 12345", language="en")
    assert unknown_res.intent == "unknown"
    assert unknown_res.needs_retry is True

    empty_res = nlp.analyze(" ", language="mr")
    assert empty_res.intent == "unknown"
    assert empty_res.needs_retry is True


def test_mixed_language_input():
    nlp = NLPProcessor()
    res = nlp.analyze("PM Kisan योजना के लिए documents क्या लगेंगे", language="hi")
    assert res.intent in {"required_documents", "scheme_information"}
    assert "PM-KISAN" in res.entities.scheme_names


def test_entity_extraction_unconfirmed_by_default():
    extractor = EntityExtractor()
    res = extractor.extract("मला पीएम किसान योजनेसाठी आधार कार्ड आणि सातबारा लागेल का, गाव शिरपूर, पीक सोयाबीन")

    assert "PM-KISAN" in res.scheme_names
    assert "Aadhaar Card" in res.document_names
    assert "7/12 Extract (Satbara / Khatauni)" in res.document_names
    assert "Soybean" in res.crop_names
    assert "शिरपूर" in res.village_names
    assert all(ent.confirmed is False for ent in res.entities)


def test_nlp_routes_and_end_to_end_latency(tmp_path: Path):
    app = create_app(
        {
            "TESTING": True,
            "TTS_CACHE_DIR": tmp_path,
            "STT_SERVICE": _StubSTT(
                {
                    "mr": "मला शेतकरी योजनेची माहिती हवी आहे",
                    "hi": "मुझे कौन से दस्तावेज चाहिए?",
                    "en": "Hello",
                }
            ),
            "TTS_SERVICE": _StubTTS(tmp_path),
        }
    )
    client = app.test_client()

    # Direct NLP endpoint
    t0 = time.perf_counter()
    nlp_resp = client.post(
        "/api/nlp/analyze",
        json={"text": "मला शेतकरी योजनेची माहिती हवी आहे", "language": "mr"},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert nlp_resp.status_code == 200
    body = nlp_resp.get_json()
    assert body["success"] is True
    assert body["intent"] == "scheme_information"
    assert elapsed_ms < 1000

    # Intents & metrics endpoint
    intents_resp = client.get("/api/nlp/intents")
    assert intents_resp.status_code == 200
    assert "evaluation_metrics" in intents_resp.get_json()

    # End-to-end Objective 1 + Objective 2 voice interaction
    wav_bytes = _make_wav_bytes(duration_sec=1.0, amplitude=0.25)
    voice_resp = client.post(
        "/api/voice/interact",
        data={"language": "mr", "audio": (io.BytesIO(wav_bytes), "mr.wav")},
        content_type="multipart/form-data",
    )
    assert voice_resp.status_code == 200
    v_data = voice_resp.get_json()
    assert v_data["success"] is True
    assert v_data["intent"] == "scheme_information"
    assert v_data["intent_confidence"] is not None
    assert v_data["entities"] is not None
    assert v_data["audio_url"].startswith("/api/audio/")
