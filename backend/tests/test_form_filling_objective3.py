"""
Objective 3 Automated Tests: Automated Government Form Filling
------------------------------------------------------------
Covers all 12 test cases in Marathi, Hindi, and English:
  1. Start new application
  2. Select scheme (by code & spoken alias)
  3. Provide name through voice (STT -> NLP -> Mapper -> Validator -> DB)
  4. Provide village, taluka, district, state
  5. Provide landholding details
  6. Reject invalid mobile number with localized error
  7. Edit/correct a previously entered answer
  8. Skip an optional question (guardian_name, address)
  9. Review & confirm application summary
 10. Save application draft
 11. Generate & download ReportLab PDF (requires confirmation first)
 12. Resume an incomplete application
"""

from __future__ import annotations

import io
import time
from pathlib import Path

from backend.app import create_app
from backend.modules.database import DatabaseManager
from backend.modules.form_field_mapper import FormFieldMapper
from backend.modules.form_validator import FormValidator
from backend.tests.test_voice_assistant import _StubSTT, _StubTTS, _make_wav_bytes


def _create_test_app(tmp_path: Path, stt_stub=None):
    db_url = f"sqlite:///{tmp_path / 'test_obj3.db'}"
    return create_app(
        {
            "TESTING": True,
            "DATABASE_URL": db_url,
            "DB_MANAGER": DatabaseManager(db_url),
            "TTS_CACHE_DIR": tmp_path / "tts",
            "GENERATED_FORMS_DIR": tmp_path / "pdfs",
            "STT_SERVICE": stt_stub or _StubSTT({"mr": "माझे नाव राहुल पाटील आहे"}),
            "TTS_SERVICE": _StubTTS(tmp_path / "tts"),
        }
    )


def test_field_mapper_and_validator_multilingual():
    mapper = FormFieldMapper()
    validator = FormValidator()

    # Marathi name
    m_name = mapper.map_answer("full_name", "माझे नाव राहुल पाटील आहे.")
    assert m_name.mapped_value == "राहुल पाटील"
    assert validator.validate("full_name", m_name.mapped_value, language="mr").valid

    # Hindi village
    m_village = mapper.map_answer("village_name", "मेरा गाँव आष्टा है।")
    assert m_village.mapped_value == "आष्टा"
    assert validator.validate("village_name", m_village.mapped_value, language="hi").valid

    # English mobile (valid & invalid)
    m_mob_bad = mapper.map_answer("mobile_number", "My number is 12345", field_type="mobile")
    v_bad = validator.validate("mobile_number", m_mob_bad.mapped_value, language="en")
    assert not v_bad.valid

    m_mob_ok = mapper.map_answer("mobile_number", "९८७६५४३२१०", field_type="mobile")
    v_ok = validator.validate("mobile_number", m_mob_ok.mapped_value, language="mr")
    assert v_ok.valid and v_ok.value == "9876543210"

    # Land area must include unit (never assume missing unit)
    m_land_no_unit = mapper.map_answer("landholding_area", "2", field_type="land")
    assert not validator.validate("landholding_area", m_land_no_unit.mapped_value, language="en").valid

    m_land_ok = mapper.map_answer("landholding_area", "२ हेक्टर", field_type="land")
    v_land = validator.validate("landholding_area", m_land_ok.mapped_value, language="mr")
    assert v_land.valid and v_land.value == "2 hectare"


def test_full_objective3_workflow_and_pdf_generation(tmp_path: Path):
    app = _create_test_app(tmp_path)
    client = app.test_client()

    # 1 & 2. List schemes & select by spoken alias
    schemes_resp = client.get("/api/schemes?language=mr")
    assert schemes_resp.status_code == 200
    assert len(schemes_resp.get_json()["schemes"]) == 3

    spoken_scheme = client.get("/api/schemes/पीएम किसान?language=mr")
    assert spoken_scheme.status_code == 200
    assert spoken_scheme.get_json()["scheme"]["scheme_code"] == "pm_kisan"

    # Start PM-KISAN demo application
    t0 = time.perf_counter()
    start_resp = client.post("/api/applications/start", json={"scheme_code": "pm_kisan", "language": "mr"})
    assert start_resp.status_code == 201
    app_id = start_resp.get_json()["application"]["application_id"]
    assert start_resp.get_json()["application"]["current_question"]["field_name"] == "full_name"

    # 3. Answer full_name via voice audio (STT -> NLP -> Mapper -> DB)
    wav_bytes = _make_wav_bytes(duration_sec=1.0, amplitude=0.25)
    voice_ans = client.post(
        f"/api/applications/{app_id}/answer",
        data={"language": "mr", "audio": (io.BytesIO(wav_bytes), "name.wav")},
        content_type="multipart/form-data",
    )
    assert voice_ans.status_code == 200
    v_body = voice_ans.get_json()
    assert v_body["accepted"] is True
    assert v_body["mapped_value"] == "राहुल पाटील"

    # 8. Skip optional guardian_name
    skip_resp = client.post(
        f"/api/applications/{app_id}/answer",
        json={"text": "सोडून द्या", "language": "mr"},
    )
    assert skip_resp.status_code == 200
    assert skip_resp.get_json()["action"] == "skipped"

    # 6. Invalid mobile number rejected without advancing
    bad_mob = client.post(
        f"/api/applications/{app_id}/answer",
        json={"text": "98765", "language": "mr"},
    )
    assert bad_mob.status_code == 200
    assert bad_mob.get_json()["accepted"] is False
    assert bad_mob.get_json()["application"]["current_question"]["field_name"] == "mobile_number"

    # Valid mobile, state, district, taluka, village, skip address, landholding
    answers = [
        "माझा मोबाईल नंबर ९८७६५४३२१० आहे",
        "महाराष्ट्र",
        "सांगली",
        "वाळवा",
        "माझे गाव आष्टा आहे",
        "skip",
        "२ हेक्टर",
    ]
    for ans in answers:
        r = client.post(f"/api/applications/{app_id}/answer", json={"text": ans, "language": "mr"})
        assert r.status_code == 200
        assert r.get_json()["accepted"] is True, f"Rejected answer: {ans} -> {r.get_json()}"

    # 12. Resume application via GET
    resumed = client.get(f"/api/applications/{app_id}?language=mr")
    assert resumed.status_code == 200
    assert resumed.get_json()["application"]["is_complete"] is True

    # 7. Correct a previously entered field
    edit_resp = client.put(
        f"/api/applications/{app_id}/fields/district",
        json={"value": "कोल्हापूर", "language": "mr"},
    )
    assert edit_resp.status_code == 200
    assert edit_resp.get_json()["mapped_value"] == "कोल्हापूर"

    # PDF must be blocked before user confirmation
    pdf_blocked = client.get(f"/api/applications/{app_id}/pdf")
    assert pdf_blocked.status_code == 400

    # 9 & 10. Review + confirm + save draft
    review_resp = client.post(
        f"/api/applications/{app_id}/review",
        json={"confirm": True, "language": "mr"},
    )
    assert review_resp.status_code == 200
    assert review_resp.get_json()["application"]["is_confirmed"] is True

    draft_resp = client.post(f"/api/applications/{app_id}/save-draft", json={"language": "mr"})
    assert draft_resp.status_code == 200
    assert draft_resp.get_json()["application"]["application_status"] == "draft_confirmed"

    # 11. Generate & download PDF
    pdf_resp = client.get(f"/api/applications/{app_id}/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.mimetype == "application/pdf"
    assert pdf_resp.data[:4] == b"%PDF"
    assert (time.perf_counter() - t0) < 10.0
