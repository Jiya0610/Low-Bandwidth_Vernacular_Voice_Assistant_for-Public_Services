"""
Application Manager Module
--------------------------
Coordinates the full Objective 3 application lifecycle:
  - Start new scheme application
  - Process spoken/text answers (map -> validate -> save -> next question)
  - Skip optional questions or go back to previous questions
  - Edit individual fields
  - Review and confirm application summary
  - Save draft in PostgreSQL (or local SQLite fallback)
  - Generate and retrieve DRAFT PDF via ReportLab
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from backend.modules.database import (
    ApplicationFieldModel,
    ApplicationModel,
    DatabaseManager,
    SchemeModel,
)
from backend.modules.form_field_mapper import FormFieldMapper
from backend.modules.form_manager import FormManager
from backend.modules.form_validator import FormValidator
from backend.modules.pdf_generator import PDFGenerator
from backend.modules.scheme_manager import SchemeManager


class ApplicationManager:
    """Service layer managing scheme applications and form-filling state."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        scheme_manager: SchemeManager,
        pdf_generator: PDFGenerator,
    ) -> None:
        self.db = db_manager
        self.schemes = scheme_manager
        self.pdf = pdf_generator
        self.mapper = FormFieldMapper()
        self.validator = FormValidator()
        self.form_manager = FormManager()

    def start_application(
        self,
        scheme_identifier: str | int,
        language: str = "mr",
        user_id: str = "anonymous_citizen",
    ) -> dict[str, Any]:
        lang = language if language in {"mr", "hi", "en"} else "mr"
        scheme = self.schemes.get_scheme(scheme_identifier, language=lang)
        if not scheme:
            raise ValueError(f"Scheme '{scheme_identifier}' not found.")
        if not scheme.get("questions"):
            raise ValueError(
                f"Scheme '{scheme['scheme_name']}' does not have an application template yet. "
                "Please select PM-KISAN for the working demonstration form."
            )

        app_id = uuid.uuid4().hex[:12]
        with self.db.get_session() as session:
            app_row = ApplicationModel(
                id=app_id,
                user_id=user_id,
                scheme_id=scheme["id"],
                language=lang,
                application_status="in_progress",
                is_confirmed=False,
                current_step=0,
            )
            session.add(app_row)
            session.commit()

        return self.get_application(app_id, language=lang)

    def get_application(self, application_id: str, language: Optional[str] = None) -> dict[str, Any]:
        with self.db.get_session() as session:
            app_row = (
                session.query(ApplicationModel)
                .filter(ApplicationModel.id == application_id)
                .first()
            )
            if not app_row:
                raise LookupError(f"Application '{application_id}' not found.")

            lang = language if language in {"mr", "hi", "en"} else app_row.language
            scheme = self.schemes.get_scheme(app_row.scheme_id, language=lang)
            questions = scheme["questions"] if scheme else []

            saved_fields = {f.field_name: f for f in app_row.fields}
            ordered_fields = []
            field_values_map: dict[str, str] = {}
            for q in questions:
                fname = q["field_name"]
                f_row = saved_fields.get(fname)
                if f_row is not None:
                    field_values_map[fname] = f_row.field_value or ""
                ordered_fields.append(
                    {
                        "field_name": fname,
                        "label": q["label"],
                        "is_required": q["is_required"],
                        "field_type": q["field_type"],
                        "field_value": f_row.field_value if f_row else None,
                        "validation_status": f_row.validation_status if f_row else "pending",
                    }
                )

            current_q = self.form_manager.get_question_at(questions, app_row.current_step)
            completed_count = sum(
                1 for item in ordered_fields if item["validation_status"] in {"valid", "skipped"}
            )
            total_count = len(questions)
            is_complete = all(
                (not item["is_required"] and item["validation_status"] == "skipped")
                or item["validation_status"] == "valid"
                for item in ordered_fields
            )

            return {
                "application_id": app_row.id,
                "user_id": app_row.user_id,
                "scheme_id": app_row.scheme_id,
                "scheme_code": scheme["scheme_code"] if scheme else "",
                "scheme_name": scheme["scheme_name"] if scheme else "",
                "language": lang,
                "application_status": app_row.application_status,
                "is_confirmed": app_row.is_confirmed,
                "current_step": app_row.current_step,
                "current_question": current_q,
                "is_complete": is_complete,
                "progress": {
                    "completed": completed_count,
                    "total": total_count,
                    "percent": round((completed_count / total_count) * 100) if total_count else 0,
                },
                "fields": ordered_fields,
                "created_at": app_row.created_at.isoformat() if app_row.created_at else None,
                "updated_at": app_row.updated_at.isoformat() if app_row.updated_at else None,
            }

    def list_applications(self, user_id: Optional[str] = None, language: str = "mr") -> list[dict[str, Any]]:
        with self.db.get_session() as session:
            query = session.query(ApplicationModel).order_by(ApplicationModel.updated_at.desc())
            if user_id:
                query = query.filter(ApplicationModel.user_id == user_id)
            rows = query.limit(20).all()
            out = []
            for r in rows:
                scheme = session.query(SchemeModel).filter(SchemeModel.id == r.scheme_id).first()
                out.append(
                    {
                        "application_id": r.id,
                        "scheme_name": scheme.scheme_name if scheme else "",
                        "language": r.language,
                        "application_status": r.application_status,
                        "is_confirmed": r.is_confirmed,
                        "current_step": r.current_step,
                        "updated_at": r.updated_at.isoformat() if r.updated_at else None,
                    }
                )
            return out

    def process_answer(
        self,
        application_id: str,
        raw_text: str,
        language: Optional[str] = None,
    ) -> dict[str, Any]:
        app_state = self.get_application(application_id, language=language)
        lang = app_state["language"]
        scheme = self.schemes.get_scheme(app_state["scheme_id"], language=lang)
        questions = scheme["questions"] if scheme else []
        step = app_state["current_step"]

        current_q = self.form_manager.get_question_at(questions, step)
        if current_q is None:
            return {
                "accepted": True,
                "assistant_prompt": self.form_manager.get_completion_prompt(lang),
                "application": app_state,
            }

        mapped = self.mapper.map_answer(
            field_name=current_q["field_name"],
            raw_text=raw_text,
            field_type=current_q["field_type"],
        )

        # Handle "go back"
        if mapped.action == "back":
            new_step = max(0, step - 1)
            with self.db.get_session() as session:
                row = session.query(ApplicationModel).filter(ApplicationModel.id == application_id).first()
                row.current_step = new_step
                row.updated_at = datetime.now(timezone.utc)
                session.commit()
            updated = self.get_application(application_id, language=lang)
            prev_q = updated["current_question"]
            return {
                "accepted": True,
                "action": "back",
                "assistant_prompt": prev_q["question"] if prev_q else self.form_manager.get_completion_prompt(lang),
                "application": updated,
            }

        # Handle "skip"
        if mapped.action == "skip":
            if current_q["is_required"]:
                return {
                    "accepted": False,
                    "action": "skip_rejected",
                    "validation_error": self.form_manager.get_required_error(lang),
                    "assistant_prompt": self.form_manager.get_required_error(lang),
                    "application": app_state,
                }
            self._upsert_field(application_id, current_q["field_name"], "", "skipped")
            next_step = step + 1
            self._set_step(application_id, next_step, confirmed=False)
            updated = self.get_application(application_id, language=lang)
            next_q = updated["current_question"]
            prompt = (
                self.form_manager.get_skip_prompt(lang, next_q["question"])
                if next_q
                else self.form_manager.get_completion_prompt(lang)
            )
            return {
                "accepted": True,
                "action": "skipped",
                "field_name": current_q["field_name"],
                "assistant_prompt": prompt,
                "application": updated,
            }

        # Validate mapped value
        validation = self.validator.validate(
            field_name=current_q["field_name"],
            value=mapped.mapped_value,
            is_required=current_q["is_required"],
            language=lang,
        )
        if not validation.valid:
            return {
                "accepted": False,
                "action": "validation_error",
                "field_name": current_q["field_name"],
                "mapped_value": mapped.mapped_value,
                "validation_error": validation.error_message,
                "assistant_prompt": validation.error_message,
                "application": app_state,
            }

        self._upsert_field(
            application_id,
            current_q["field_name"],
            validation.value or "",
            "valid",
        )
        next_step = step + 1
        self._set_step(application_id, next_step, confirmed=False)
        updated = self.get_application(application_id, language=lang)
        next_q = updated["current_question"]
        prompt = next_q["question"] if next_q else self.form_manager.get_completion_prompt(lang)

        return {
            "accepted": True,
            "action": "saved",
            "field_name": current_q["field_name"],
            "mapped_value": validation.value,
            "assistant_prompt": prompt,
            "application": updated,
        }

    def update_field(
        self,
        application_id: str,
        field_name: str,
        raw_value: str,
        language: Optional[str] = None,
    ) -> dict[str, Any]:
        app_state = self.get_application(application_id, language=language)
        lang = app_state["language"]
        target = next((f for f in app_state["fields"] if f["field_name"] == field_name), None)
        if not target:
            raise ValueError(f"Field '{field_name}' does not exist in this scheme.")

        mapped = self.mapper.map_answer(field_name, raw_value, field_type=target["field_type"])
        validation = self.validator.validate(
            field_name=field_name,
            value=mapped.mapped_value,
            is_required=target["is_required"],
            language=lang,
        )
        if not validation.valid:
            return {
                "accepted": False,
                "field_name": field_name,
                "validation_error": validation.error_message,
                "application": app_state,
            }

        self._upsert_field(application_id, field_name, validation.value or "", "valid")
        with self.db.get_session() as session:
            row = session.query(ApplicationModel).filter(ApplicationModel.id == application_id).first()
            row.is_confirmed = False
            row.updated_at = datetime.now(timezone.utc)
            session.commit()

        return {
            "accepted": True,
            "field_name": field_name,
            "mapped_value": validation.value,
            "application": self.get_application(application_id, language=lang),
        }

    def review_application(
        self,
        application_id: str,
        confirm: bool = False,
        language: Optional[str] = None,
    ) -> dict[str, Any]:
        app_state = self.get_application(application_id, language=language)
        if confirm:
            if not app_state["is_complete"]:
                raise ValueError("Cannot confirm application while required fields are missing.")
            with self.db.get_session() as session:
                row = session.query(ApplicationModel).filter(ApplicationModel.id == application_id).first()
                row.is_confirmed = True
                row.application_status = "confirmed"
                row.updated_at = datetime.now(timezone.utc)
                session.commit()
            app_state = self.get_application(application_id, language=language)
        return app_state

    def save_draft(self, application_id: str, language: Optional[str] = None) -> dict[str, Any]:
        app_state = self.get_application(application_id, language=language)
        new_status = "draft_confirmed" if app_state["is_confirmed"] else "draft_saved"
        with self.db.get_session() as session:
            row = session.query(ApplicationModel).filter(ApplicationModel.id == application_id).first()
            row.application_status = new_status
            row.updated_at = datetime.now(timezone.utc)
            session.commit()
        return self.get_application(application_id, language=language)

    def generate_pdf(self, application_id: str, language: Optional[str] = None) -> Path:
        app_state = self.get_application(application_id, language=language)
        if not app_state["is_confirmed"]:
            raise PermissionError(
                "User must review and confirm the application summary before generating the draft PDF."
            )
        return self.pdf.generate_draft_pdf(app_state)

    def _upsert_field(
        self,
        application_id: str,
        field_name: str,
        field_value: str,
        validation_status: str,
    ) -> None:
        with self.db.get_session() as session:
            existing = (
                session.query(ApplicationFieldModel)
                .filter(
                    ApplicationFieldModel.application_id == application_id,
                    ApplicationFieldModel.field_name == field_name,
                )
                .first()
            )
            if existing:
                existing.field_value = field_value
                existing.validation_status = validation_status
                existing.updated_at = datetime.now(timezone.utc)
            else:
                session.add(
                    ApplicationFieldModel(
                        application_id=application_id,
                        field_name=field_name,
                        field_value=field_value,
                        validation_status=validation_status,
                    )
                )
            session.commit()

    def _set_step(self, application_id: str, step: int, confirmed: bool = False) -> None:
        with self.db.get_session() as session:
            row = session.query(ApplicationModel).filter(ApplicationModel.id == application_id).first()
            if row:
                row.current_step = step
                row.is_confirmed = confirmed
                row.updated_at = datetime.now(timezone.utc)
                session.commit()
