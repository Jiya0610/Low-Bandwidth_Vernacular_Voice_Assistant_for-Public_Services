"""
Scheme Manager Module
---------------------
Provides localized scheme metadata, scheme selection (by code or spoken
scheme name), and form question templates from the database / JSON catalog.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from backend.modules.database import (
    PM_KISAN_TEMPLATE_PATH,
    SCHEMES_DATASET_PATH,
    ApplicationQuestionModel,
    DatabaseManager,
    SchemeModel,
)


class SchemeManager:
    """Manages government scheme catalog and localized form templates."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager
        self._catalog_cache: Optional[list[dict[str, Any]]] = None
        self._template_cache: Optional[dict[str, Any]] = None

    def _load_catalog(self) -> list[dict[str, Any]]:
        if self._catalog_cache is None:
            if SCHEMES_DATASET_PATH.is_file():
                self._catalog_cache = json.loads(SCHEMES_DATASET_PATH.read_text(encoding="utf-8"))
            else:
                self._catalog_cache = []
        return self._catalog_cache

    def _load_pm_kisan_template(self) -> dict[str, Any]:
        if self._template_cache is None and PM_KISAN_TEMPLATE_PATH.is_file():
            self._template_cache = json.loads(PM_KISAN_TEMPLATE_PATH.read_text(encoding="utf-8"))
        return self._template_cache or {"fields": []}

    def list_schemes(self, language: str = "mr") -> list[dict[str, Any]]:
        """Return all schemes with localized names and descriptions."""
        catalog = {item["scheme_code"]: item for item in self._load_catalog()}
        with self.db.get_session() as session:
            rows = session.query(SchemeModel).order_by(SchemeModel.id).all()
            result = []
            for row in rows:
                meta = catalog.get(row.scheme_code, {})
                name_key = f"scheme_name_{language}" if language in {"hi", "mr"} else "scheme_name"
                desc_key = f"description_{language}" if language in {"hi", "mr"} else "description_en"
                result.append(
                    {
                        "id": row.id,
                        "scheme_code": row.scheme_code,
                        "scheme_name": meta.get(name_key) or row.scheme_name,
                        "scheme_name_en": row.scheme_name,
                        "description": meta.get(desc_key) or row.description,
                        "official_portal": row.official_portal,
                        "has_demo_form": row.is_demo_template,
                        "question_count": len(row.questions),
                    }
                )
            return result

    def get_scheme(self, scheme_identifier: str | int, language: str = "mr") -> Optional[dict[str, Any]]:
        """Fetch a scheme by numeric ID, scheme_code, or spoken alias."""
        schemes = self.list_schemes(language=language)
        ident_str = str(scheme_identifier).strip().lower()

        # 1. Exact ID or scheme_code
        for s in schemes:
            if str(s["id"]) == ident_str or s["scheme_code"].lower() == ident_str:
                s["questions"] = self.get_scheme_questions(s["id"], language=language)
                return s

        # 2. Spoken alias match
        for meta in self._load_catalog():
            aliases = [a.lower() for a in meta.get("aliases", [])]
            if any(alias in ident_str for alias in aliases):
                for s in schemes:
                    if s["scheme_code"] == meta["scheme_code"]:
                        s["questions"] = self.get_scheme_questions(s["id"], language=language)
                        return s
        return None

    def get_scheme_questions(self, scheme_id: int, language: str = "mr") -> list[dict[str, Any]]:
        """Return ordered questions for a scheme with localized prompts and labels."""
        tpl_fields = {f["field_name"]: f for f in self._load_pm_kisan_template().get("fields", [])}
        with self.db.get_session() as session:
            questions = (
                session.query(ApplicationQuestionModel)
                .filter(ApplicationQuestionModel.scheme_id == scheme_id)
                .order_by(ApplicationQuestionModel.display_order)
                .all()
            )
            out = []
            for q in questions:
                meta = tpl_fields.get(q.field_name, {})
                q_text = (
                    q.question_mr
                    if language == "mr"
                    else q.question_hi
                    if language == "hi"
                    else q.question_en
                )
                label_key = f"label_{language}" if language in {"mr", "hi"} else "label_en"
                out.append(
                    {
                        "field_name": q.field_name,
                        "label": meta.get(label_key) or meta.get("label_en") or q.field_name,
                        "question": q_text,
                        "is_required": q.is_required,
                        "field_type": q.field_type,
                        "display_order": q.display_order,
                    }
                )
            return out
