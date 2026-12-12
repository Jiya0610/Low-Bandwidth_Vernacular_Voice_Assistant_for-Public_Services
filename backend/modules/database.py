"""
Database Integration Module (SQLAlchemy + PostgreSQL)
-----------------------------------------------------
Uses the DATABASE_URL environment variable (e.g. PostgreSQL:
  postgresql+psycopg://USER:PASSWORD@localhost:5432/vernacular_voice_assistant)
Never hardcodes database passwords in source code.

For offline/local development or automated tests when DATABASE_URL is not
configured, falls back cleanly to a local SQLite database while preserving
the exact same SQLAlchemy schema (`schemes`, `applications`,
`application_fields`, `application_questions`).
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_LOCAL_DB = BASE_DIR / "cache" / "local_applications.db"
SCHEMES_DATASET_PATH = BASE_DIR / "datasets" / "scheme_forms" / "schemes.json"
PM_KISAN_TEMPLATE_PATH = BASE_DIR / "templates" / "application_templates" / "pm_kisan_demo.json"


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for Objective 3 tables."""


class SchemeModel(Base):
    __tablename__ = "schemes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    scheme_code = Column(String(64), unique=True, nullable=False)
    scheme_name = Column(String(200), nullable=False)
    description = Column(Text, nullable=False)
    language = Column(String(16), nullable=False, default="en")
    official_portal = Column(String(255), nullable=True)
    is_demo_template = Column(Boolean, nullable=False, default=True)

    questions = relationship(
        "ApplicationQuestionModel",
        back_populates="scheme",
        cascade="all, delete-orphan",
        order_by="ApplicationQuestionModel.display_order",
    )
    applications = relationship("ApplicationModel", back_populates="scheme")


class ApplicationModel(Base):
    __tablename__ = "applications"

    id = Column(String(64), primary_key=True)
    user_id = Column(String(128), nullable=False, default="anonymous_citizen")
    scheme_id = Column(Integer, ForeignKey("schemes.id", ondelete="CASCADE"), nullable=False)
    language = Column(String(16), nullable=False, default="mr")
    application_status = Column(String(32), nullable=False, default="in_progress")
    is_confirmed = Column(Boolean, nullable=False, default=False)
    current_step = Column(Integer, nullable=False, default=0)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    scheme = relationship("SchemeModel", back_populates="applications")
    fields = relationship(
        "ApplicationFieldModel",
        back_populates="application",
        cascade="all, delete-orphan",
    )


class ApplicationFieldModel(Base):
    __tablename__ = "application_fields"
    __table_args__ = (UniqueConstraint("application_id", "field_name", name="uq_app_field"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    application_id = Column(
        String(64), ForeignKey("applications.id", ondelete="CASCADE"), nullable=False
    )
    field_name = Column(String(64), nullable=False)
    field_value = Column(Text, nullable=True)
    validation_status = Column(String(32), nullable=False, default="pending")
    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    application = relationship("ApplicationModel", back_populates="fields")


class ApplicationQuestionModel(Base):
    __tablename__ = "application_questions"
    __table_args__ = (UniqueConstraint("scheme_id", "field_name", name="uq_scheme_question"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    scheme_id = Column(Integer, ForeignKey("schemes.id", ondelete="CASCADE"), nullable=False)
    field_name = Column(String(64), nullable=False)
    question_en = Column(Text, nullable=False)
    question_hi = Column(Text, nullable=False)
    question_mr = Column(Text, nullable=False)
    is_required = Column(Boolean, nullable=False, default=True)
    field_type = Column(String(32), nullable=False, default="text")
    display_order = Column(Integer, nullable=False, default=0)

    scheme = relationship("SchemeModel", back_populates="questions")


class DatabaseManager:
    """Manages SQLAlchemy engine, sessions, schema initialization, and seeding."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        env_url = database_url or os.getenv("DATABASE_URL")
        if env_url:
            self.database_url = env_url
            self.backend_type = "postgresql" if "postgres" in env_url.lower() else "custom"
        else:
            DEFAULT_LOCAL_DB.parent.mkdir(parents=True, exist_ok=True)
            self.database_url = f"sqlite:///{DEFAULT_LOCAL_DB}"
            self.backend_type = "sqlite_local_fallback"
            logger.info(
                "DATABASE_URL not set; using local SQLite fallback at %s",
                DEFAULT_LOCAL_DB,
            )

        connect_args = {"check_same_thread": False} if self.database_url.startswith("sqlite") else {}
        self.engine = create_engine(
            self.database_url,
            future=True,
            pool_pre_ping=True,
            connect_args=connect_args,
        )
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    def init_db_and_seed(self) -> None:
        """Create tables if missing and seed default schemes/questions idempotently."""
        Base.metadata.create_all(self.engine)
        with self.SessionLocal() as session:
            self._seed_defaults(session)

    def get_session(self) -> Session:
        return self.SessionLocal()

    def _seed_defaults(self, session: Session) -> None:
        if not SCHEMES_DATASET_PATH.is_file():
            return

        schemes_data = json.loads(SCHEMES_DATASET_PATH.read_text(encoding="utf-8"))
        for item in schemes_data:
            existing = (
                session.query(SchemeModel)
                .filter(SchemeModel.scheme_code == item["scheme_code"])
                .first()
            )
            if existing is None:
                existing = SchemeModel(
                    scheme_code=item["scheme_code"],
                    scheme_name=item["scheme_name"],
                    description=item["description_en"],
                    language="en",
                    official_portal=item.get("official_portal"),
                    is_demo_template=bool(item.get("has_demo_form", False)),
                )
                session.add(existing)
                session.flush()

            if item["scheme_code"] == "pm_kisan" and PM_KISAN_TEMPLATE_PATH.is_file():
                tpl = json.loads(PM_KISAN_TEMPLATE_PATH.read_text(encoding="utf-8"))
                for idx, q in enumerate(tpl.get("fields", [])):
                    q_exists = (
                        session.query(ApplicationQuestionModel)
                        .filter(
                            ApplicationQuestionModel.scheme_id == existing.id,
                            ApplicationQuestionModel.field_name == q["field_name"],
                        )
                        .first()
                    )
                    if q_exists is None:
                        session.add(
                            ApplicationQuestionModel(
                                scheme_id=existing.id,
                                field_name=q["field_name"],
                                question_en=q["question_en"],
                                question_hi=q["question_hi"],
                                question_mr=q["question_mr"],
                                is_required=bool(q.get("is_required", True)),
                                field_type=q.get("field_type", "text"),
                                display_order=idx,
                            )
                        )
        session.commit()
