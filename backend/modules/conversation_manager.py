"""
Conversation Manager Module
---------------------------
Manages per-session multilingual conversation state, language selection,
turn history, and welcome/clear lifecycle.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Optional

from backend.modules.language_processor import SUPPORTED_LANGUAGES


@dataclass
class ConversationMessage:
    """Single message turn in the user-assistant conversation."""

    id: str
    role: str  # "user" | "assistant" | "system"
    text: str
    language: str
    timestamp: str
    audio_url: Optional[str] = None
    intent: Optional[str] = None
    engine_info: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ConversationSession:
    """In-memory state for a single user session."""

    session_id: str
    language: str = "mr"
    messages: list[ConversationMessage] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ConversationManager:
    """Thread-safe manager for voice assistant conversation sessions."""

    def __init__(self, max_history: int = 50) -> None:
        self._sessions: dict[str, ConversationSession] = {}
        self._lock = threading.Lock()
        self.max_history = max_history

    def get_or_create_session(self, session_id: Optional[str], language: str = "mr") -> ConversationSession:
        lang = language if language in SUPPORTED_LANGUAGES else "mr"
        sid = session_id.strip() if session_id and session_id.strip() else str(uuid.uuid4())
        with self._lock:
            if sid not in self._sessions:
                self._sessions[sid] = ConversationSession(session_id=sid, language=lang)
            else:
                self._sessions[sid].language = lang
                self._sessions[sid].updated_at = datetime.now(timezone.utc).isoformat()
            return self._sessions[sid]

    def add_turn(
        self,
        session_id: str,
        language: str,
        user_text: str,
        assistant_text: str,
        audio_url: Optional[str] = None,
        intent: Optional[str] = None,
        engine_info: Optional[dict] = None,
    ) -> tuple[ConversationMessage, ConversationMessage]:
        now = datetime.now(timezone.utc).isoformat()
        user_msg = ConversationMessage(
            id=str(uuid.uuid4()),
            role="user",
            text=user_text,
            language=language,
            timestamp=now,
        )
        assistant_msg = ConversationMessage(
            id=str(uuid.uuid4()),
            role="assistant",
            text=assistant_text,
            language=language,
            timestamp=now,
            audio_url=audio_url,
            intent=intent,
            engine_info=engine_info or {},
        )
        with self._lock:
            session = self._sessions.setdefault(
                session_id, ConversationSession(session_id=session_id, language=language)
            )
            session.language = language
            session.messages.extend([user_msg, assistant_msg])
            if len(session.messages) > self.max_history:
                session.messages = session.messages[-self.max_history :]
            session.updated_at = now
        return user_msg, assistant_msg

    def clear_session(self, session_id: str) -> bool:
        with self._lock:
            if session_id in self._sessions:
                self._sessions[session_id].messages.clear()
                self._sessions[session_id].updated_at = datetime.now(timezone.utc).isoformat()
                return True
            return False

    def get_history(self, session_id: str) -> list[dict]:
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return []
            return [m.to_dict() for m in session.messages]
