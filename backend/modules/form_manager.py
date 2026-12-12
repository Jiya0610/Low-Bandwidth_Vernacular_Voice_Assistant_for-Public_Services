"""
Form Manager Module
-------------------
Manages the step-by-step conversational Q&A state for an application:
  - Tracks current question index
  - Supports advancing, skipping optional fields, and going back to previous questions
  - Generates localized prompts for completion/review
"""

from __future__ import annotations

from typing import Any, Optional


COMPLETION_PROMPTS = {
    "mr": "सर्व आवश्यक माहिती गोळा झाली आहे! कृपया तुमचा अर्ज तपासा, खात्री करा आणि नंतर मसुदा (PDF) सेव्ह करा.",
    "hi": "सभी आवश्यक जानकारी एकत्र हो गई है! कृपया अपने आवेदन की समीक्षा करें, पुष्टि करें और फिर ड्राफ्ट (PDF) सेव करें।",
    "en": "All required information has been collected! Please review your application summary, confirm it, and save your draft PDF.",
}

SKIPPED_OPTIONAL_PROMPTS = {
    "mr": "हा ऐच्छिक प्रश्न वगळला आहे. पुढील प्रश्न:",
    "hi": "यह वैकल्पिक प्रश्न छोड़ दिया गया है। अगला प्रश्न:",
    "en": "Optional question skipped. Next question:",
}

CANNOT_SKIP_REQUIRED = {
    "mr": "हा प्रश्न आवश्यक आहे, तो वगळता येणार नाही. कृपया उत्तर द्या.",
    "hi": "यह प्रश्न आवश्यक है, इसे छोड़ा नहीं जा सकता। कृपया उत्तर दें।",
    "en": "This question is required and cannot be skipped. Please provide an answer.",
}


class FormManager:
    """Stateless helper operating on ordered scheme questions and current step."""

    @staticmethod
    def get_question_at(questions: list[dict[str, Any]], step: int) -> Optional[dict[str, Any]]:
        if 0 <= step < len(questions):
            return questions[step]
        return None

    @staticmethod
    def next_unanswered_step(
        questions: list[dict[str, Any]],
        field_values: dict[str, str],
        start_from: int = 0,
    ) -> int:
        for idx in range(max(0, start_from), len(questions)):
            fname = questions[idx]["field_name"]
            if fname not in field_values:
                return idx
        return len(questions)

    @staticmethod
    def get_completion_prompt(language: str) -> str:
        return COMPLETION_PROMPTS.get(language, COMPLETION_PROMPTS["en"])

    @staticmethod
    def get_skip_prompt(language: str, next_question: str) -> str:
        prefix = SKIPPED_OPTIONAL_PROMPTS.get(language, SKIPPED_OPTIONAL_PROMPTS["en"])
        return f"{prefix} {next_question}"

    @staticmethod
    def get_required_error(language: str) -> str:
        return CANNOT_SKIP_REQUIRED.get(language, CANNOT_SKIP_REQUIRED["en"])
