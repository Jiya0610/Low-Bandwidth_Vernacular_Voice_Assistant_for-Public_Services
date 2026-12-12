"""
Form Field Mapper Module
------------------------
Maps spoken Marathi, Hindi, and English answers into structured form fields
without translating or altering the user's original names/places.

Also detects conversational control actions during form filling:
  - skip (for optional questions)
  - back / previous question
  - review / confirm
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional


DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

SKIP_PHRASES = (
    "skip",
    "pass",
    "next question",
    "सोडून द्या",
    "सोडा",
    "पुढे जा",
    "छोड़ें",
    "आगे बढ़ें",
    "स्किप",
)

BACK_PHRASES = (
    "go back",
    "previous",
    "back",
    "मागे जा",
    "मागील प्रश्न",
    "पीछे जाएं",
    "पिछला सवाल",
)

NAME_PREFIX_PATTERNS = (
    re.compile(r"^(?:माझे\s+पूर्ण\s+नाव|माझं\s+पूर्ण\s+नाव|माझे\s+नाव|माझं\s+नाव|नाव)\s+", re.UNICODE),
    re.compile(r"^(?:मेरा\s+पूरा\s+नाम|मेरा\s+नाम|नाम)\s+", re.UNICODE),
    re.compile(r"^(?:my\s+full\s+name\s+is|my\s+name\s+is|i\s+am|name\s+is)\s+", re.IGNORECASE),
)

NAME_SUFFIX_PATTERNS = (
    re.compile(r"\s+(?:आहे|असे\s+आहे)$", re.UNICODE),
    re.compile(r"\s+(?:है|हूँ)$", re.UNICODE),
)

PLACE_PREFIX_PATTERNS = (
    re.compile(
        r"^(?:माझे\s+गाव|माझं\s+गाव|माझा\s+जिल्हा|माझा\s+तालुका|माझे\s+राज्य|माझा\s+पत्ता|गाव|जिल्हा|तालुका|राज्य|पत्ता)\s+",
        re.UNICODE,
    ),
    re.compile(
        r"^(?:मेरा\s+गाँव|मेरा\s+गांव|मेरा\s+जिला|मेरी\s+तहसील|मेरा\s+राज्य|मेरा\s+पता|गाँव|गांव|जिला|तहसील|तालुका|राज्य|पता)\s+",
        re.UNICODE,
    ),
    re.compile(
        r"^(?:my\s+village\s+is|my\s+district\s+is|my\s+taluka\s+is|my\s+state\s+is|my\s+address\s+is|i\s+live\s+in|village|district|taluka|tehsil|state|address)\s+",
        re.IGNORECASE,
    ),
)

LAND_UNITS = {
    "hectare": ("hectare", "hectares", "ha", "हेक्टर", "हेक्टेयर"),
    "acre": ("acre", "acres", "एकर", "एकड़"),
    "guntha": ("guntha", "gunthas", "गुंठा", "गुंठे"),
    "bigha": ("bigha", "बीघा"),
}

SPOKEN_NUMBER_WORDS = {
    "एक": "1",
    "दोन": "2",
    "दो": "2",
    "तीन": "3",
    "चार": "4",
    "पाच": "5",
    "पाँच": "5",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "half": "0.5",
    "अर्धा": "0.5",
    "आधा": "0.5",
}


@dataclass
class MappedFieldResult:
    """Structured output of mapping a spoken answer to a target field."""

    action: str  # "value" | "skip" | "back" | "unclear"
    field_name: str
    mapped_value: Optional[str] = None
    raw_text: str = ""


class FormFieldMapper:
    """Maps Marathi, Hindi, and English spoken answers to structured form fields."""

    @staticmethod
    def _clean(text: str) -> str:
        nfc = unicodedata.normalize("NFC", text or "").strip()
        return re.sub(r"[।.!?]+$", "", nfc).strip()

    def detect_control_action(self, text: str) -> Optional[str]:
        lowered = self._clean(text).lower()
        if any(phrase in lowered for phrase in SKIP_PHRASES):
            return "skip"
        if any(phrase in lowered for phrase in BACK_PHRASES):
            return "back"
        return None

    def map_answer(self, field_name: str, raw_text: str, field_type: str = "text") -> MappedFieldResult:
        """Extract and clean the value for `field_name` from `raw_text`."""
        cleaned = self._clean(raw_text)
        if not cleaned:
            return MappedFieldResult(action="unclear", field_name=field_name, raw_text=raw_text)

        control = self.detect_control_action(cleaned)
        if control == "skip":
            return MappedFieldResult(action="skip", field_name=field_name, raw_text=raw_text)
        if control == "back":
            return MappedFieldResult(action="back", field_name=field_name, raw_text=raw_text)

        if field_type == "mobile" or field_name == "mobile_number":
            digits = self._extract_mobile_digits(cleaned)
            return MappedFieldResult(
                action="value",
                field_name=field_name,
                mapped_value=digits,
                raw_text=raw_text,
            )

        if field_type == "land" or field_name == "landholding_area":
            land_val = self._extract_land_value(cleaned)
            return MappedFieldResult(
                action="value",
                field_name=field_name,
                mapped_value=land_val,
                raw_text=raw_text,
            )

        if field_name in {"full_name", "guardian_name"}:
            name_val = self._strip_prefixes_and_suffixes(cleaned, NAME_PREFIX_PATTERNS)
            return MappedFieldResult(
                action="value",
                field_name=field_name,
                mapped_value=name_val,
                raw_text=raw_text,
            )

        if field_name in {"state", "district", "taluka", "village_name", "address"}:
            place_val = self._strip_prefixes_and_suffixes(cleaned, PLACE_PREFIX_PATTERNS)
            return MappedFieldResult(
                action="value",
                field_name=field_name,
                mapped_value=place_val,
                raw_text=raw_text,
            )

        return MappedFieldResult(
            action="value",
            field_name=field_name,
            mapped_value=cleaned,
            raw_text=raw_text,
        )

    @staticmethod
    def _strip_prefixes_and_suffixes(text: str, prefix_patterns: tuple[re.Pattern, ...]) -> str:
        val = text.strip()
        for pat in prefix_patterns:
            val = pat.sub("", val).strip()
        for pat in NAME_SUFFIX_PATTERNS:
            val = pat.sub("", val).strip()
        return re.sub(r"\s+", " ", val).strip(" ,:-")

    @staticmethod
    def _extract_mobile_digits(text: str) -> str:
        ascii_text = text.translate(DEVANAGARI_DIGITS)
        digits = re.sub(r"\D", "", ascii_text)
        # Handle +91 or leading 0 if 11-12 digits
        if len(digits) == 12 and digits.startswith("91"):
            digits = digits[2:]
        elif len(digits) == 11 and digits.startswith("0"):
            digits = digits[1:]
        return digits

    @staticmethod
    def _extract_land_value(text: str) -> str:
        ascii_text = text.translate(DEVANAGARI_DIGITS)
        lowered = ascii_text.lower()

        num_match = re.search(r"(\d+(?:\.\d+)?)", lowered)
        number_str = num_match.group(1) if num_match else ""
        if not number_str:
            for word, val in SPOKEN_NUMBER_WORDS.items():
                if word in lowered:
                    number_str = val
                    break

        unit_found = ""
        for canonical_unit, variants in LAND_UNITS.items():
            if any(v in lowered for v in variants):
                unit_found = canonical_unit
                break

        # Never assume a unit if the user did not state one
        if number_str and unit_found:
            return f"{number_str} {unit_found}"
        if number_str:
            return number_str
        return text.strip()
