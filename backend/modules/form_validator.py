"""
Form Validator Module
---------------------
Validates mapped form field values and returns clear, localized error messages
in Marathi ('mr'), Hindi ('hi'), and English ('en').
Never silently modifies or fabricates missing user values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


VALID_LAND_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s+(hectare|acre|guntha|bigha)\s*$",
    re.IGNORECASE,
)
INDIAN_MOBILE_RE = re.compile(r"^[6-9]\d{9}$")
INVALID_ONLY_DIGITS_RE = re.compile(r"^\d+$")


@dataclass
class ValidationResult:
    """Validation outcome for a single form field."""

    valid: bool
    field_name: str
    value: Optional[str] = None
    error_message: Optional[str] = None


class FormValidator:
    """Field-level validator with localized Marathi, Hindi, and English messages."""

    def validate(
        self,
        field_name: str,
        value: Optional[str],
        is_required: bool = True,
        language: str = "mr",
    ) -> ValidationResult:
        lang = language if language in {"mr", "hi", "en"} else "en"
        clean = (value or "").strip()

        if not clean:
            if not is_required:
                return ValidationResult(valid=True, field_name=field_name, value="")
            return ValidationResult(
                valid=False,
                field_name=field_name,
                error_message=self._msg(
                    lang,
                    mr="ही माहिती आवश्यक आहे. कृपया स्पष्ट उत्तर पुन्हा बोला.",
                    hi="यह जानकारी आवश्यक है। कृपया स्पष्ट उत्तर फिर से बोलें।",
                    en="This field is required. Please speak your answer clearly.",
                ),
            )

        if field_name in {"full_name", "guardian_name"}:
            if len(clean) < 2 or INVALID_ONLY_DIGITS_RE.match(clean):
                return ValidationResult(
                    valid=False,
                    field_name=field_name,
                    error_message=self._msg(
                        lang,
                        mr="कृपया वैध पूर्ण नाव सांगा (फक्त अंक चालणार नाहीत).",
                        hi="कृपया सही पूरा नाम बताएं (केवल अंक मान्य नहीं हैं)।",
                        en="Please provide a valid full name (numbers only are not valid).",
                    ),
                )
            return ValidationResult(valid=True, field_name=field_name, value=clean)

        if field_name == "mobile_number":
            if not INDIAN_MOBILE_RE.match(clean):
                return ValidationResult(
                    valid=False,
                    field_name=field_name,
                    error_message=self._msg(
                        lang,
                        mr="मोबाईल नंबर अवैध किंवा अपूर्ण आहे. कृपया ६ ते ९ ने सुरू होणारा १० अंकी नंबर सांगा.",
                        hi="मोबाइल नंबर अधूरा या गलत है। कृपया 6 से 9 से शुरू होने वाला 10 अंकों का नंबर बताएं।",
                        en="Invalid or incomplete mobile number. Please provide a 10-digit Indian number starting with 6-9.",
                    ),
                )
            return ValidationResult(valid=True, field_name=field_name, value=clean)

        if field_name in {"state", "district", "taluka", "village_name"}:
            if len(clean) < 2 or INVALID_ONLY_DIGITS_RE.match(clean):
                return ValidationResult(
                    valid=False,
                    field_name=field_name,
                    error_message=self._msg(
                        lang,
                        mr="कृपया गाव/तालुका/जिल्हा/राज्याचे योग्य नाव पुन्हा सांगा.",
                        hi="कृपया गाँव/तहसील/जिला/राज्य का सही नाम फिर से बताएं।",
                        en="Please provide a valid place name.",
                    ),
                )
            return ValidationResult(valid=True, field_name=field_name, value=clean)

        if field_name == "landholding_area":
            match = VALID_LAND_RE.match(clean)
            if not match:
                return ValidationResult(
                    valid=False,
                    field_name=field_name,
                    error_message=self._msg(
                        lang,
                        mr="कृपया जमिनीचे क्षेत्रफळ आणि एकक स्पष्ट सांगा (उदा. '२ हेक्टर' किंवा '३ एकर').",
                        hi="कृपया भूमि का क्षेत्रफल और इकाई (जैसे '2 हेक्टेयर' या '3 एकड़') स्पष्ट बताएं।",
                        en="Please specify both the numeric land area and unit (e.g., '2 hectare' or '3 acre').",
                    ),
                )
            qty = float(match.group(1))
            if qty <= 0 or qty > 1000:
                return ValidationResult(
                    valid=False,
                    field_name=field_name,
                    error_message=self._msg(
                        lang,
                        mr="जमिनीचे क्षेत्रफळ शून्यापेक्षा जास्त असावे. कृपया पुन्हा तपासा.",
                        hi="भूमि का क्षेत्रफल शून्य से अधिक होना चाहिए। कृपया पुनः बताएं।",
                        en="Land area must be greater than zero. Please repeat.",
                    ),
                )
            return ValidationResult(valid=True, field_name=field_name, value=f"{match.group(1)} {match.group(2).lower()}")

        return ValidationResult(valid=True, field_name=field_name, value=clean)

    @staticmethod
    def _msg(lang: str, mr: str, hi: str, en: str) -> str:
        return mr if lang == "mr" else hi if lang == "hi" else en
