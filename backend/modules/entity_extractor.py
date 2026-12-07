"""
Entity and Keyword Extractor Module
-----------------------------------
Extracts candidate domain entities from Marathi, Hindi, and English text:
  - scheme_names
  - crop_names
  - document_names
  - village_names
  - agricultural_terms

All extracted entities are marked `confirmed: False` so future Objective 3
(Automated Government Form Filling) never treats a detected keyword as a
confirmed user-provided form value without explicit user confirmation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any


SCHEME_LEXICON: dict[str, tuple[str, ...]] = {
    "PM-KISAN": ("पीएम किसान", "pm kisan", "pm-kisan", "किसान सन्मान", "किसान सम्मान", "शेतकरी सन्मान"),
    "Pik Vima (Crop Insurance)": ("पीक विमा", "पिक विमा", "फसल बीमा", "pik vima", "fasal bima", "crop insurance"),
    "Ladki Bahin Yojana": ("लाडकी बहीण", "लाड़की बहिन", "ladki bahin"),
    "Ration Card Scheme": ("रेशन कार्ड", "राशन कार्ड", "ration card", "रेशन"),
    "Pension Scheme": ("पेन्शन", "पेंशन", "pension", "निराधार", "वृद्धापकाळ", "वृद्धावस्था"),
    "Ayushman Bharat": ("आयुष्मान भारत", "आयुष्मान", "ayushman", "आरोग्य योजना"),
    "Awas Yojana (Housing)": ("आवास योजना", "घरकुल", "awas yojana", "pmay"),
}

CROP_LEXICON: dict[str, tuple[str, ...]] = {
    "Soybean": ("सोयाबीन", "soybean", "soya"),
    "Cotton": ("कापूस", "कपास", "cotton"),
    "Wheat": ("गहू", "गेहूं", "गेहूँ", "wheat"),
    "Rice": ("तांदूळ", "भात", "धान", "चावल", "rice", "paddy"),
    "Sugarcane": ("ऊस", "गन्ना", "sugarcane"),
    "Onion": ("कांदा", "प्याज", "onion"),
    "Jowar": ("ज्वारी", "ज्वार", "jowar"),
    "Bajra": ("बाजरी", "बाजरा", "bajra"),
    "Tur (Pigeon Pea)": ("तूर", "अरहर", "तुअर", "tur"),
}

DOCUMENT_LEXICON: dict[str, tuple[str, ...]] = {
    "Aadhaar Card": ("आधार कार्ड", "आधार", "aadhaar", "aadhar"),
    "PAN Card": ("पॅन कार्ड", "पैन कार्ड", "pan card"),
    "7/12 Extract (Satbara / Khatauni)": ("सातबारा", "7/12", "७/१२", "खतौनी", "जमीन उतारा", "satbara"),
    "Income Certificate": ("उत्पन्नाचा दाखला", "आय प्रमाण पत्र", "income certificate", "उत्पन्न दाखला"),
    "Bank Passbook": ("बँक पासबुक", "बैंक पासबुक", "पासबुक", "bank passbook", "खाते पुस्तक"),
    "Ration Card": ("रेशन कार्ड", "राशन कार्ड", "ration card"),
    "Caste Certificate": ("जात प्रमाणपत्र", "जाति प्रमाण पत्र", "caste certificate"),
    "Domicile Certificate": ("रहिवासी दाखला", "निवास प्रमाण पत्र", "domicile"),
}

AGRICULTURAL_TERMS_LEXICON: dict[str, tuple[str, ...]] = {
    "Seeds": ("बियाणे", "बीज", "seeds", "seed"),
    "Fertilizer": ("खत", "खाद", "उर्वरक", "fertilizer", "urea"),
    "Irrigation": ("सिंचन", "पाणी", "सिंचाई", "irrigation", "drip"),
    "Crop Loan": ("पीक कर्ज", "पिक कर्ज", "फसल ऋण", "किसान क्रेडिट", "crop loan", "kcc"),
    "Market Price": ("बाजारभाव", "बाजार भाव", "मंडी भाव", "market price", "msp"),
    "Pest / Disease": ("रोग", "कीड", "कीट", "pest", "disease"),
}

# Candidate village name patterns (e.g., "गाव शिरपूर", "गाँव रामपुर", "village Shirpur")
VILLAGE_PATTERNS = (
    re.compile(r"(?:गाव|गाँव|मुक्काम|पोस्ट)\s+([\u0900-\u097FA-Za-z]{2,30})", re.UNICODE),
    re.compile(r"(?:village|gram)\s+([A-Za-z]{2,30})", re.IGNORECASE),
)


@dataclass
class ExtractedEntity:
    """Candidate entity extracted from user text (unconfirmed until verified)."""

    entity_type: str
    canonical_value: str
    matched_text: str
    confirmed: bool = False  # Never assume detected keywords are confirmed form values


@dataclass
class EntityExtractionResult:
    """Structured container of all candidate entities found in an utterance."""

    entities: list[ExtractedEntity] = field(default_factory=list)
    scheme_names: list[str] = field(default_factory=list)
    crop_names: list[str] = field(default_factory=list)
    document_names: list[str] = field(default_factory=list)
    village_names: list[str] = field(default_factory=list)
    agricultural_terms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entities": [asdict(e) for e in self.entities],
            "scheme_names": self.scheme_names,
            "crop_names": self.crop_names,
            "document_names": self.document_names,
            "village_names": self.village_names,
            "agricultural_terms": self.agricultural_terms,
        }


class EntityExtractor:
    """
    Multilingual regex + lexicon entity extractor for Marathi, Hindi, and English.
    """

    @staticmethod
    def _match_lexicon(
        text_lower: str,
        lexicon: dict[str, tuple[str, ...]],
        entity_type: str,
    ) -> list[ExtractedEntity]:
        found: list[ExtractedEntity] = []
        for canonical, variants in lexicon.items():
            for variant in variants:
                v_lower = variant.lower()
                if v_lower in text_lower:
                    found.append(
                        ExtractedEntity(
                            entity_type=entity_type,
                            canonical_value=canonical,
                            matched_text=variant,
                            confirmed=False,
                        )
                    )
                    break
        return found

    def extract(self, text: str) -> EntityExtractionResult:
        """Extract candidate entities from preserved regional or English text."""
        normalized = unicodedata.normalize("NFC", text or "").strip()
        if not normalized:
            return EntityExtractionResult()

        text_lower = normalized.lower()

        schemes = self._match_lexicon(text_lower, SCHEME_LEXICON, "scheme_name")
        crops = self._match_lexicon(text_lower, CROP_LEXICON, "crop_name")
        docs = self._match_lexicon(text_lower, DOCUMENT_LEXICON, "document_name")
        agri = self._match_lexicon(text_lower, AGRICULTURAL_TERMS_LEXICON, "agricultural_term")

        villages: list[ExtractedEntity] = []
        seen_villages: set[str] = set()
        for pattern in VILLAGE_PATTERNS:
            for match in pattern.finditer(normalized):
                candidate = match.group(1).strip(".,!?।")
                if candidate and candidate.lower() not in seen_villages:
                    seen_villages.add(candidate.lower())
                    villages.append(
                        ExtractedEntity(
                            entity_type="village_name",
                            canonical_value=candidate,
                            matched_text=match.group(0),
                            confirmed=False,
                        )
                    )

        all_entities = schemes + crops + docs + villages + agri
        return EntityExtractionResult(
            entities=all_entities,
            scheme_names=[e.canonical_value for e in schemes],
            crop_names=[e.canonical_value for e in crops],
            document_names=[e.canonical_value for e in docs],
            village_names=[e.canonical_value for e in villages],
            agricultural_terms=[e.canonical_value for e in agri],
        )
