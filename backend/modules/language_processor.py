"""
Multilingual Language Processor Module
--------------------------------------
Processes recognized regional-language text directly in its native script
(Marathi, Hindi in Devanagari; English in Latin) without translating into
English.

Provides:
  - Script & language validation
  - Handling of common greetings, help, thanks, farewells, and basic
    conversational phrases in Marathi, Hindi, and English
  - Graceful handling of unclear/empty speech
  - A modular BaseServiceHandler / register_service_handler extension point
    for connecting future Objective 2 (NLP/Intent Recognition) and Objective 3
    (Public Service Conversation) modules.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol


SUPPORTED_LANGUAGES = {
    "mr": {
        "code": "mr",
        "name": "Marathi",
        "native_name": "मराठी",
        "bcp47": "mr-IN",
    },
    "hi": {
        "code": "hi",
        "name": "Hindi",
        "native_name": "हिन्दी",
        "bcp47": "hi-IN",
    },
    "en": {
        "code": "en",
        "name": "English",
        "native_name": "English",
        "bcp47": "en-IN",
    },
}

WELCOME_MESSAGES = {
    "mr": "नमस्कार! मी तुमचा सार्वजनिक सेवा आवाज सहाय्यक आहे. कृपया माइक बटण दाबा आणि मराठीत बोला.",
    "hi": "नमस्ते! मैं आपका सार्वजनिक सेवा आवाज़ सहायक हूँ। कृपया माइक बटन दबाएँ और हिंदी में बोलें।",
    "en": "Hello! I am your Public Services Voice Assistant. Please press the microphone button and speak in English.",
}

UNCLEAR_SPEECH_PROMPTS = {
    "mr": "माफ करा, तुमचा आवाज स्पष्ट ऐकू आला नाही. कृपया पुन्हा एकदा हळू आणि स्पष्ट बोला.",
    "hi": "माफ़ कीजिए, आपकी आवाज़ साफ़ सुनाई नहीं दी। कृपया फिर से धीरे और स्पष्ट बोलें।",
    "en": "Sorry, I could not hear that clearly. Please speak slowly and try again.",
}


@dataclass
class LanguageProcessResult:
    """Structured output of processing a user utterance."""

    original_text: str
    normalized_text: str
    language: str
    detected_script: str
    intent: str
    response_text: str
    needs_retry: bool = False
    metadata: dict = field(default_factory=dict)


class BaseServiceHandler(Protocol):
    """
    Extension interface for future NLP / Government Service modules.
    Implementations receive the preserved regional-language text and language
    code, and return a LanguageProcessResult if they handle the utterance, or None.
    """

    def handle(self, text: str, language: str) -> Optional[LanguageProcessResult]:
        ...


def detect_script(text: str) -> str:
    """Detect whether text primarily uses Devanagari or Latin script."""
    devanagari_count = sum(1 for ch in text if "\u0900" <= ch <= "\u097F")
    latin_count = sum(1 for ch in text if ("a" <= ch.lower() <= "z"))
    if devanagari_count > latin_count:
        return "devanagari"
    if latin_count > 0:
        return "latin"
    return "unknown"


def normalize_native_text(text: str) -> str:
    """
    Normalize Unicode (NFC) and collapse extra whitespace while preserving
    Devanagari matras, nuktas, and regional words intact.
    """
    nfc = unicodedata.normalize("NFC", text or "")
    collapsed = re.sub(r"\s+", " ", nfc).strip()
    return collapsed


def _strip_punctuation_for_matching(text: str) -> str:
    """Strip common punctuation for keyword matching without altering original text."""
    return re.sub(r"[।.,!?;:\"'()\-]", "", text.lower()).strip()


class LanguageProcessor:
    """
    Processes user speech text in Marathi, Hindi, and English without English
    translation, preserving native regional text for display and conversation.
    """

    def __init__(self) -> None:
        self._service_handlers: list[BaseServiceHandler | Callable[[str, str], Optional[LanguageProcessResult]]] = []

    def register_service_handler(
        self,
        handler: BaseServiceHandler | Callable[[str, str], Optional[LanguageProcessResult]],
    ) -> None:
        """
        Register an external intent/service module (for Objective 2/3 integration).
        Handlers are evaluated in registration order before basic conversational fallback.
        """
        self._service_handlers.append(handler)

    def get_welcome_message(self, language: str) -> str:
        return WELCOME_MESSAGES.get(language, WELCOME_MESSAGES["en"])

    def get_unclear_prompt(self, language: str) -> str:
        return UNCLEAR_SPEECH_PROMPTS.get(language, UNCLEAR_SPEECH_PROMPTS["en"])

    def process(self, recognized_text: str, selected_language: str) -> LanguageProcessResult:
        """
        Process recognized speech in the user's selected language.
        Preserves original text and generates a natural conversational response.
        """
        lang = selected_language if selected_language in SUPPORTED_LANGUAGES else "en"
        normalized = normalize_native_text(recognized_text)
        script = detect_script(normalized)

        if not normalized or len(normalized) < 2:
            return LanguageProcessResult(
                original_text=recognized_text,
                normalized_text=normalized,
                language=lang,
                detected_script=script,
                intent="unclear_input",
                response_text=self.get_unclear_prompt(lang),
                needs_retry=True,
            )

        # Evaluate any registered future NLP / public-service modules first
        for handler in self._service_handlers:
            result = handler.handle(normalized, lang) if hasattr(handler, "handle") else handler(normalized, lang)
            if result is not None:
                return result

        clean = _strip_punctuation_for_matching(normalized)

        if lang == "mr":
            intent, response = self._match_marathi(clean, normalized)
        elif lang == "hi":
            intent, response = self._match_hindi(clean, normalized)
        else:
            intent, response = self._match_english(clean, normalized)

        return LanguageProcessResult(
            original_text=recognized_text,
            normalized_text=normalized,
            language=lang,
            detected_script=script,
            intent=intent,
            response_text=response,
            needs_retry=False,
            metadata={"translated_to_english": False},
        )

    @staticmethod
    def _contains_any(text: str, keywords: tuple[str, ...]) -> bool:
        return any(kw in text for kw in keywords)

    def _match_marathi(self, clean: str, original: str) -> tuple[str, str]:
        if self._contains_any(clean, ("नमस्कार", "नमस्ते", "हॅलो", "हेलो", "राम राम", "जय महाराष्ट्र", "सुप्रभात")):
            return (
                "greeting",
                "नमस्कार! तुमचे स्वागत आहे. मी तुमची कशी मदत करू शकतो? तुम्ही मला रेशन कार्ड, पेन्शन किंवा इतर सरकारी सेवांबद्दल विचारू शकता.",
            )
        if self._contains_any(clean, ("कसे आहात", "कसा आहेस", "कशी आहेस", "काय चाललंय", "ठीक आहात")):
            return (
                "wellbeing",
                "मी अगदी ठीक आहे, धन्यवाद! तुम्ही कसे आहात? मी तुम्हाला काय मदत करू शकतो?",
            )
        if self._contains_any(clean, ("मदत", "सांगा", "काय करू शकतो", "माहिती", "सहाय्य")):
            return (
                "help",
                "तुम्ही माइक बटण दाबून तुमच्या भाषेत स्पष्ट बोलू शकता. सध्या मी तुमच्याशी संवाद साधू शकतो; पुढच्या टप्प्यात सरकारी योजना व प्रमाणपत्रांसाठी मदत जोडली जाईल.",
            )
        if self._contains_any(clean, ("धन्यवाद", "आभारी", "थँक्यू", "थँक्स")):
            return (
                "thanks",
                "तुमचे मनापासून स्वागत! आणखी काही मदत हवी असल्यास पुन्हा माइक दाबा.",
            )
        if self._contains_any(clean, ("बाय", "निरोप", "पुन्हा भेटू", "थांबतो", "थांबते")):
            return (
                "farewell",
                "धन्यवाद! पुन्हा भेटूया. तुमचा दिवस शुभ असो!",
            )
        if self._contains_any(clean, ("नाव", "कोण आहेस", "तुझं नाव", "तुमचे नाव")):
            return (
                "identity",
                "मी ग्रामीण नागरिकांसाठी तयार केलेला सार्वजनिक सेवा आवाज सहाय्यक आहे.",
            )
        return (
            "general_conversation",
            f"तुम्ही म्हणालात: \"{original}\". मला तुमचा संदेश समजला आहे. कृपया पुढे विचारा किंवा मदतीसाठी 'मदत' म्हणा.",
        )

    def _match_hindi(self, clean: str, original: str) -> tuple[str, str]:
        if self._contains_any(clean, ("नमस्ते", "नमस्कार", "हेलो", "प्रणाम", "सुप्रभात", "राम राम")):
            return (
                "greeting",
                "नमस्ते! आपका स्वागत है। मैं आपकी क्या मदद कर सकता हूँ? आप मुझसे सामान्य बात कर सकते हैं या सहायता के लिए पूछ सकते हैं।",
            )
        if self._contains_any(clean, ("कैसे हैं", "कैसे हो", "कैसी हैं", "क्या हाल", "ठीक हैं")):
            return (
                "wellbeing",
                "मैं बिल्कुल ठीक हूँ, धन्यवाद! आप कैसे हैं? बताइए मैं आपकी किस प्रकार सहायता कर सकता हूँ?",
            )
        if self._contains_any(clean, ("मदद", "सहायता", "बताइए", "क्या कर सकते", "जानकारी")):
            return (
                "help",
                "आप माइक बटन दबाकर अपनी भाषा में साफ़ बोल सकते हैं। अभी मैं आपसे बातचीत कर सकता हूँ; अगले चरण में सरकारी सेवाओं की जानकारी जोड़ी जाएगी।",
            )
        if self._contains_any(clean, ("धन्यवाद", "शुक्रिया", "आभार", "थैंक यू")):
            return (
                "thanks",
                "आपका बहुत-बहुत स्वागत है! यदि आपको और सहायता चाहिए तो फिर से माइक दबाएँ।",
            )
        if self._contains_any(clean, ("अलविदा", "बाय", "फिर मिलेंगे", "चलता हूँ", "चलती हूँ")):
            return (
                "farewell",
                "धन्यवाद! फिर मिलेंगे। आपका दिन शुभ हो!",
            )
        if self._contains_any(clean, ("नाम", "कौन हैं", "कौन हो", "तुम्हारा नाम", "आपका नाम")):
            return (
                "identity",
                "मैं ग्रामीण नागरिकों के लिए बनाया गया सार्वजनिक सेवा आवाज़ सहायक हूँ।",
            )
        return (
            "general_conversation",
            f"आपने कहा: \"{original}\"। मैंने आपकी बात समझ ली है। कृपया आगे पूछें या सहायता के लिए 'मदद' बोलें।",
        )

    def _match_english(self, clean: str, original: str) -> tuple[str, str]:
        if self._contains_any(clean, ("hello", "hi", "hey", "namaste", "good morning", "good afternoon", "good evening")):
            return (
                "greeting",
                "Hello! Welcome to the Public Services Voice Assistant. How can I help you today?",
            )
        if self._contains_any(clean, ("how are you", "how r u", "doing well")):
            return (
                "wellbeing",
                "I am doing well, thank you for asking! How can I assist you today?",
            )
        if self._contains_any(clean, ("help", "what can you do", "guide", "instructions")):
            return (
                "help",
                "Press the large microphone button and speak clearly in Marathi, Hindi, or English. In this stage I handle basic voice conversation; public service modules will connect next.",
            )
        if self._contains_any(clean, ("thank you", "thanks", "thank u")):
            return (
                "thanks",
                "You are welcome! Press the microphone anytime if you need anything else.",
            )
        if self._contains_any(clean, ("bye", "goodbye", "see you")):
            return (
                "farewell",
                "Goodbye! Have a wonderful day ahead.",
            )
        if self._contains_any(clean, ("your name", "who are you")):
            return (
                "identity",
                "I am the Low-Bandwidth Vernacular Voice Assistant for Public Services.",
            )
        return (
            "general_conversation",
            f"You said: \"{original}\". I received your message clearly. You can continue speaking or say 'help' for instructions.",
        )
