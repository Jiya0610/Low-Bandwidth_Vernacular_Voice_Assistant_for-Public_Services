"""
Response Manager Module
-----------------------
Generates short, clear, polite responses in the user's selected language
(Marathi, Hindi, or English) based on the classified intent and any
candidate entities extracted from the utterance.

Strictly avoids inventing government scheme eligibility rules or benefits:
when a specific scheme is mentioned, it acknowledges the scheme name and
asks a helpful follow-up question or prepares for Objective 3 verification.
"""

from __future__ import annotations

from backend.modules.entity_extractor import EntityExtractionResult


INTENT_RESPONSES: dict[str, dict[str, str]] = {
    "greeting": {
        "mr": "नमस्कार! मी तुमची कशी मदत करू शकतो? तुम्ही सरकारी योजना, पात्रता, कागदपत्रे किंवा शेतीबद्दल विचारू शकता.",
        "hi": "नमस्ते! मैं आपकी क्या मदद कर सकता हूँ? आप सरकारी योजनाओं, पात्रता, दस्तावेजों या खेती के बारे में पूछ सकते हैं।",
        "en": "Hello! How can I help you today? You can ask about government schemes, eligibility, documents, or farming.",
    },
    "scheme_information": {
        "mr": "तुम्हाला कोणत्या सरकारी योजनेची माहिती हवी आहे? जसे की पीएम किसान, पीक विमा, रेशन कार्ड किंवा पेन्शन योजना.",
        "hi": "आपको किस सरकारी योजना की जानकारी चाहिए? जैसे पीएम किसान, फसल बीमा, राशन कार्ड या पेंशन योजना।",
        "en": "Which government scheme would you like information about? For example, PM-KISAN, Crop Insurance, Ration Card, or Pension.",
    },
    "eligibility_check": {
        "mr": "पात्रता तपासण्यासाठी तुम्हाला कोणत्या योजनेबद्दल माहिती हवी आहे ते सांगा. अधिकृत नियमांनुसार मी पुढील टप्प्यात मदत करेन.",
        "hi": "पात्रता जांचने के लिए कृपया बताएं कि आप किस योजना के बारे में पूछ रहे हैं। आधिकारिक नियमों के अनुसार मैं आगे मदद करूँगा।",
        "en": "Please tell me which scheme you want to check eligibility for, so I can guide you using verified rules.",
    },
    "required_documents": {
        "mr": "तुम्हाला कोणत्या योजनेसाठी लागणाऱ्या कागदपत्रांची माहिती हवी आहे? साधारणपणे आधार कार्ड, बँक पासबुक किंवा उत्पन्नाचा दाखला विचारला जातो.",
        "hi": "आपको किस योजना के लिए आवश्यक दस्तावेजों की जानकारी चाहिए? आमतौर पर योजना के अनुसार आधार कार्ड या बैंक पासबुक की जरूरत होती है।",
        "en": "Which scheme do you need the required documents list for? Requirements vary by scheme.",
    },
    "application_process": {
        "mr": "तुम्हाला कोणत्या योजनेचा अर्ज करण्याची प्रक्रिया जाणून घ्यायची आहे? कृपया योजनेचे नाव सांगा.",
        "hi": "आप किस योजना के आवेदन की प्रक्रिया जानना चाहते हैं? कृपया योजना का नाम बताएं।",
        "en": "Which scheme's application process would you like to know? Please mention the scheme name.",
    },
    "agricultural_information": {
        "mr": "शेतीसंबंधित मदतीसाठी कृपया तुमच्या पिकाचे नाव किंवा तुम्हाला कशाबद्दल (बियाणे, खत, पीक कर्ज, सिंचन) माहिती हवी आहे ते सांगा.",
        "hi": "खेती से जुड़ी सहायता के लिए कृपया अपनी फसल का नाम या विषय (बीज, खाद, फसल ऋण, सिंचाई) बताएं।",
        "en": "For agricultural help, please tell me your crop name or topic such as seeds, fertilizer, irrigation, or crop loan.",
    },
    "help": {
        "mr": "नक्की! तुम्हाला कोणत्या विषयात मदत हवी आहे? तुम्ही सरकारी योजना, कागदपत्रे, अर्ज प्रक्रिया किंवा शेतीबद्दल बोलू शकता.",
        "hi": "जरूर! आपको किस विषय में सहायता चाहिए? आप सरकारी योजनाओं, दस्तावेजों, आवेदन प्रक्रिया या खेती के बारे में बोल सकते हैं।",
        "en": "Sure! What do you need help with? You can ask about government schemes, documents, application steps, or farming.",
    },
    "goodbye": {
        "mr": "धन्यवाद! पुन्हा मदत हवी असल्यास माइक बटण दाबा. तुमचा दिवस शुभ असो!",
        "hi": "धन्यवाद! फिर सहायता चाहिए तो माइक बटन दबाएं। आपका दिन शुभ हो!",
        "en": "Thank you! Press the microphone anytime if you need more help. Have a nice day!",
    },
    "unknown": {
        "mr": "माफ करा, मला तुमची विनंती पूर्णपणे समजली नाही. कृपया थोडे स्पष्ट बोला किंवा तुम्हाला सरकारी योजना, कागदपत्रे, की शेतीबद्दल मदत हवी आहे ते सांगा.",
        "hi": "माफ़ कीजिए, मुझे आपका अनुरोध पूरी तरह समझ नहीं आया। कृपया स्पष्ट बोलें या बताएं कि आपको योजना, दस्तावेज, या खेती के बारे में मदद चाहिए।",
        "en": "Sorry, I did not clearly understand your request. Please repeat or say if you need help with a scheme, documents, or farming.",
    },
}


class ResponseManager:
    """Generates localized, concise responses from intent and candidate entities."""

    def generate(
        self,
        intent: str,
        language: str,
        entities: EntityExtractionResult | None = None,
    ) -> str:
        lang = language if language in {"mr", "hi", "en"} else "en"
        base_map = INTENT_RESPONSES.get(intent, INTENT_RESPONSES["unknown"])
        response = base_map.get(lang, base_map["en"])

        if not entities or not entities.entities:
            return response

        # Acknowledge detected scheme or crop as context without inventing rules
        if intent in {"scheme_information", "eligibility_check", "required_documents", "application_process"} and entities.scheme_names:
            scheme = entities.scheme_names[0]
            if lang == "mr":
                return f"तुम्ही '{scheme}' बद्दल विचारत आहात. मी तुमची विनंती नोंदवली आहे; कृपया पुढे तुम्हाला पात्रता, कागदपत्रे की अर्ज प्रक्रिया हवी आहे ते सांगा."
            if lang == "hi":
                return f"आप '{scheme}' के बारे में पूछ रहे हैं। कृपया बताएं कि आपको पात्रता, आवश्यक दस्तावेज या आवेदन प्रक्रिया की जानकारी चाहिए?"
            return f"You asked about '{scheme}'. Would you like to know the required documents, eligibility, or application steps?"

        if intent == "agricultural_information" and entities.crop_names:
            crop = entities.crop_names[0]
            if lang == "mr":
                return f"तुम्ही '{crop}' पिकाबद्दल विचारत आहात. तुम्हाला बियाणे, खत, सिंचन की बाजारभावाबद्दल माहिती हवी आहे?"
            if lang == "hi":
                return f"आप '{crop}' फसल के बारे में पूछ रहे हैं। क्या आपको बीज, खाद, सिंचाई या मंडी भाव की जानकारी चाहिए?"
            return f"You mentioned '{crop}'. Would you like guidance on seeds, fertilizer, irrigation, or market prices?"

        return response
