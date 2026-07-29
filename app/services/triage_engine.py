"""
Sanjeevani Triage System - Triage Engine
=========================================
Implements evidence-based triage logic using the traffic-light system:
- RED (Emergency): Immediate medical care required
- YELLOW (Urgent): Same-day evaluation recommended
- GREEN (Routine): Home care with monitoring

IMPORTANT: This is a TRIAGE system, NOT a diagnostic tool.
The engine NEVER diagnoses diseases or prescribes medications.

MULTILINGUAL SUPPORT:
- The engine detects the user's selected language and generates responses
  in that language via the LLM.
- If the LLM is unavailable, fallback responses are still generated in the
  user's selected language using a local translation approach.
- The LLM prompt explicitly instructs the model to respond in the target language.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

from app.services.evidence_retriever import EvidenceChunk
import logging
logger = logging.getLogger(__name__)


class TriageLevel(Enum):
    RED = "emergency"
    YELLOW = "urgent"
    GREEN = "routine"


@dataclass
class TriageResult:
    """Complete triage assessment result."""
    level: TriageLevel
    level_display: str
    level_icon: str
    symptoms_identified: list
    patient_age: Optional[str]
    patient_gender: Optional[str]
    symptom_duration: Optional[str]
    severity: str
    emergency_flags: list
    recommendation: str
    rationale: str
    response_source: str = "fallback"
    evidence_sources: list = field(default_factory=list)
    evidence_summary: str = ""
    disclaimer: str = (
        "### ⚠️ IMPORTANT MEDICAL DISCLAIMER\n"
        "This tool is a **GenAI-powered health triage assistant** designed to provide guidance based on recognized medical literature. "
        "It is **NOT** a diagnostic tool and does not provide medical advice, diagnosis, or treatment. "
        "The information provided is for educational purposes and to help determine the potential urgency of your symptoms.\n\n"
        "**IF YOU ARE EXPERIENCING A MEDICAL EMERGENCY, PLEASE CONTACT EMERGENCY SERVICES IMMEDIATELY (112 in India, 102 for Ambulance).**\n\n"
        "Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition."
    )
    raw_evidence: list = field(default_factory=list)


# ─── Emergency Warning Signs (Red Flags) ─────────────────────────────────────
EMERGENCY_FLAGS = {
    "breathing": [
        "difficulty breathing", "shortness of breath", "breathing difficulty",
        "cannot breathe", "gasping", "struggling to breathe", "respiratory distress",
        "blue lips", "cyanosis", "not breathing", "stopped breathing",
        "severe asthma", "wheezing severe",
        "saas lene me taklif", "saans phulna", "dum ghutna", "saas nahi aa rahi",
        "swas kashtam", "moochu thindari", "shash kosto",
        "saans lene mein taklif", "saansein kam padna",
        "jor ka khansi", "teekhi saans", "dam tutna",
    ],
    "chest": [
        "chest pain", "chest pressure", "chest tightness", "crushing chest pain",
        "heart attack symptoms", "radiating pain to arm", "jaw pain with chest",
        "sine me dard", "chati me dard", "seene me jalan", "heart me dard",
        "nenju vali", "buker betha", "gundello noppi",
        "seene mein dard", "chhati mein dard", "dil mein dard",
    ],
    "neurological": [
        "unconscious", "lost consciousness", "seizure", "convulsion",
        "stroke symptoms", "face drooping", "arm weakness", "speech difficulty",
        "sudden weakness", "paralysis", "confusion sudden", "altered mental state",
        "unresponsive", "coma",
    ],
    "bleeding": [
        "severe bleeding", "uncontrollable bleeding", "bleeding heavily",
        "vomiting blood", "blood in vomit", "coughing blood", "blood in stool",
    ],
    "pain": [
        "severe pain", "worst headache", "sudden severe headache", "thunderclap headache",
        "severe abdominal pain", "rigid abdomen",
    ],
    "infection": [
        "high fever", "fever above 39", "fever with rash", "stiff neck",
        "fever with seizure", "sepsis signs",
    ],
    "pregnancy": [
        "vaginal bleeding during pregnancy", "severe abdominal pain pregnancy",
        "preeclampsia symptoms", "eclampsia", "no fetal movement",
    ],
    "child": [
        "not drinking", "no tears when crying", "sunken fontanelle",
        "lethargic child", "extreme drowsiness child", "child not waking",
        "continuous vomiting child",
    ],
    "general": [
        "cannot keep fluids down", "severe dehydration", "shock",
        "extremely dizzy", "fainting", "collapse",
    ],
}

# ─── Urgent Signs (Yellow Flags) ─────────────────────────────────────────────
URGENT_FLAGS = {
    "persistent": [
        "persistent fever", "fever lasting more than 3 days", "fever for days",
        "symptoms worsening", "getting worse", "not improving",
    ],
    "moderate_pain": [
        "moderate pain", "pain that doesn't go away", "recurring pain",
        "headache for weeks", "persistent headache",
    ],
    "moderate_infection": [
        "persistent cough", "cough for more than 2 weeks",
        "persistent diarrhea", "diarrhea for more than 3 days",
        "repeated vomiting",
    ],
    "vulnerable": [
        "elderly", "very old", "immunocompromised", "diabetic",
        "heart condition", "cancer", "chronic illness",
    ],
}


class TriageEngine:
    """Evidence-based triage engine with multilingual support."""

    # ─── Dialect & Colloquial Symptom Mapping ─────────────────────────────────────
    DIALECT_MAP = {
        "hi": {
            "pait me marod": "abdominal cramps",
            "saas fulna": "shortness of breath",
            "bhayanak dard": "severe pain",
            "sar fata ja raha": "severe headache",
            "chakkar aa rahe": "dizziness",
            "gabrahat": "anxiety/palpitations",
            "kamzori": "weakness",
            "behoshi": "unconsciousness",
        },
        "te": {
            "kadupu noppi": "abdominal pain",
            "moochu thindari": "difficulty breathing",
            "gundello noppi": "chest pain",
            "tala noppi": "headache",
            "nirasam": "weakness",
        }
    }

    # Triage level display text in multiple languages
    LEVEL_DISPLAY_MAP = {
        "emergency": {
            "en": "🔴 EMERGENCY — Immediate Care Required",
            "hi": "🔴 आपातकालीन — तुरंत चिकित्सा आवश्यक",
            "te": "🔴 అత్యవసరం — వెంటనే వైద్యం అవసరం",
            "ta": "🔴 அவசரம் — உடனடி மருத்துவம் தேவை",
            "bn": "🔴 জরুরি — তাৎক্ষণিক চিকিৎসা প্রয়োজন",
            "gu": "🔴 કટોકટી — તાત્કાલિક તબીબી સહાય જરૂરી",
            "mr": "🔴 आणीबाणी — तातडीची वैद्यकीय मदत आवश्यक",
            "kn": "🔴 ತುರ್ತು — ತಕ್ಷಣದ ವೈದ್ಯಕೀಯ ನೋಂದಾವಣೆ",
            "ml": "🔴 അടിയന്തരം — ഉടനടി വൈദ്യസഹായം ആവശ്യമാണ്",
        },
        "urgent": {
            "en": "🟡 URGENT — Same-Day Evaluation Recommended",
            "hi": "🟡 तत्काल — उसी दिन जांच की सलाह",
            "te": "🟡 త్వరితం — అదే రోజు పరీక్ష సిఫారసు",
            "ta": "🟡 அவசரம் — அதே நாளில் பரிசோதனை",
            "bn": "🟡 জরুরি — একই দিনে মূল্যায়ন প্রয়োজন",
            "gu": "🟡 તાત્કાલિક — આજે જ તપાસની ભલામણ",
            "mr": "🟡 तातडीचे — त्याच दिवशी तपासणी शिफारस",
            "kn": "🟡 ತುರ್ತು — ಅದೇ ದಿನ ಪರೀಕ್ಷೆ ಶಿಫಾರಸು",
            "ml": "🟡 അടിയന്തരം — അതേ ദിവസം പരിശോധന",
        },
        "routine": {
            "en": "🟢 ROUTINE — Home Care with Monitoring",
            "hi": "🟢 नियमित — घरेलू देखभाल और निगरानी",
            "te": "🟢 సాధారణం — ఇంటి వద్ద పరిశీలన",
            "ta": "🟢 வழக்கம் — வீட்டில் கண்காணிப்பு",
            "bn": "🟢 সাধারণ — বাড়িতে পর্যবেক্ষণ",
            "gu": "🟢 નિયમિત — ઘરે દેખરેખ",
            "mr": "🟢 नेहमीचे — घरी देखरेख",
            "kn": "🟢 ಸಾಮಾನ್ಯ — ಮನೆಯಲ್ಲಿ ನಿರೀಕ್ಷಣೆ",
            "ml": "🟢 സാധാരണം — വീട്ടിൽ നിരീക്ഷണം",
        },
    }

    # Disclaimer in multiple languages
    DISCLAIMER_MAP = {
        "en": (
            "### ⚠️ IMPORTANT MEDICAL DISCLAIMER\n"
            "This tool is a **GenAI-powered health triage assistant** designed to provide guidance based on recognized medical literature. "
            "It is **NOT** a diagnostic tool and does not provide medical advice, diagnosis, or treatment. "
            "The information provided is for educational purposes and to help determine the potential urgency of your symptoms.\n\n"
            "**IF YOU ARE EXPERIENCING A MEDICAL EMERGENCY, PLEASE CONTACT EMERGENCY SERVICES IMMEDIATELY (112 in India, 102 for Ambulance).**\n\n"
            "Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition."
        ),
        "hi": (
            "### ⚠️ महत्वपूर्ण चिकित्सा अस्वीकरण\n"
            "यह उपकरण मान्यता प्राप्त चिकित्सा साहित्य के आधार पर मार्गदर्शन प्रदान करने के लिए डिज़ाइन किया गया एक **GenAI-संचालित स्वास्थ्य ट्राइएज सहायक** है। "
            "यह एक **डायग्नोस्टिक टूल नहीं** है और यह चिकित्सा सलाह, निदान, या उपचार प्रदान नहीं करता है। "
            "यह जानकारी शैक्षिक उद्देश्यों के लिए है और आपके लक्षणों की संभावित तत्कालता निर्धारित करने में मदद करने के लिए है।\n\n"
            "**अगर आप किसी चिकित्सा आपातकाल का अनुभव कर रहे हैं, तो कृपया तुरंत आपातकालीन सेवाओं से संपर्क करें (भारत में 112, एम्बुलेंस के लिए 102)।**\n\n"
            "हमेशा अपने चिकित्सक या अन्य योग्य स्वास्थ्य प्रदाता से सलाह लें।"
        ),
        "te": (
            "### ⚠️ ముఖ్యమైన వైద్య ప్రకటన\n"
            "ఈ సాధనం గుర్తించబడిన వైద్య సాహిత్యం ఆధారంగా మార్గదర్శకత్వం అందించడానికి రూపొందించబడిన **GenAI-ఆధారిత ఆరోగ్య ట్రయేజ్ సహాయకుడు**. "
            "ఇది **వైద్య నిర్ధారణ సాధనం కాదు** మరియు వైద్య సలహా, రోగ నిర్ధారణ, లేదా చికిత్సను అందించదు. "
            "అందించబడిన సమాచారం విద్యా ప్రయోజనాల కోసం.\n\n"
            "**మీరు వైద్య అత్యవసర పరిస్థితిని అనుభవిస్తుంటే, దయచేసి వెంటనే అత్యవసర సేవలను సంప్రదించండి (భారతదేశంలో 112, అంబులెన్స్ కోసం 102).**\n\n"
            "ఎల్లప్పుడూ మీ వైద్యుడి సలహా తీసుకోండి."
        ),
        "ta": (
            "### ⚠️ முக்கிய மருத்துவ தகவல்\n"
            "இந்த கருவி அங்கீகரிக்கப்பட்ட மருத்துவ இலக்கியத்தின் அடிப்படையில் வழிகாட்டுதல் வழங்க வடிவமைக்கப்பட்ட **GenAI-இயக்கப்படும் ஆரோக்கிய ட்ரையேஜ் உதவியாளர்**. "
            "இது **நோய் கண்டறிதல் கருவி அல்ல**.\n\n"
            "**நீங்கள் மருத்துவ அவசர நிலையில் இருந்தால், உடனடியாக அவசர சேவைகளை தொடர்பு கொள்ளவும் (இந்தியாவில் 112, ஆம்புலன்ஸ் 102).**\n\n"
            "உங்கள் மருத்துவரின் ஆலோசனையை எப்போதும் நாடுங்கள்."
        ),
        "bn": (
            "### ⚠️ গুরুত্বপূর্ণ চিকিৎসা সতর্কতা\n"
            "এই সরঞ্জামটি স্বীকৃত চিকিৎসা সাহিত্যের উপর ভিত্তি করে নির্দেশিকা প্রদান করতে ডিজাইন করা একটি **GenAI-চালিত স্বাস্থ্য ট্রাইয়াজ সহায়ক**। "
            "এটি **রোগ নির্ণয় সরঞ্জাম নয়**।\n\n"
            "**যদি আপনি কোন চিকিৎসা জরুরি অবস্থার সম্মুখীন হন, দয়া করে অবিলম্বে জরুরি সেবায় যোগাযোগ করুন (ভারতে 112, অ্যাম্বুলেন্স 102)।**\n\n"
            "সবসময় আপনার চিকিৎসকের পরামর্শ নিন।"
        ),
        "gu": (
            "### ⚠️ મહત્વપૂર્ણ તબીબી ચેતવણી\n"
            "આ સાધન માન્ય મેડિકલ સાહિત્યના આધારે માર્ગદર્શન પૂરું પાડવા માટે ડિઝાઇન કરેલ **GenAI-સંચાલિત સ્વાસ્થ્ય ટ્રાયેજ સહાયક** છે। "
            "આ **રોગ નિદાન સાધન નથી**।\n\n"
            "**જો તમે કોઈ તબીબી કટોકટી અનુભવી રહ્યા હોવ, તો કૃપા કરીને તરત જ તાત્કાલિક સેવાઓનો સંપર્ક કરો (ભારતમાં 112, એમ્બ્યુલન્સ માટે 102)।**\n\n"
            "હંમેશા તમારા ડૉક્ટરની સલાહ લો।"
        ),
        "mr": (
            "### ⚠️ महत्त्वाची वैद्यकीय सूचना\n"
            "हे साधन मान्यताप्राप्त वैद्यकीय साहित्यावर आधारित मार्गदर्शन प्रदान करण्यासाठी डिझाइन केलेले **GenAI-संचालित आरोग्य ट्रायएज सहाय्यक** आहे। "
            "हे **रोगनिदान साधन नाही**।\n\n"
            "**जर तुम्ही वैद्यकीय आणीबाणीची परिस्थिती अनुभवत असाल, तर कृपया त्वरित आणीबाणी सेवांशी संपर्क साधा (भारतात 112, रुग्णवाहिका 102)।**\n\n"
            "नेहमी तुमच्या वैद्याचा सल्ला घ्या।"
        ),
        "kn": (
            "### ⚠️ ಮುಖ್ಯ ವೈದ್ಯಕೀಯ ಎಚ್ಚರಿಕೆ\n"
            "ಈ ಸಾಧನವು ಮಾನ್ಯತೆ ಪಡೆದ ವೈದ್ಯಕೀಯ ಸಾಹಿತ್ಯದ ಆಧಾರದ ಮೇಲೆ ಮಾರ್ಗದರ್ಶನ ನೀಡಲು ವಿನ್ಯಾಸಗೊಳಿಸಲಾದ **GenAI-ಆಧಾರಿತ ಆರೋಗ್ಯ ಟ್ರೈಯೇಜ್ ಸಹಾಯಕ**. "
            "ಇದು **ರೋಗನಿರ್ಣಯ ಸಾಧನವಲ್ಲ**।\n\n"
            "**ನೀವು ವೈದ್ಯಕೀಯ ತುರ್ತು ಸ್ಥಿತಿಯನ್ನು ಅನುಭವಿಸುತ್ತಿದ್ದರೆ, ದಯವಿಟ್ಟು ತಕ್ಷಣವೇ ತುರ್ತು ಸೇವೆಗಳನ್ನು ಸಂಪರ್ಕಿಸಿ (ಭಾರತದಲ್ಲಿ 112, ಆಂಬುಲೆನ್ಸ್ 102)।**\n\n"
            "ನಿಮ್ಮ ವೈದ್ಯರ ಸಲಹೆಯನ್ನು ಪಡೆಯಿರಿ।"
        ),
        "ml": (
            "### ⚠️ പ്രധാന വൈദ്യ മുന്നറിയിപ്പ്\n"
            "ഈ ഉപകരണം അംഗീകൃത വൈദ്യശാസ്ത്ര സാഹിത്യത്തെ അടിസ്ഥാനമാക്കി മാർഗ്ഗനിർദ്ദേശം നൽകാൻ രൂപകൽപ്പന ചെയ്ത **GenAI-പ്രവർത്തിക്കുന്ന ആരോഗ്യ ട്രൈയേജ് സഹായി** ആണ്. "
            "ഇത് **രോഗനിർണ്ണയ ഉപകരണമല്ല**。\n\n"
            "**നിങ്ങൾ ഒരു വൈദ്യ അടിയന്തിരാവസ്ഥ അനുഭവിക്കുകയാണെങ്കിൽ, ദയവായി ഉടനടി അടിയന്തിര സേവനങ്ങളെ ബന്ധപ്പെടുക (ഇന്ത്യയിൽ 112, ആംബുലൻസ് 102)।**\n\n"
            "എപ്പോഴും നിങ്ങളുടെ ഡോക്ടറുടെ ഉപദേശം തേടുക।"
        ),
    }

    def __init__(self, retriever: EvidenceChunk = None, llm_service=None):
        self.retriever = retriever
        self.llm_service = llm_service

    def assess(self, symptoms: list, age: Optional[str] = None,
               gender: Optional[str] = None,
               symptom_duration: Optional[str] = None,
               severity: str = "unknown",
               extracted_text: str = "",
               evidence: list = None,
               language: str = "en") -> TriageResult:
        """
        Perform triage assessment on the given symptoms.

        Args:
            language: ISO 639-1 language code for response output.
                      All output (recommendation, disclaimer, level display)
                      will be in this language.
        """
        # Normalize language
        language = (language or "en").strip().lower()
        if language not in self.LEVEL_DISPLAY_MAP.get("emergency", {}):
            language = "en"

        # Normalize symptoms: handle dicts (from emergency_flags) and ensure all are strings
        normalized_symptoms = []
        for s in symptoms:
            if isinstance(s, dict):
                normalized_symptoms.append(s.get('flag', s.get('category', '')))
            else:
                normalized_symptoms.append(str(s))

        symptom_text = " ".join(s.lower() for s in normalized_symptoms)
        full_text = f"{symptom_text} {extracted_text}".lower()
        
        # Apply Dialect Mapping for internal triage logic
        if language in self.DIALECT_MAP:
            for dialect, standard in self.DIALECT_MAP[language].items():
                if dialect in full_text:
                    full_text += f" {standard}"

        # Step 1: Check for emergency red flags
        emergency_flags = self._check_emergency_flags(full_text, symptom_text)

        # Step 2: Check for urgent yellow flags
        urgent_flags = self._check_urgent_flags(full_text, symptom_text)

        # Step 3: Determine triage level
        if emergency_flags:
            level = TriageLevel.RED
        elif urgent_flags:
            level = TriageLevel.YELLOW
        else:
            level = TriageLevel.GREEN

        response_source = "fallback"
        evidence_summary = ""

        # Step 4: Try to enhance with LLM first (preferred path)
        recommendation = ""
        rationale = ""

        if self.llm_service:
            enhanced_rec, enhanced_rat, response_source, evidence_summary = self._enhance_with_llm(
                level, symptoms, emergency_flags, urgent_flags,
                evidence, age, symptom_duration, severity, language
            )
            if enhanced_rec and not enhanced_rec.startswith("[LLM Error]"):
                recommendation = enhanced_rec
                rationale = enhanced_rat
                response_source = "model"

                # Infer urgency from model response
                try:
                    model_level = self._infer_level_from_model_response(enhanced_rec)
                    if model_level:
                        level = model_level
                except Exception:
                    pass
            else:
                # LLM failed - use localized fallback
                response_source = "fallback"
                recommendation = self._generate_recommendation(
                    level, symptoms, emergency_flags, urgent_flags,
                    age, symptom_duration, severity, language
                )
                rationale = self._generate_rationale(
                    level, symptoms, emergency_flags, urgent_flags,
                    age, symptom_duration, language
                )
        else:
            # No LLM available - use localized fallback
            recommendation = self._generate_recommendation(
                level, symptoms, emergency_flags, urgent_flags,
                age, symptom_duration, severity, language
            )
            rationale = self._generate_rationale(
                level, symptoms, emergency_flags, urgent_flags,
                age, symptom_duration, language
            )

        # Collect evidence sources
        evidence_sources = []
        if evidence:
            for ev in evidence[:5]:
                if hasattr(ev, 'document_title'):
                    evidence_sources.append(ev.document_title)
                elif isinstance(ev, dict):
                    evidence_sources.append(ev.get('document_title', ''))

        return TriageResult(
            level=level,
            level_display=self._get_level_display(level, language),
            level_icon=self._get_level_icon(level),
            symptoms_identified=symptoms,
            patient_age=age,
            patient_gender=gender,
            symptom_duration=symptom_duration,
            severity=severity,
            emergency_flags=emergency_flags,
            recommendation=recommendation,
            rationale=rationale,
            response_source=response_source,
            evidence_summary=evidence_summary,
            evidence_sources=evidence_sources,
            raw_evidence=evidence or [],
            disclaimer=self.DISCLAIMER_MAP.get(language, self.DISCLAIMER_MAP["en"]),
        )

    def _check_emergency_flags(self, full_text: str, symptom_text: str) -> list:
        """Check input against known emergency warning signs."""
        flags_found = []
        # Access the global EMERGENCY_FLAGS dictionary
        from app.services.triage_engine import EMERGENCY_FLAGS as GLOBAL_EMERGENCY_FLAGS
        for category, keywords in GLOBAL_EMERGENCY_FLAGS.items():
            for keyword in keywords:
                if keyword in full_text:
                    flags_found.append({
                        "category": category,
                        "flag": keyword,
                    })
                    break
        return flags_found

    def _check_urgent_flags(self, full_text: str, symptom_text: str) -> list:
        """Check input against known urgent yellow flags."""
        flags_found = []
        # Access the global URGENT_FLAGS dictionary
        from app.services.triage_engine import URGENT_FLAGS as GLOBAL_URGENT_FLAGS
        for category, keywords in GLOBAL_URGENT_FLAGS.items():
            for keyword in keywords:
                if keyword in full_text:
                    flags_found.append({
                        "category": category,
                        "flag": keyword,
                    })
                    break
        return flags_found

    def _get_level_display(self, level: TriageLevel, language: str) -> str:
        """Get triage level display text in the specified language."""
        lang_displays = self.LEVEL_DISPLAY_MAP.get(level.value, {})
        return lang_displays.get(language, lang_displays.get("en", level.value.capitalize()))

    def _generate_recommendation(self, level: TriageLevel, symptoms: list,
                                  emergency_flags: list, urgent_flags: list,
                                  age: str, duration: str, severity: str,
                                  language: str = "en") -> str:
        """Generate recommendation text based on triage level and language."""
        # Normalize symptoms to strings (defensive: LLM may return dicts)
        symptom_strs = []
        for s in (symptoms or []):
            if isinstance(s, dict):
                symptom_strs.append(s.get('flag', s.get('category', str(s))))
            else:
                symptom_strs.append(str(s))
        symptom_list = ", ".join(symptom_strs) if symptom_strs else "the symptoms described"

        # ── English fallback (original) ──
        if level == TriageLevel.RED:
            flag_descriptions = ", ".join(f["flag"] for f in emergency_flags)
            return (
                f"EMERGENCY: Your symptoms ({symptom_list}) include recognized "
                f"emergency warning signs: {flag_descriptions}.\n\n"
                f"IMMEDIATE ACTION REQUIRED:\n"
                f"1. Call your local emergency services immediately (112 in India, 911 in US)\n"
                f"2. Go to the nearest emergency department\n"
                f"3. Do NOT attempt to drive yourself\n"
                f"4. If possible, have someone stay with you\n\n"
                f"This tool cannot determine the cause of your symptoms. "
                f"Only a healthcare professional can provide a proper evaluation."
            )
        elif level == TriageLevel.YELLOW:
            flag_descriptions = ", ".join(f["flag"] for f in urgent_flags) if urgent_flags else symptom_list
            return (
                f"URGENT: Your symptoms ({symptom_list}) require prompt medical evaluation.\n\n"
                f"RECOMMENDED ACTION:\n"
                f"1. Contact your healthcare provider today for an appointment\n"
                f"2. If symptoms worsen, seek emergency care immediately\n"
                f"3. Monitor your symptoms closely\n"
                f"4. Rest and stay hydrated while awaiting your appointment\n\n"
                f"This tool cannot determine the cause of your symptoms. "
                f"Please consult a qualified healthcare professional."
            )
        else:  # GREEN
            duration_note = ""
            if duration:
                duration_note = f" (reported duration: {duration})"
            return (
                f"ROUTINE: Your symptoms ({symptom_list}){duration_note} do not appear to require "
                f"immediate emergency care.\n\n"
                f"RECOMMENDED ACTION:\n"
                f"1. Rest and stay hydrated\n"
                f"2. Monitor your symptoms over the next 24-48 hours\n"
                f"3. If symptoms persist beyond 2-3 days, consult a primary healthcare provider\n"
                f"4. If symptoms worsen at any point, seek medical attention promptly\n"
                f"5. Seek emergency care if you develop any emergency warning signs "
                f"(difficulty breathing, severe pain, high fever, etc.)\n\n"
                f"This tool cannot determine the cause of your symptoms. "
                f"For persistent or concerning symptoms, consult a healthcare professional."
            )

    def _generate_rationale(self, level: TriageLevel, symptoms: list,
                            emergency_flags: list, urgent_flags: list,
                            age: str, duration: str, language: str = "en") -> str:
        """Generate the reasoning behind the triage decision."""
        parts = []

        # Symptoms - normalize to strings (defensive against dict items)
        symptom_strs = []
        for s in (symptoms or []):
            if isinstance(s, dict):
                symptom_strs.append(s.get('flag', s.get('category', str(s))))
            else:
                symptom_strs.append(str(s))
        parts.append(f"Symptoms identified: {', '.join(symptom_strs) if symptom_strs else 'None'}")

        # Emergency flags
        if emergency_flags:
            flags = [f["flag"] for f in emergency_flags]
            parts.append(f"Emergency warning signs detected: {', '.join(flags)}")
            parts.append("These symptoms are recognized as potential indicators of "
                        "life-threatening conditions requiring immediate medical attention.")

        # Urgent flags
        if urgent_flags:
            flags = [f["flag"] for f in urgent_flags]
            parts.append(f"Urgent indicators: {', '.join(flags)}")
            parts.append("These symptoms warrant same-day medical evaluation to rule out "
                        "serious conditions.")

        # Age consideration
        if age:
            try:
                age_num = int(age)
                if age_num < 1:
                    parts.append("Patient is an infant. Infants require lower threshold "
                                "for medical evaluation.")
                elif age_num < 5:
                    parts.append("Patient is a young child. Children under 5 may deteriorate "
                                "rapidly and require careful monitoring.")
                elif age_num > 65:
                    parts.append("Patient is elderly. Older adults may present atypically "
                                "and require lower threshold for medical evaluation.")
            except (ValueError, TypeError):
                parts.append(f"Patient age: {age}")

        # Duration
        if duration:
            parts.append(f"Duration of symptoms: {duration}")

        # Level rationale
        if level == TriageLevel.RED:
            parts.append("Triage Level: EMERGENCY - Immediate medical care required")
        elif level == TriageLevel.YELLOW:
            parts.append("Triage Level: URGENT - Same-day medical evaluation recommended")
        else:
            parts.append("Triage Level: ROUTINE - Home care with monitoring recommended")

        return "\n".join(parts)

    @staticmethod
    def _clean_evidence_snippet(text: str, keywords: Optional[list[str]] = None) -> str:
        """Clean noisy document headers and select a concise sentence snippet."""
        if not text:
            return ""

        cleaned = text.replace("\r", "\n").replace("\n\n", "\n")
        lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        filtered_lines = []
        for line in lines:
            lower_line = line.lower()
            if len(line) < 60 and (
                line.isupper() or
                lower_line.startswith("aiims") or
                lower_line.startswith("icmr") or
                lower_line.startswith("study") or
                lower_line.startswith("guidelines") or
                lower_line.startswith("chapter") or
                lower_line.startswith("section") or
                lower_line.startswith("page") or
                lower_line.startswith("document") or
                lower_line.startswith("source") or
                re.match(r'^[\d\-\.\*\s]{1,10}$', line)
            ):
                continue
            if re.search(r'\b(page|table|figure|annex|index|references|contents)\b', lower_line):
                continue
            filtered_lines.append(line)

        snippet = " ".join(filtered_lines)
        snippet = re.sub(r"={2,}.*?={2,}", "", snippet)
        snippet = re.sub(r"-{2,}", " ", snippet)
        snippet = re.sub(r"\s{2,}", " ", snippet)
        snippet = snippet.strip()

        if not snippet:
            return ""

        sentences = re.split(r'(?<=[.?!])\s+', snippet)
        if keywords and sentences:
            keywords_lower = [kw.lower() for kw in keywords if kw and len(kw) > 2]
            for sentence in sentences:
                lower_sentence = sentence.lower()
                if any(kw in lower_sentence for kw in keywords_lower):
                    snippet = sentence.strip()
                    break

        if (not snippet or len(snippet) < 40) and sentences:
            for sentence in sentences:
                if len(sentence.strip()) > 40:
                    snippet = sentence.strip()
                    break

        if not snippet:
            snippet = snippet[:220].rsplit(" ", 1)[0] + "..." if len(snippet) > 220 else snippet

        if len(snippet) > 220:
            snippet = snippet[:220].rsplit(" ", 1)[0] + "..."

        return snippet

    def _infer_level_from_model_response(self, text: str) -> Optional[TriageLevel]:
        """Infer the most likely triage level from model response text."""
        if not text:
            return None

        normalized = text.strip().lower()
        if re.match(r'^(emergency|red)[:\s]', normalized):
            return TriageLevel.RED
        if re.match(r'^(urgent|yellow)[:\s]', normalized):
            return TriageLevel.YELLOW
        if re.match(r'^(routine|green)[:\s]', normalized):
            return TriageLevel.GREEN

        if re.search(r'\b(immediate (medical )?care|required.*emergency|go to (the )?(emergency|er)|call (emergency|112|911)|life[- ]threatening)\b', normalized):
            return TriageLevel.RED
        if re.search(r'\b(same[- ]day|prompt medical|seek medical evaluation|contact your (healthcare|doctor)|urgent evaluation|urgent care)\b', normalized):
            return TriageLevel.YELLOW
        if re.search(r'\b(routine care|home care|monitor|observe|watch and wait|not require immediate emergency)\b', normalized):
            return TriageLevel.GREEN

        return None

    def get_available_tools(self, location: Optional[str] = None):
        """Define tools available for function calling."""
        return [
            {
                "name": "find_nearby_care",
                "description": "Find hospitals, clinics, or emergency centers near a location.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City, town, or district name"},
                        "specialty": {"type": "string", "description": "Optional medical specialty like Pediatrics, Cardiology"}
                    },
                    "required": ["location"]
                }
            },
            {
                "name": "generate_referral",
                "description": "Generate a formal referral note for a specific hospital.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "hospital_id": {"type": "string", "description": "The unique ID of the hospital"}
                    },
                    "required": ["hospital_id"]
                }
            }
        ]

    def _enhance_with_llm(self, level: TriageLevel, symptoms: list,
                          emergency_flags: list, urgent_flags: list,
                          evidence: list,
                          age: str, duration: str, severity: str,
                          language: str = "en") -> tuple:
        """
        Use Gemma 4's large context (256K) to generate an enhanced multilingual triage response.
        """
        # Prepare expanded evidence text for Gemma 4's large context
        evidence_text = ""
        evidence_summary = ""
        if evidence:
            # We can include more evidence with Gemma 4's large context
            for ev in evidence[:15]: 
                text = ev.text if hasattr(ev, 'text') else ev.get('text', '')
                source = ev.document_title if hasattr(ev, 'document_title') else ev.get('document_title', '')
                # Include more context from each chunk
                snippet = text.strip()[:1000] 
                evidence_text += f"\n--- Source: {source} ---\n{snippet}\n"
                
                clean_snippet = self._clean_evidence_snippet(text, keywords=symptoms)
                if clean_snippet:
                    evidence_summary += f"- {source}: \"{clean_snippet}\"\n"

        lang_map = {
            "en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil",
            "bn": "Bengali", "gu": "Gujarati", "mr": "Marathi",
            "kn": "Kannada", "ml": "Malayalam"
        }
        target_lang = lang_map.get(language, "English")

        # Enhanced prompt for Gemma 4's large context
        llm_prompt = f"""### SANJEEVANI MEDICAL TRIAGE SYSTEM (Powered by Gemma 4)

### TARGET LANGUAGE: {target_lang}
### CRITICAL: RESPOND ONLY IN {target_lang}.

### PATIENT CASE DATA:
- PRIMARY SYMPTOMS: {', '.join(symptoms)}
- DURATION: {duration or 'Not specified'}
- CALCULATED URGENCY: {level.value.upper()}
- RED FLAGS IDENTIFIED: {[f['flag'] for f in emergency_flags] if emergency_flags else 'NONE'}
- YELLOW FLAGS IDENTIFIED: {[f['flag'] for f in urgent_flags] if urgent_flags else 'NONE'}
- PATIENT AGE: {age or 'Not specified'}
- REPORTED SEVERITY: {severity}

### MEDICAL EVIDENCE BASE (LARGE CONTEXT):
{evidence_text if evidence_text else 'Standard clinical triage protocols.'}

### INSTRUCTIONS FOR GEMMA 4:
1. Analyze the symptoms against the provided medical evidence.
2. Determine if the calculated urgency ({level.value.upper()}) is appropriate based on the evidence.
3. Generate a comprehensive triage recommendation in {target_lang}.
4. Provide 3-5 specific, actionable next steps in {target_lang}.
5. Synthesize a concise evidence summary citing the provided sources in {target_lang}.
6. MAINTAIN PROFESSIONAL CLINICAL TONE. DO NOT DIAGNOSE.

### RESPONSE STRUCTURE (IN {target_lang}):
[EMERGENCY/URGENT/ROUTINE]: [Comprehensive recommendation]

Action Plan:
1. [Actionable Step 1]
2. [Actionable Step 2]
3. [Actionable Step 3]

Clinical Rationale:
[Explain why this triage level was chosen based on the evidence and symptoms]

Evidence Summary:
- [Source Name]: [Key clinical guidance from this source]"""

        # Increase patience for model response
        max_retries = 2
        for attempt in range(max_retries):
            try:
                logger.info(f"Attempt {attempt + 1}: Generating enhanced triage response (timeout={self.llm_service.settings.LLM_REQUEST_TIMEOUT_SECONDS}s)")
                enhanced = self.llm_service.generate(llm_prompt, temperature=0.3)
                
                # Only fallback if there's a hard error prefix AND we've exhausted retries
                if enhanced and not enhanced.startswith("[LLM Error]"):
                    enhanced_rat = f"Assessment based on {target_lang} symptoms and retrieved medical guidelines."
                    return enhanced, enhanced_rat, "model", evidence_summary
                
                logger.warning(f"LLM returned error or empty response: {enhanced[:100] if enhanced else 'None'}")
            except Exception as e:
                logger.error(f"LLM generation attempt {attempt + 1} failed: {str(e)}")
            
            # If we're here, the attempt failed. If it's the last attempt, we'll exit the loop.

        # Fallback to hardcoded recommendation
        recommendation = self._generate_recommendation(
            level, symptoms, emergency_flags, urgent_flags,
            age, duration, severity, language
        )
        rationale = self._generate_rationale(
            level, symptoms, emergency_flags, urgent_flags,
            age, duration, language
        )
        return recommendation, rationale, "fallback", evidence_summary

    @staticmethod
    def _get_level_icon(level: TriageLevel) -> str:
        """Get icon for triage level."""
        icons = {
            TriageLevel.RED: "🔴",
            TriageLevel.YELLOW: "🟡",
            TriageLevel.GREEN: "🟢",
        }
        return icons.get(level, "⚪")
