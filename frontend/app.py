"""
Sanjeevani Triage System - Streamlit Conversational UI
=======================================================
Professional AI-chat-style interface with:
- Dark/Light mode toggle
- Multimodal input (text, file upload, audio)
- Triage result display with color coding
- Evidence source display
- Multilingual support (UI + model input/output)
- Session management

MULTILINGUAL KEY: When a language is selected, ALL of the following
use that language:
- UI labels and text
- Audio transcription (Whisper forced to that language)
- LLM prompt (model instructed to respond in that language)
- Disclaimer and triage level display
"""

import os
import json
import uuid

import streamlit as st
import httpx
try:
    from audio_recorder_streamlit import audio_recorder
except ImportError:
    audio_recorder = None

# ─── Configuration ──────────────────────────────────────────────────────────
API_BASE = os.getenv("API_BASE", "http://localhost:8000")
SESSION_TIMEOUT = 3600
REQUEST_TIMEOUT_SECONDS = int(os.getenv("LLM_REQUEST_TIMEOUT_SECONDS", "1800"))

# ─── Language Configuration ─────────────────────────────────────────────────
LANGUAGE_CODE_MAP = {
    "Auto-detect": None,
    "English": "en",
    "Hindi (हिंदी)": "hi",
    "Telugu (తెలుగు)": "te",
    "Tamil (தமிழ்)": "ta",
    "Bengali (বাংলা)": "bn",
    "Gujarati (ગુજરાતી)": "gu",
    "Marathi (मराठी)": "mr",
    "Kannada (ಕನ್ನಡ)": "kn",
    "Malayalam (മലയാളം)": "ml",
}

# Full UI translations for each language
UI_TRANSLATIONS = {
    "en": {
        "title": "🏥 Sanjeevani",
        "subtitle": "Multilingual Health Triage Assistant",
        "how_it_works": "💡 **How it works:** Describe your symptoms in your local language or upload a report. Our AI will analyze the urgency and provide evidence-based guidance.",
        "evidence_caption": "Evidence-based health triage | Does NOT diagnose | Consult healthcare professionals for medical decisions",
        "input_settings": "### Input Settings",
        "age_label": "Patient Age (optional)",
        "gender_label": "Gender (optional)",
        "attach_file": "### Attach File",
        "system_status": "### System Status",
        "disclaimer": "### ⚠️ Disclaimer",
        "disclaimer_text": "This tool provides health triage guidance only. It does NOT diagnose medical conditions or prescribe treatment. Always consult a qualified healthcare professional.",
        "clear_chat": "🗑️ Clear Chat",
        "voice_input": "### 🎤 Voice Input",
        "text_placeholder": "Example: I have had fever and cough for 3 days. Today I started having difficulty breathing.",
        "send_button": "🚀 Send for Triage Assessment",
        "tabs": ["💬 Text Input", "📎 File Upload"],
        "describe_symptoms": "Describe your symptoms:",
        "transcribe_button": "📝 Transcribe & Triage Voice",
        "recording_text": "Click to record symptoms",
        "analyze_file": "📊 Analyze File",
        "retry_api": "Retry API Connection",
        "api_connected": "API Connected",
        "api_not_connected": "API Not Connected",
        "processing_voice": "Processing Voice Input...",
        "transcribing": "Transcribing audio...",
        "processing_triage": "Performing Triage Assessment...",
        "triage_complete": "Triage Complete!",
        "thinking": "Assistant is thinking... (this may take a few seconds)",
        "analyzing": "Analyzing symptoms and retrieving medical evidence...",
        "request_in_flight": "Request in progress — please wait for the current assessment to finish.",
        "emergency_flags_label": "Emergency Flags:",
        "duration_label": "Duration:",
        "response_source_label": "Response Origin:",
        "evidence_summary_label": "**Evidence Summary:**",
        "evidence_sources_title": "📚 Evidence Sources Consulted",
        "upload_file_placeholder": "Upload clinical report, lab result, or image",
        "select_language_label": "🌐 Select Language",
        "select_language_help": "Select the language for your input and response. This language will be used for voice transcription AND the AI response.",
        "voice_warning": "Voice input component not installed. Run `pip install audio-recorder-streamlit` to enable.",
        "select_audio_model": "Select Voice Transcription Model",
    },
    "hi": {
        "title": "🏥 संजीवनी",
        "subtitle": "बहुभाषी स्वास्थ्य ट्राइएज सहायक",
        "how_it_works": "💡 **कैसे काम करता है:** अपनी स्थानीय भाषा में लक्षणों का वर्णन करें या रिपोर्ट अपलोड करें। हमारा AI आपातकाल की जांच करेगा और साक्ष्य-आधारित मार्गदर्शन प्रदान करेगा।",
        "evidence_caption": "साक्ष्य-आधारित स्वास्थ्य ट्राइएज | निदान नहीं करता | चिकित्सा निर्णयों के लिए स्वास्थ्य पेशेवरों से परामर्श करें",
        "input_settings": "### इनपुट सेटिंग्स",
        "age_label": "रोगी की आयु (वैकल्पिक)",
        "gender_label": "लिंग (वैकल्पिक)",
        "attach_file": "### फ़ाइल संलग्न करें",
        "system_status": "### सिस्टम स्थिति",
        "disclaimer": "### ⚠️ अस्वीकरण",
        "disclaimer_text": "यह उपकरण केवल स्वास्थ्य ट्राइएज मार्गदर्शन प्रदान करता है। यह चिकित्सा स्थितियों का निदान नहीं करता है या उपचार नहीं देता है। हमेशा एक योग्य चिकित्सा पेशेवर से परामर्श करें।",
        "clear_chat": "🗑️ चैट साफ़ करें",
        "voice_input": "### 🎤 वॉयस इनपुट",
        "text_placeholder": "उदाहरण: मुझे 3 दिनों से बुखार और खांसी है। आज मुझे सांस लेने में तकलीफ होने लगी।",
        "send_button": "🚀 ट्राइएज मूल्यांकन के लिए भेजें",
        "tabs": ["💬 टेक्स्ट इनपुट", "📎 फ़ाइल अपलोड"],
        "describe_symptoms": "अपने लक्षणों का वर्णन करें:",
        "transcribe_button": "📝 वॉयस ट्रांसक्राइब और ट्राइएज",
        "recording_text": "लक्षण रिकॉर्ड करने के लिए क्लिक करें",
        "analyze_file": "📊 फ़ाइल विश्लेषण करें",
        "retry_api": "API कनेक्शन पुनः प्रयास करें",
        "api_connected": "API जुड़ा है",
        "api_not_connected": "API नहीं जुड़ा है",
        "processing_voice": "वॉयस इनपुट प्रोसेस हो रहा है...",
        "transcribing": "ऑडियो ट्रांसक्राइब हो रहा है...",
        "processing_triage": "ट्राइएज मूल्यांकन हो रहा है...",
        "triage_complete": "ट्राइएज पूरा!",
        "thinking": "सहायक सोच रहा है... (इसमें कुछ सेकंड लग सकते हैं)",
        "analyzing": "लक्षणों का विश्लेषण और चिकित्सा साक्ष्य प्राप्त हो रहा है...",
        "request_in_flight": "अनुरोध प्रगति पर है — कृपया वर्तमान मूल्यांकन के पूरा होने का इंतज़ार करें।",
        "emergency_flags_label": "आपातकालीन चेतावनी:",
        "duration_label": "अवधि:",
        "response_source_label": "प्रतिक्रिया स्रोत:",
        "evidence_summary_label": "**साक्ष्य सारांश:**",
        "evidence_sources_title": "📚 परामर्शित साक्ष्य स्रोत",
        "upload_file_placeholder": "क्लिनिकल रिपोर्ट, लैब परिणाम, या छवि अपलोड करें",
        "select_language_label": "🌐 भाषा चुनें",
        "select_language_help": "अपने इनपुट और प्रतिक्रिया के लिए भाषा चुनें। यह भाषा वॉयस ट्रांसक्रिप्शन और AI प्रतिक्रिया दोनों में उपयोग की जाएगी।",
        "voice_warning": "वॉयस इनपुट कंपोनेंट इंस्टॉल नहीं है। सक्षम करने के लिए `pip install audio-recorder-streamlit` चलाएं।",
        "select_audio_model": "वॉयस ट्रांसक्रिप्शन मॉडल चुनें",
    },
    "te": {
        "title": "🏥 సంజీవని",
        "subtitle": "బహుభాషా ఆరోగ్య ట్రయేజ్ సహాయకుడు",
        "how_it_works": "💡 **ఎలా పని చేస్తుంది:** మీ స్థానిక భాషలో లక్షణాలను వివరించండి లేదా నివేదికను అప్‌లోడ్ చేయండి. మా AI తీవ్రతను విశ్లేషించి సాక్ష్య-ఆధారిత మార్గదర్శకత్వం అందిస్తుంది.",
        "evidence_caption": "సాక్ష్య-ఆధారిత ఆరోగ్య ట్రయేజ్ | వ్యాధి నిర్ధారణ చేయదు | వైద్య నిర్ణయాల కోసం వైద్యులను సంప్రదించండి",
        "input_settings": "### ఇన్పుట్ సెట్టింగులు",
        "age_label": "రోగి వయస్సు (ఐచ్ఛికం)",
        "gender_label": "లింగం (ఐచ్ఛికం)",
        "attach_file": "### ఫైల్‌ను జత చేయండి",
        "system_status": "### సిస్టమ్ స్థితి",
        "disclaimer": "### ⚠️ నిరాకరణ",
        "disclaimer_text": "ఈ సాధనం కేవలం ఆరోగ్య ట్రయేజ్ మార్గదర్శకత్వం అందిస్తుంది. ఇది వైద్య పరిస్థితులను నిర్ధారించదు లేదా చికిత్సను నియమించదు.",
        "clear_chat": "🗑️ చాట్‌ను క్లియర్ చేయండి",
        "voice_input": "### 🎤 వాయిస్ ఇన్పుట్",
        "text_placeholder": "ఉదాహరణ: నాకు 3 రోజులుగా జ్వరం మరియు దగ్గు ఉంది. ఈ రోజు నాకు శ్వాస తీసుకోవడంలో ఇబ్బంది మొదలైంది.",
        "send_button": "🚀 ట్రయేజ్ అసెస్‌మెంట్ కోసం పంపండి",
        "tabs": ["💬 టెక్స్ట్ ఇన్పుట్", "📎 ఫైల్ అప్‌లోడ్"],
        "describe_symptoms": "మీ లక్షణాలను వివరించండి:",
        "transcribe_button": "📝 వాయిస్ ట్రాన్స్‌క్రైబ్ & ట్రయేజ్",
        "recording_text": "లక్షణాలను రికార్డ్ చేయడానికి క్లిక్ చేయండి",
        "analyze_file": "📊 ఫైల్ విశ్లేషించు",
        "retry_api": "API కనెక్షన్ పునఃప్రయత్నం",
        "api_connected": "API కనెక్ట్ అయింది",
        "api_not_connected": "API కనెక్ట్ కాలేదు",
        "processing_voice": "వాయిస్ ఇన్పుట్ ప్రాసెస్ అవుతోంది...",
        "transcribing": "ఆడియో ట్రాన్స్‌క్రైబింగ్...",
        "processing_triage": "ట్రయేజ్ అసెస్‌మెంట్ జరుగుతోంది...",
        "triage_complete": "ట్రయేజ్ పూర్తైంది!",
        "thinking": "సహాయకుడు ఆలోచిస్తున్నారు...",
        "analyzing": "లక్షణాలు విశ్లేషిస్తున్నారు మరియు సాక్ష్యాలను పొందుతున్నారు...",
        "request_in_flight": "అభ్యర్థన ప్రగతిలో ఉంది — దయచేసి ప్రస్తుత అసెస్‌మెంట్ పూర్తయ్యే వరకు వేచి ఉండండి.",
        "emergency_flags_label": "అత్యవసర హెచ్చరికలు:",
        "duration_label": "వ్యవధి:",
        "response_source_label": "స్పందన మూలం:",
        "evidence_summary_label": "**సాక్ష్య సారాంశం:**",
        "evidence_sources_title": "📚 సలహా ఇచ్చిన సాక్ష్య మూలాలు",
        "upload_file_placeholder": "క్లినికల్ నివేదిక, ల్యాబ్ ఫలితం, లేదా చిత్రాన్ని అప్‌లోడ్ చేయండి",
        "select_language_label": "🌐 భాష ఎంచుకోండి",
        "select_language_help": "మీ ఇన్పుట్ మరియు స్పందన కోసం భాష ఎంచుకోండి. ఈ భాష వాయిస్ ట్రాన్స్‌క్రిప్షన్ మరియు AI స్పందన రెండింటిలో ఉపయోగించబడుతుంది.",
        "voice_warning": "వాయిస్ ఇన్పుట్ కంపోనెంట్ ఇన్‌స్టాల్ కాలేదు.",
    },
    "ta": {
        "title": "🏥 சஞ்சீவனி",
        "subtitle": "பன்மொழி சுகாதார ட்ரையேஜ் உதவியாளர்",
        "how_it_works": "💡 **எப்படி வேலை செய்கிறது:** உங்கள் உள்ளூர் மொழியில் அறிகுறிகளை விவரிக்கவும் அல்லது அறிக்கையை பதிவேற்றவும்.",
        "evidence_caption": "சான்று-அடிப்படையிலான சுகாதார ட்ரையேஜ் | நோய் கண்டறியாது | மருத்துவ முடிவுகளுக்கு மருத்துவரை அணுகவும்",
        "input_settings": "### உள்ளீடு அமைப்புகள்",
        "age_label": "நோயாளி வயது (விருப்பத்தின் பேரில்)",
        "gender_label": "பாலினம் (விருப்பத்தின் பேரில்)",
        "attach_file": "### கோப்பை இணைக்கவும்",
        "system_status": "### கணினி நிலை",
        "disclaimer": "### ⚠️ நிபந்தனை",
        "disclaimer_text": "இந்த கருவி சுகாதார ட்ரையேஜ் வழிகாட்டுதல் மட்டுமே வழங்குகிறது. இது மருத்துவ நிலைமைகளை கண்டறியாது.",
        "clear_chat": "🗑️ அரட்டையை அழிக்கவும்",
        "voice_input": "### 🎤 குரல் உள்ளீடு",
        "text_placeholder": "உதாரணம்: எனக்கு 3 நாட்களாக காய்ச்சல் மற்றும் இருமல் உள்ளது. இன்று எனக்கு சுவாசிப்பதில் சிரமம் ஏற்பட்டது.",
        "send_button": "🚀 ட்ரையேஜ் மதிப்பீட்டிற்கு அனுப்பவும்",
        "tabs": ["💬 உரை உள்ளீடு", "📎 கோப்பு பதிவேற்றம்"],
        "describe_symptoms": "உங்கள் அறிகுறிகளை விவரிக்கவும்:",
        "transcribe_button": "📝 குரல் ட்ரான்ஸ்கிரைப் & ட்ரையேஜ்",
        "recording_text": "அறிகுறிகளை பதிவு செய்ய கிளிக் செய்யவும்",
        "analyze_file": "📊 கோப்பை பகுப்பாய்வு செய்யவும்",
        "retry_api": "API இணைப்பை மீண்டும் முயற்சிக்கவும்",
        "api_connected": "API இணைக்கப்பட்டுள்ளது",
        "api_not_connected": "API இணைக்கப்படவில்லை",
        "processing_voice": "குரல் உள்ளீடு செயலாக்கப்படுகிறது...",
        "transcribing": "ஆடியோ ட்ரான்ஸ்கிரைபிங்...",
        "processing_triage": "ட்ரையேஜ் மதிப்பீடு செயலாக்கப்படுகிறது...",
        "triage_complete": "ட்ரையேஜ் முடிந்தது!",
        "thinking": "உதவியாளர் யோசிக்கிறார்...",
        "analyzing": "அறிகுறிகளை பகுப்பாய்வு செய்து மருத்துவ சான்றுகளை பெறுகிறோம்...",
        "request_in_flight": "கோரிக்கை நடந்து கொண்டிருக்கிறது — தயவுசெய்து காத்திருக்கவும்.",
        "emergency_flags_label": "அவசர எச்சரிக்கைகள்:",
        "duration_label": "கால அளவு:",
        "response_source_label": "பதில் மூலம்:",
        "evidence_summary_label": "**சான்று சுருக்கம்:**",
        "evidence_sources_title": "📚 ஆலோசிக்கப்பட்ட சான்று மூலங்கள்",
        "upload_file_placeholder": "மருத்துவ அறிக்கை, ஆய்வக முடிவு, அல்லது படத்தை பதிவேற்றவும்",
        "select_language_label": "🌐 மொழியைத் தேர்ந்தெடுக்கவும்",
        "select_language_help": "உங்கள் உள்ளீடு மற்றும் பதிலுக்கான மொழியைத் தேர்ந்தெடுக்கவும். இந்த மொழி குரல் ட்ரான்ஸ்கிரிப்ஷன் மற்றும் AI பதில் இரண்டிலும் பயன்படுத்தப்படும்.",
        "voice_warning": "குரல் உள்ளீடு கூறு நிறுவப்படவில்லை.",
    },
    "bn": {
        "title": "🏥 সঞ্জীবনী",
        "subtitle": "বহুভাষী স্বাস্থ্য ট্রাইয়াজ সহায়ক",
        "how_it_works": "💡 **কিভাবে কাজ করে:** আপনার স্থানীয় ভাষায় লক্ষণ বর্ণনা করুন। আমাদের AI জরুরি অবস্থা বিশ্লেষণ করবে।",
        "evidence_caption": "প্রমাণ-ভিত্তিক স্বাস্থ্য ট্রাইয়াজ | রোগ নির্ণয় করে না | চিকিৎসা পেশাদারদের পরামর্শ নিন",
        "input_settings": "### ইনপুট সেটিংস",
        "age_label": "রোগীর বয়স (ঐচ্ছিক)",
        "gender_label": "লিঙ্গ (ঐচ্ছিক)",
        "attach_file": "### ফাইল সংযুক্ত করুন",
        "system_status": "### সিস্টেম স্থিতি",
        "disclaimer": "### ⚠️ সতর্কতা",
        "disclaimer_text": "এই সরঞ্জাম শুধুমাত্র স্বাস্থ্য ট্রাইয়াজ নির্দেশিকা প্রদান করে।",
        "clear_chat": "🗑️ চ্যাট মুছুন",
        "voice_input": "### 🎤 ভয়েস ইনপুট",
        "text_placeholder": "উদাহরণ: আমার ৩ দিন ধরে জ্বর এবং কাশি আছে। আজ থেকে আমার শ্বাস নিতে কষ্ট হচ্ছে।",
        "send_button": "🚀 ট্রাইয়াজ মূল্যায়নের জন্য পাঠান",
        "tabs": ["💬 টেক্সট ইনপুট", "📎 ফাইল আপলোড"],
        "describe_symptoms": "আপনার লক্ষণ বর্ণনা করুন:",
        "transcribe_button": "📝 ভয়েস ট্রান্সক্রাইব & ট্রাইয়াজ",
        "recording_text": "লক্ষণ রেকর্ড করতে ক্লিক করুন",
        "analyze_file": "📊 ফাইল বিশ্লেষণ করুন",
        "retry_api": "API সংযোগ পুনরায় চেষ্টা করুন",
        "api_connected": "API সংযুক্ত",
        "api_not_connected": "API সংযুক্ত নয়",
        "processing_voice": "ভয়েস ইনপুট প্রক্রিয়াকরণ...",
        "transcribing": "অডিও ট্রান্সক্রাইবিং...",
        "processing_triage": "ট্রাইয়াজ মূল্যায়ন চলছে...",
        "triage_complete": "ট্রাইয়াজ সম্পূর্ণ!",
        "thinking": "সহায়ক চিন্তা করছেন...",
        "analyzing": "লক্ষণ বিশ্লেষণ এবং চিকিৎসা প্রমাণ সংগ্রহ...",
        "request_in_flight": "অনুরোধ চলছে — দয়া করে অপেক্ষা করুন।",
        "emergency_flags_label": "জরুরি সতর্কতা:",
        "duration_label": "সময়কাল:",
        "response_source_label": "প্রতিক্রিয়া উৎস:",
        "evidence_summary_label": "**প্রমাণ সারাংশ:**",
        "evidence_sources_title": "📚 পরামর্শিত প্রমাণ উৎস",
        "upload_file_placeholder": "ক্লিনিকাল রিপোর্ট, ল্যাব ফলাফল, বা ছবি আপলোড করুন",
        "select_language_label": "🌐 ভাষা নির্বাচন করুন",
        "select_language_help": "আপনার ইনপুট এবং প্রতিক্রিয়ার জন্য ভাষা নির্বাচন করুন।",
        "voice_warning": "ভয়েস ইনপুট উপাদান ইনস্টল করা হয়নি।",
    },
}

# Default to English for any language not fully translated
for lang_key in ["gu", "mr", "kn", "ml"]:
    UI_TRANSLATIONS[lang_key] = UI_TRANSLATIONS["en"]


# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sanjeevani - Medical Triage Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── Theme Settings ─────────────────────────────────────────────────────────
def set_theme():
    """Apply professional light mode CSS."""
    css = """
    <style>
    .stApp { background-color: #f8f9fa; }
    .stTextInput > div > div > input, .stTextArea > div > div > textarea {
        background-color: #ffffff; color: #212529; border: 1px solid #dee2e6;
    }
    .stButton > button {
        background-color: #2563eb; color: white; border: none; border-radius: 8px;
    }
    .stSelectbox > div > div > select {
        background-color: #ffffff; color: #212529; border: 1px solid #dee2e6;
    }
    .chat-message {
        padding: 1.2rem; border-radius: 12px; margin-bottom: 1rem;
        background-color: #ffffff; border: 1px solid #e9ecef;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .user-message {
        background-color: #e8f4fd; border-color: #90cdf4;
    }
    .assistant-message {
        background-color: #f0fff4; border-color: #68d391;
    }
    .triage-emergency { border-left: 5px solid #F44336; }
    .triage-urgent { border-left: 5px solid #FFC107; }
    .triage-routine { border-left: 5px solid #4CAF50; }
    .evidence-box {
        background-color: #f8f9fa; padding: 1rem; border-radius: 8px;
        border: 1px solid #dee2e6; margin-top: 0.5rem;
    }
    .disclaimer-box {
        background-color: #fff5f5; border: 1px solid #F44336;
        padding: 0.8rem; border-radius: 8px; margin-top: 1rem;
        font-size: 0.85rem; color: #c53030;
    }
    .stSidebar { background-color: #f0f2f5; }
    h1, h2, h3 { color: #111827 !important; }
    .edgeproc-header {
        position: fixed; top: 20px; right: 20px; font-size: 0.9rem;
        font-weight: 600; color: #2563eb; z-index: 999;
        background-color: rgba(255, 255, 255, 0.95); padding: 8px 12px;
        border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# ─── Session State Init ─────────────────────────────────────────────────────
if "theme" not in st.session_state:
    st.session_state.theme = "light"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "is_request_in_flight" not in st.session_state:
    st.session_state.is_request_in_flight = False
if "selected_language" not in st.session_state:
    st.session_state.selected_language = "en"  # Default to English
if "voice_audio_bytes" not in st.session_state:
    st.session_state.voice_audio_bytes = None


# ─── Header with EdgeProc Branding ─────────────────────────────────────
st.markdown(
    '<div class="edgeproc-header">🚀 Powered by <a href="https://edgeproc.ai/" target="_blank" style="color: #2563eb; text-decoration: none;">EdgeProc</a></div>',
    unsafe_allow_html=True,
)

# ─── Sidebar ────────────────────────────────────────────────────────────
with st.sidebar:
    set_theme()

    # ─ EdgeProc Team Badge ─
    st.markdown('<div style="text-align: center; padding: 0.8rem; background-color: #eff6ff; border-radius: 8px; border: 1px solid #bfdbfe; margin-bottom: 1rem;"><strong style="color: #2563eb;">🏢 EdgeProc Team</strong></div>', unsafe_allow_html=True)

    # ── Language Selector ──
    st.markdown(f"### {UI_TRANSLATIONS['en']['select_language_label']}")
    language = st.selectbox(
        UI_TRANSLATIONS["en"]["select_language_label"],
        list(LANGUAGE_CODE_MAP.keys()),
        help=UI_TRANSLATIONS["en"]["select_language_help"],
        key="ui_language_select"
    )

    selected_lang = LANGUAGE_CODE_MAP.get(language)
    current_ui_lang = selected_lang or "en"

    # Persist selected language in session state
    st.session_state.selected_language = current_ui_lang

    ui = UI_TRANSLATIONS.get(current_ui_lang, UI_TRANSLATIONS["en"])

    st.markdown(f"# {ui['title']}")
    st.markdown("---")

    # Input Settings
    st.markdown(ui["input_settings"])

    age = st.text_input(ui["age_label"], placeholder="e.g., 35")
    gender = st.selectbox(ui["gender_label"], ["Prefer not to say", "Male", "Female", "Other"])

    st.markdown("---")

    # File Upload
    st.markdown(ui["attach_file"])
    uploaded_file = st.file_uploader(
        ui["upload_file_placeholder"],
        type=["pdf", "png", "jpg", "jpeg", "wav", "mp3", "json", "txt"],
        help=ui["upload_file_placeholder"]
    )

    st.markdown("---")

    # System Info
    st.markdown(ui["system_status"])
    health = None
    try:
        resp = httpx.get(f"{API_BASE}/api/health", timeout=5)
        if resp.status_code == 200:
            health = resp.json()
    except Exception:
        health = None

    if health:
        st.success(ui["api_connected"])
        st.caption(f"Model: {health.get('model', 'N/A')}")
        if health.get('model_available') is not None:
            if health.get('model_available'):
                st.info("LLM Model: Available")
            else:
                st.warning("LLM Model: Not Available (Using fallback)")
    else:
        st.warning(ui["api_not_connected"])
        if st.button(ui["retry_api"], use_container_width=True):
            st.rerun()

    st.markdown("---")
    st.markdown(ui["disclaimer"])
    st.caption(ui["disclaimer_text"])

    # Clear Chat
    if st.button(ui["clear_chat"], use_container_width=True):
        st.session_state.messages = []
        st.session_state["text_input"] = "" 
        st.rerun()

    st.markdown("---")
    st.markdown(ui["voice_input"])

    # Audio Model Selection
    audio_model_choice = st.radio(
        ui.get("select_audio_model", "Select Transcription Model"),
        options=["Whisper (Fast, Multilingual)", "Gemma 4 (Context-Aware, High Quality)"],
        index=0,
        horizontal=True,
        key="audio_model_selection"
    )
    audio_model = "whisper" if "Whisper" in audio_model_choice else "gemma4"

    st.caption("Click the mic button to start recording. Click the mic again to stop and then transcribe.")

    # Show whether recorder component is available
    if audio_recorder:
        st.info("Microphone component available. Click the mic to start/stop recording.")
    else:
        st.warning(ui["voice_warning"])

    # Call the recorder component (it returns audio bytes when recording is stopped)
    if audio_recorder:
        try:
            recorded = audio_recorder(
                text=ui["recording_text"],
                recording_color="#e74c3c",
                neutral_color="#95a5a6",
                icon_name="microphone",
                icon_size="2x",
                key="voice_recorder"
            )
        except TypeError:
            # Some versions of the component may not accept a key or different args
            recorded = audio_recorder(
                ui["recording_text"],
                recording_color="#e74c3c",
                neutral_color="#95a5a6",
                icon_name="microphone",
                icon_size="2x",
            )

        # The component returns bytes only after user stops recording
        if recorded is not None:
            st.session_state.voice_audio_bytes = recorded

        audio_bytes = st.session_state.voice_audio_bytes
    else:
        audio_bytes = None

    # Small status indicator and debug info (length of captured bytes)
    if audio_bytes:
        st.success("Recording captured — ready to transcribe.")
        try:
            st.caption(f"Captured audio size: {len(audio_bytes)} bytes")
        except Exception:
            pass
        if st.button("Reset Recording", use_container_width=True):
            st.session_state.voice_audio_bytes = None
            st.rerun()
    else:
        st.caption("No recording captured yet. Click the mic to start.")

    if audio_bytes:
        st.audio(audio_bytes, format="audio/wav")
        if st.button(ui["transcribe_button"], use_container_width=True):
            with st.status(ui["processing_voice"], expanded=True) as status:
                try:
                    status.write(ui["transcribing"])
                    files = {"file": ("voice_input.wav", audio_bytes, "audio/wav")}
                    data_payload = {
                        "audio_model": audio_model,
                        "language": st.session_state.selected_language,
                    }
                    resp = httpx.post(f"{API_BASE}/api/upload", files=files, data=data_payload, timeout=300)
                    if resp.status_code == 200:
                        data = resp.json()
                        text = data.get("extracted_text_preview", "")
                        if text:
                            status.write(f"Transcribed: *{text}*")
                            status.write(ui["processing_triage"])

                            # Add user message
                            st.session_state.messages.append({
                                "role": "user",
                                "content": f"🎤 {ui['voice_input']}: {text}",
                            })

                            # CRITICAL: Pass user-selected language to the triage API
                            payload = {
                                "text": text,
                                "language": st.session_state.selected_language,
                                "age": age if age and age != "Prefer not to say" else None,
                                "gender": gender if gender != "Prefer not to say" else None,
                                "session_id": st.session_state.session_id,
                            }
                            triage_resp = httpx.post(f"{API_BASE}/api/triage", json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
                            if triage_resp.status_code == 200:
                                t_data = triage_resp.json()
                                st.session_state.messages.append({
                                    "role": "assistant",
                                    "content": t_data.get("recommendation", ""),
                                    "triage_level": t_data.get("triage_result", {}).get("level", "routine"),
                                    "level_display": t_data.get("triage_result", {}).get("display", ""),
                                    "icon": t_data.get("triage_result", {}).get("icon", ""),
                                    "flags": ", ".join(f.get("flag", "") for f in t_data.get("emergency_flags", [])) or "None identified",
                                    "duration": t_data.get("patient_info", {}).get("duration") or "Not specified",
                                    "response_source": t_data.get("response_source", "fallback"),
                                    "evidence_summary": t_data.get("evidence_summary", ""),
                                    "evidence": t_data.get("evidence", []),
                                    "rationale": t_data.get("rationale", ""),
                                    "disclaimer": t_data.get("disclaimer", ""),
                                    "output_language": t_data.get("output_language", st.session_state.selected_language),
                                    "nearby_facilities": t_data.get("nearby_facilities", []),
                                    "referral": t_data.get("referral"),
                                    "patient_age": age if age and age != "Prefer not to say" else "Not specified",
                                    "patient_gender": gender if gender != "Prefer not to say" else "Not specified",
                                })
                                status.update(label=ui["triage_complete"], state="complete", expanded=False)
                                st.rerun()
                            else:
                                status.update(label="Triage Failed", state="error")
                                st.error(f"Triage API Error: {triage_resp.status_code}")
                        else:
                            status.update(label="Transcription Empty", state="error")
                            st.error("Could not extract text from audio.")
                    else:
                        status.update(label="Upload Failed", state="error")
                        st.error(f"Upload API Error: {resp.status_code}")
                except Exception as e:
                    status.update(label="Processing Error", state="error")
                    if "RerunData" not in str(e):
                        st.error(f"Error: {str(e)}")
                    else:
                        st.stop()


# ─── Main Chat Area ─────────────────────────────────────────────────────────
st.markdown(f"## {ui['title']} - {ui['subtitle']}")
st.info(ui["how_it_works"])
st.caption(ui["evidence_caption"])

# Display chat history
for msg in st.session_state.messages:
    role = msg.get("role", "assistant")
    content = msg.get("content", "")
    msg_class = "user-message" if role == "user" else "assistant-message"

    if "triage_level" in msg:
        level = msg["triage_level"]
        triage_class = {
            "emergency": "triage-emergency",
            "urgent": "triage-urgent",
            "routine": "triage-routine",
        }.get(level, "")
        
        # Get language name from code
        lang_name = "English"
        output_lang = msg.get("output_language", st.session_state.selected_language)
        lang_map_reverse = {v: k for k, v in LANGUAGE_CODE_MAP.items()}
        if output_lang in lang_map_reverse:
            lang_name = lang_map_reverse[output_lang].split("(")[0].strip()

        st.markdown(f"""
        <div class="chat-message {msg_class} {triage_class}">
            <strong>{msg.get("icon", "")} {msg.get("level_display", "")}</strong><br><br>
            {content}
            <br><br>
            <strong>{ui.get('emergency_flags_label', 'Emergency Flags:')}</strong> {msg.get("flags", "None identified")}<br>
            <strong>{ui.get('duration_label', 'Duration:')}</strong> {msg.get("duration", "Not specified")}<br>
            <strong>{ui.get('response_source_label', 'Response Origin:')}</strong> {msg.get("response_source", "fallback").capitalize()}<br>
        </div>
        """
        , unsafe_allow_html=True)
        
        # Display Assessment Metadata
        st.markdown("### 📋 Assessment Details")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**🌐 Language/Dialect:** {lang_name}")
            st.write(f"**👤 Population:** Age {msg.get('patient_age', 'Not specified')} | Gender: {msg.get('patient_gender', 'Not specified')}")
        
        with col2:
            st.write(f"**📊 Triage Category:** {msg.get('level_display', 'Routine')}")
            st.write(f"**🔍 Symptom Duration:** {msg.get('duration', 'Not specified')}")
        
        # Evidence-Based Methodology Explanation
        st.markdown("### 📚 What _Evidence-Based_ Means Here")
        st.markdown(f"""
**🔬 Evidence Sources:**
- **Clinical Guidelines:** AIIMS NITI Emergency Care Study protocols
- **Knowledge Base:** 15,000+ Indian healthcare literature snippets
- **Language Context:** Analysis performed in **{lang_name}**
- **Population Context:** Patient demographics considered (Age: {msg.get('patient_age', 'unspecified')}, Gender: {msg.get('patient_gender', 'unspecified')})

**📋 Triage vs Diagnosis:**
- ✅ **This tool IS:** A symptom severity classifier using evidence-based protocols
- ❌ **This tool is NOT:** A diagnostic tool — does not diagnose medical conditions

**References:**
- WHO Emergency Triage Assessment and Treatment (ETAT)
- India's AIIMS Emergency Care Study (NITI Aayog)
- Ministry of Health & Family Welfare guidelines
""")

        # Disclaimer in user's language
        if msg.get("disclaimer"):
            st.markdown(f"""
            <div class="disclaimer-box">
                {msg["disclaimer"]}
            </div>
            """, unsafe_allow_html=True)

        if msg.get("evidence_summary"):
            st.markdown(ui.get("evidence_summary_label", "**Evidence Summary:**"))
            for line in str(msg.get("evidence_summary", "")).splitlines():
                if line.strip():
                    st.markdown(f"> {line.strip()}")

        # Evidence sources
        if msg.get("evidence"):
            with st.expander(ui.get("evidence_sources_title", "📚 Evidence Sources Consulted"), expanded=False):
                for ev in msg["evidence"]:
                    st.markdown(f"**{ev.get('source', 'Unknown')}** (Relevance: {ev.get('relevance', 0):.2%})")
                    st.markdown(f"> {ev.get('snippet', '')}")

        # Nearby Facilities & Referral
        if msg.get("nearby_facilities"):
            st.markdown("### 🏥 Nearby Healthcare Facilities")
            for h in msg["nearby_facilities"]:
                with st.expander(f"🏢 {h['name']} ({h['type']})"):
                    st.write(f"**Address:** {h['address']}, {h['city']}")
                    st.write(f"**Phone:** {h['phone']}")
                    st.write(f"**Specialties:** {', '.join(h['specialties'])}")
                    if h.get('emergency_services'):
                        st.error("🚨 24/7 Emergency Services Available")
            
        if msg.get("referral"):
            st.success("📝 **AI-Generated Referral Note Available**")
            with st.expander("View Referral Note"):
                st.code(msg["referral"]["referral_note"], language="text")
                st.download_button(
                    label="Download Referral (TXT)",
                    data=msg["referral"]["referral_note"],
                    file_name=f"referral_{msg['referral']['referral_id']}.txt",
                    mime="text/plain",
                    key=f"dl_{msg['referral']['referral_id']}"
                )

    else:
        st.markdown(f"""
        <div class="chat-message {msg_class}">
            {content}
        </div>
        """, unsafe_allow_html=True)


# ─── Input Area ─────────────────────────────────────────────────────────────
st.markdown("---")

# Input method tabs
input_tabs = st.tabs(ui["tabs"])

with input_tabs[0]:
    user_input = st.text_area(
        ui["describe_symptoms"],
        placeholder=ui["text_placeholder"],
        height=120,
        key="text_input",
    )

    send_button = st.button(ui["send_button"], use_container_width=True)

    if st.session_state.is_request_in_flight:
        st.info(ui["request_in_flight"])

    if send_button and user_input.strip() and not st.session_state.is_request_in_flight:
        #st.session_state["text_input"] = ""
        st.session_state.is_request_in_flight = True
        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
        })
        st.session_state.messages.append({
            "role": "assistant",
            "content": ui["thinking"],
            "placeholder": True,
            "triage_level": "routine",
        })

        with st.spinner(ui["analyzing"]):
            try:
                payload = {
                    "text": user_input,
                    "language": st.session_state.selected_language,  # ALWAYS pass user's selected language
                    "age": age if age and age != "Prefer not to say" else None,
                    "gender": gender if gender != "Prefer not to say" else None,
                    "session_id": st.session_state.session_id,
                }

                resp = httpx.post(f"{API_BASE}/api/triage", json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
                if resp.status_code == 200:
                    data = resp.json()
                    replaced = False
                    for i in range(len(st.session_state.messages)-1, -1, -1):
                        if st.session_state.messages[i].get("placeholder"):
                            st.session_state.messages[i] = {
                                "role": "assistant",
                                "content": data.get("recommendation", ""),
                                "triage_level": data.get("triage_result", {}).get("level", "routine"),
                                "level_display": data.get("triage_result", {}).get("display", ""),
                                "icon": data.get("triage_result", {}).get("icon", ""),
                                "flags": ", ".join(f.get("flag", "") for f in data.get("emergency_flags", [])) or "None identified",
                                "duration": data.get("patient_info", {}).get("duration") or "Not specified",
                                "response_source": data.get("response_source", "fallback"),
                                "evidence_summary": data.get("evidence_summary", ""),
                                "evidence": data.get("evidence", []),
                                "rationale": data.get("rationale", ""),
                                "disclaimer": data.get("disclaimer", ""),
                                "output_language": data.get("output_language", st.session_state.selected_language),
                                "nearby_facilities": data.get("nearby_facilities", []),
                                "referral": data.get("referral"),
                                "patient_age": age if age and age != "Prefer not to say" else "Not specified",
                                "patient_gender": gender if gender != "Prefer not to say" else "Not specified",
                            }
                            replaced = True
                            break
                    if not replaced:
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": data.get("recommendation", ""),
                            "triage_level": data.get("triage_result", {}).get("level", "routine"),
                            "level_display": data.get("triage_result", {}).get("display", ""),
                            "icon": data.get("triage_result", {}).get("icon", ""),
                            "flags": ", ".join(f.get("flag", "") for f in data.get("emergency_flags", [])) or "None identified",
                            "duration": data.get("patient_info", {}).get("duration") or "Not specified",
                            "response_source": data.get("response_source", "fallback"),
                            "evidence_summary": data.get("evidence_summary", ""),
                            "evidence": data.get("evidence", []),
                            "rationale": data.get("rationale", ""),
                            "disclaimer": data.get("disclaimer", ""),
                            "output_language": data.get("output_language", st.session_state.selected_language),
                            "nearby_facilities": data.get("nearby_facilities", []),
                            "referral": data.get("referral"),
                            "patient_age": age if age and age != "Prefer not to say" else "Not specified",
                            "patient_gender": gender if gender != "Prefer not to say" else "Not specified",
                        })
                    try:
                        st.session_state["text_input"] = ""
                    except Exception:
                        pass
                else:
                    st.error(f"API Error: {resp.status_code} - {resp.text[:200]}")
            except Exception as e:
                st.error(f"Error performing triage request: {str(e)}")
            finally:
                st.session_state.is_request_in_flight = False
                st.rerun()


with input_tabs[1]:
    if uploaded_file is not None:
        st.info(f"File uploaded: **{uploaded_file.name}** ({uploaded_file.size / 1024:.1f} KB)")

        if st.button(ui["analyze_file"], use_container_width=True):
            with st.spinner("Processing and triaging file..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    data_payload = {
                        "language": st.session_state.selected_language,
                        "audio_model": "gemma4" # Use Gemma 4 for high-quality file analysis
                    }
                    resp = httpx.post(f"{API_BASE}/api/upload", files=files, data=data_payload, timeout=300)

                    if resp.status_code == 200:
                        data = resp.json()
                        extracted_text = data.get("extracted_text", data.get("extracted_text_preview", ""))
                        
                        st.session_state.messages.append({
                            "role": "user",
                            "content": f"📎 Uploaded file: {uploaded_file.name}\nType: {data.get('input_type', 'unknown')}",
                        })

                        # Trigger Triage for the extracted text
                        payload = {
                            "text": extracted_text,
                            "language": st.session_state.selected_language,
                            "age": age if age and age != "Prefer not to say" else None,
                            "gender": gender if gender != "Prefer not to say" else None,
                            "session_id": st.session_state.session_id,
                        }
                        triage_resp = httpx.post(f"{API_BASE}/api/triage", json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
                        
                        if triage_resp.status_code == 200:
                            t_data = triage_resp.json()
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": t_data.get("recommendation", ""),
                                "triage_level": t_data.get("triage_result", {}).get("level", "routine"),
                                "level_display": t_data.get("triage_result", {}).get("display", ""),
                                "icon": t_data.get("triage_result", {}).get("icon", ""),
                                "flags": ", ".join(f.get("flag", "") for f in t_data.get("emergency_flags", [])) or "None identified",
                                "duration": t_data.get("patient_info", {}).get("duration") or "Not specified",
                                "response_source": t_data.get("response_source", "model"),
                                "evidence_summary": t_data.get("evidence_summary", ""),
                                "evidence": t_data.get("evidence", []),
                                "rationale": t_data.get("rationale", ""),
                                "disclaimer": t_data.get("disclaimer", ""),
                                "output_language": t_data.get("output_language", st.session_state.selected_language),
                                "nearby_facilities": t_data.get("nearby_facilities", []),
                                "referral": t_data.get("referral"),
                                "patient_age": age if age and age != "Prefer not to say" else "Not specified",
                                "patient_gender": gender if gender != "Prefer not to say" else "Not specified",
                            })
                            st.rerun()
                        else:
                            st.error(f"Triage failed after upload: {triage_resp.status_code}")
                    else:
                        st.error(f"Upload failed: {resp.status_code}")
                except Exception as e:
                    if "RerunData" not in str(e):
                        st.error(f"Error: {str(e)}")


# ─── Footer ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<p style="text-align:center; color:#888; font-size:0.8rem;">'
    'Sanjeevani - Multilingual Health Triage System | This is NOT a diagnostic tool</p>'
    '<p style="text-align:center; color:#2563eb; font-size:0.85rem; font-weight: 600;">'
    '🚀 Powered by <a href="https://edgeproc.ai/" target="_blank" style="color: #2563eb; text-decoration: none;">EdgeProc</a></p>',
    unsafe_allow_html=True,
)
