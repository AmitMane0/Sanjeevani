"""
Sanjeevani Triage System - Multimodal Input Processor
======================================================
Handles all input modalities:
- Plain text (any language)
- Audio files (speech-to-text via Whisper)
- Image files (OCR for clinical reports, ECG images, etc.)
- PDF files (clinical reports, lab results)
- Structured reports (JSON-based lab/ECG data)

Extracts structured symptom information from raw input.
IMPORTANT: User-selected language is ALWAYS respected and propagated
throughout the pipeline. Whisper detected language is used only as a hint
when the user selects "Auto-detect".
"""

import os
import json
import tempfile
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from langdetect import detect as detect_language

import fitz  # PyMuPDF
from PIL import Image

# Lazy imports for heavy deps
def _import_whisper():
    try:
        import whisper
        return whisper
    except ImportError:
        return None

def _import_tesseract():
    try:
        import pytesseract
        return pytesseract
    except ImportError:
        return None


@dataclass
class ExtractedInput:
    """Structured representation of user input after multimodal processing."""
    original_input_type: str  # text, audio, image, pdf, clinical_report, ecg, blood_report
    extracted_text: str
    detected_language: str  # ISO code, e.g., 'en', 'hi', 'te'
    language_name: str      # Human-readable, e.g., 'English', 'Hindi', 'Telugu'
    symptoms: list = field(default_factory=list)
    age: Optional[str] = None
    gender: Optional[str] = None
    symptom_duration: Optional[str] = None
    severity: Optional[str] = None
    has_clinical_data: bool = False
    clinical_data_type: Optional[str] = None
    metadata: dict = field(default_factory=dict)


class MultimodalProcessor:
    """Processes multimodal inputs and extracts structured health information."""

    # Regional dialect to standard language mapping
    DIALECT_MAP = {
        "hi": {
            "pait me marod": "abdominal cramps",
            "saas fulna": "shortness of breath",
            "bhayanak dard": "severe pain",
            "sar fata ja raha": "severe headache",
            "chakkar aa rahe": "dizziness",
        },
        "te": {
            "kadupu noppi": "abdominal pain",
            "moochu thindari": "difficulty breathing",
            "gundello noppi": "chest pain",
        }
    }

    # Known clinical file types
    CLINICAL_FILE_TYPES = {
        "blood": ["blood", "cbc", "cbe", "hemoglobin", "wbc", "rbc", "platelet",
                   "hemogram", "lipid", "glucose", "thyroid", "liver", "kidney"],
        "ecg": ["ecg", "electrocardiogram", "ekg", "heart rate", "cardiac",
                "arrhythmia", "qt interval"],
        "imaging": ["x-ray", "ct scan", "mri", "ultrasound", "radiograph"],
        "lab": ["lab", "test result", "urine", "stool", "culture", "biopsy"],
    }

    def __init__(self, llm_service=None):
        """Initialize with optional LLM service for symptom extraction."""
        self.llm_service = llm_service

    def process(self, input_data: dict) -> ExtractedInput:
        """
        Main processing entry point.

        Args:
            input_data: Dict with keys:
                - type: str (text, audio, image, pdf, file)
                - content: str (text content) or bytes (file content)
                - filename: str (optional)
                - language: str (optional, user-specified language code)
        """
        input_type = input_data.get("type", "text")

        if input_type == "text":
            return self._process_text(input_data)
        elif input_type == "audio":
            return self._process_audio(input_data)
        elif input_type == "image":
            return self._process_image(input_data)
        elif input_type == "pdf":
            return self._process_pdf(input_data)
        elif input_type == "file":
            return self._process_file(input_data)
        else:
            raise ValueError(f"Unsupported input type: {input_type}")

    def _process_text(self, data: dict) -> ExtractedInput:
        """Process plain text input."""
        text = data.get("content", "")
        user_language = data.get("language", None)  # User-selected language

        # Use user-selected language if provided
        if user_language:
            language_code = user_language
        else:
            # Auto-detect language
            language_code = "en"  # default
            if len(text.strip()) > 10:
                try:
                    language_code = detect_language(text)
                except Exception:
                    language_code = "en"

        # Dialect Normalization
        normalized_text = text.lower()
        if language_code in self.DIALECT_MAP:
            for dialect, standard in self.DIALECT_MAP[language_code].items():
                if dialect in normalized_text:
                    normalized_text = normalized_text.replace(dialect, standard)

        result = ExtractedInput(
            original_input_type="text",
            extracted_text=normalized_text,
            detected_language=language_code,
            language_name=self._language_name(language_code),
        )

        # Extract structured info if LLM is available
        if self.llm_service:
            self._extract_structured_info(result)

        return result

    # Class-level cache for Whisper model
    _whisper_model = None

    def _get_whisper_model(self):
        """Lazy load and cache Whisper model."""
        if MultimodalProcessor._whisper_model is None:
            whisper = _import_whisper()
            if whisper:
                MultimodalProcessor._whisper_model = whisper.load_model("tiny")
        return MultimodalProcessor._whisper_model

    def _process_audio(self, data: dict) -> ExtractedInput:
        """
        Process audio input using native multimodal analysis (Gemma 4) or Whisper.
        """
        content = data.get("content", b"")
        user_language = data.get("language", None)
        transcription_model = data.get("audio_model", "whisper")

        # Save to temp file
        suffix = ".wav"
        filename = data.get("filename", "voice_input.wav")
        if filename.endswith(".mp3"): suffix = ".mp3"
        elif filename.endswith(".webm"): suffix = ".webm"
        elif filename.endswith(".m4a"): suffix = ".m4a"

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        text = ""
        detected_lang = user_language or "en"
        model_used = transcription_model

        try:
            if transcription_model == "gemma4" and self.llm_service and self.llm_service.provider == "google":
                # Use Gemma 4 NATIVE MULTIMODAL ANALYSIS
                prompt = f"""Listen to this patient's voice and symptoms. 
                1. Transcribe the symptoms accurately.
                2. Analyze paralinguistic features (tone, breathing, urgency).
                3. Determine the patient's state of mind and distress level.
                Return the transcription and a clinical observation summary."""
                if user_language: prompt += f" The audio is in {user_language}."
                
                text = self.llm_service.analyze_multimodal(prompt, audio_path=tmp_path)
            else:
                # Fallback to Whisper
                model = self._get_whisper_model()
                if model:
                    options = {"fp16": False}
                    if user_language and user_language != "unknown":
                        options["language"] = user_language
                    transcribed = model.transcribe(tmp_path, **options)
                    text = transcribed["text"].strip()
                    whisper_detected_lang = transcribed.get("language", "unknown")
                    detected_lang = user_language if user_language and user_language != "unknown" else (whisper_detected_lang or "en")
                else:
                    text = "[Error] Transcription service unavailable."
        except Exception as e:
            text = f"[Error] Transcription failed: {str(e)}"
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        result = ExtractedInput(
            original_input_type="audio",
            extracted_text=text,
            detected_language=detected_lang,
            language_name=self._language_name(detected_lang),
            metadata={"transcription_model": model_used},
        )

        if self.llm_service:
            self._extract_structured_info(result)

        return result

    def _process_image(self, data: dict) -> ExtractedInput:
        """Process image input using native vision-language analysis (Gemma 4)."""
        content = data.get("content", b"")
        filename = data.get("filename", "image.png")
        clinical_type = self._detect_clinical_type(filename)

        # Save to temp file
        suffix = Path(filename).suffix or ".png"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        text = ""
        try:
            if self.llm_service and self.llm_service.provider == "google":
                # Use Gemma 4 native vision capabilities
                prompt = """Analyze this clinical image (report, lab result, or ECG).
                1. Extract all text accurately.
                2. Identify key clinical findings and abnormalities.
                3. List all symptoms or conditions mentioned.
                Return the extracted text and a summary of findings."""
                
                mime_type = "image/png"
                if suffix.lower() in (".jpg", ".jpeg"): mime_type = "image/jpeg"
                
                text = self.llm_service.analyze_multimodal(prompt, image_path=tmp_path, mime_type=mime_type)
            else:
                # Fallback to Tesseract OCR
                pytesseract = _import_tesseract()
                if pytesseract:
                    text = pytesseract.image_to_string(Image.open(tmp_path))
                else:
                    text = "[Error] No vision service or OCR available."
        finally:
            os.unlink(tmp_path)

        language_code = "en"
        if len(text.strip()) > 10:
            try:
                language_code = detect_language(text)
            except Exception: pass

        result = ExtractedInput(
            original_input_type="image",
            extracted_text=text,
            detected_language=language_code,
            language_name=self._language_name(language_code),
            has_clinical_data=True, # Images are treated as clinical data in this context
            clinical_data_type=clinical_type or "clinical_image",
        )

        if self.llm_service:
            self._extract_structured_info(result)

        return result

    def _process_pdf(self, data: dict) -> ExtractedInput:
        """Process PDF clinical reports."""
        content = data.get("content", b"")
        filename = data.get("filename", "report.pdf")

        clinical_type = self._detect_clinical_type(filename)

        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            doc = fitz.open(tmp_path)
            text_parts = []
            for page in doc:
                text_parts.append(page.get_text())
            text = "\n".join(text_parts)
            doc.close()
        finally:
            os.unlink(tmp_path)

        language_code = "unknown"
        if len(text.strip()) > 10:
            try:
                language_code = detect_language(text)
            except Exception:
                pass

        result = ExtractedInput(
            original_input_type="pdf",
            extracted_text=text,
            detected_language=language_code,
            language_name=self._language_name(language_code),
            has_clinical_data=clinical_type is not None,
            clinical_data_type=clinical_type,
        )

        if self.llm_service:
            self._extract_structured_info(result)

        return result

    def _process_file(self, data: dict) -> ExtractedInput:
        """Auto-detect file type and process accordingly."""
        filename = data.get("filename", "")
        content = data.get("content", b"")

        ext = Path(filename).suffix.lower()

        if ext in (".wav", ".mp3", ".m4a", ".webm", ".ogg", ".flac"):
            return self._process_audio({**data, "type": "audio"})
        elif ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff"):
            return self._process_image({**data, "type": "image"})
        elif ext == ".pdf":
            return self._process_pdf({**data, "type": "pdf"})
        elif ext in (".json",):
            return self._process_json_report(data)
        elif ext in (".txt", ".text"):
            return self._process_text({**data, "type": "text",
                                        "content": content.decode("utf-8", errors="replace")
                                        if isinstance(content, bytes) else content})
        else:
            # Default: treat as text
            if isinstance(content, bytes):
                content = content.decode("utf-8", errors="replace")
            return self._process_text({**data, "type": "text", "content": content})

    def _process_json_report(self, data: dict) -> ExtractedInput:
        """Process structured JSON clinical reports."""
        content = data.get("content", b"")
        if isinstance(content, bytes):
            content = content.decode("utf-8", errors="replace")

        try:
            report_data = json.loads(content)
            text = json.dumps(report_data, indent=2)
            clinical_type = report_data.get("report_type", "unknown")
        except json.JSONDecodeError:
            text = content
            clinical_type = None

        result = ExtractedInput(
            original_input_type="clinical_report",
            extracted_text=text,
            detected_language="en",
            language_name="English",
            has_clinical_data=True,
            clinical_data_type=clinical_type,
            metadata={"report_data": report_data if clinical_type else {}},
        )

        if self.llm_service:
            self._extract_structured_info(result)

        return result

    def _extract_structured_info(self, result: ExtractedInput):
        """Use LLM to extract structured health information from text."""
        if not self.llm_service or not result.extracted_text.strip():
            return

        extraction_prompt = f"""Analyze the following health-related input and extract structured information.
IMPORTANT: This is a TRIAGE system, NOT a diagnostic tool. Do NOT diagnose diseases.

Input text (language: {result.language_name}):
\"\"\"{result.extracted_text[:3000]}\"\"\"

Extract the following in JSON format:
{{
    "symptoms": ["list of symptoms mentioned"],
    "age": "age if mentioned, else null",
    "gender": "gender if mentioned, else null",
    "symptom_duration": "duration of symptoms if mentioned, else null",
    "severity": "severity level based on description: mild/moderate/severe/unknown",
    "emergency_flags": ["any emergency warning signs identified"],
    "patient_is_child": true/false
}}

If the input contains clinical data (lab results, ECG, etc.), also include:
"clinical_findings": ["key findings from the data"]

Return ONLY the JSON object, no other text."""

        try:
            response = self.llm_service.generate(extraction_prompt, temperature=0.2)
            # Parse JSON from response
            json_start = response.find("{")
            json_end = response.rfind("}") + 1
            if json_start >= 0 and json_end > json_start:
                extracted = json.loads(response[json_start:json_end])
                result.symptoms = extracted.get("symptoms", [])
                result.age = extracted.get("age")
                result.gender = extracted.get("gender")
                result.symptom_duration = extracted.get("symptom_duration")
                result.severity = extracted.get("severity", "unknown")
                result.metadata["emergency_flags"] = extracted.get("emergency_flags", [])
                result.metadata["patient_is_child"] = extracted.get("patient_is_child", False)
                if "clinical_findings" in extracted:
                    result.metadata["clinical_findings"] = extracted["clinical_findings"]
        except Exception as e:
            result.metadata["extraction_error"] = str(e)

        if not result.symptom_duration or str(result.symptom_duration).strip().lower() in {"null", "none", ""}:
            inferred_duration = self._infer_symptom_duration(result.extracted_text)
            if inferred_duration:
                result.symptom_duration = inferred_duration

    def _infer_symptom_duration(self, text: str) -> Optional[str]:
        """Infer symptom duration from plain text if the LLM did not extract it."""
        import re

        patterns = [
            r"\b(?:since|for|over)\s+(\d+\s+(?:hours?|days?|weeks?|months?|years?))\b",
            r"\b(\d+\s+(?:hours?|days?|weeks?|months?|years?))\s+ago\b",
            r"\b(?:since|for)\s+(yesterday|today|last night|last week|last month)\b",
            r"\b(\d+)\s+days?\b",
        ]

        lower_text = text.lower()
        for pattern in patterns:
            match = re.search(pattern, lower_text)
            if match:
                return match.group(1)
        return None

    def _detect_clinical_type(self, filename: str) -> Optional[str]:
        """Detect if a file contains clinical data based on filename."""
        fname_lower = filename.lower()
        for ctype, keywords in self.CLINICAL_FILE_TYPES.items():
            for kw in keywords:
                if kw in fname_lower:
                    return ctype
        return None

    @staticmethod
    def _language_name(code: str) -> str:
        """Convert language code to human-readable name."""
        lang_map = {
            "en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil",
            "bn": "Bengali", "gu": "Gujarati", "mr": "Marathi",
            "kn": "Kannada", "ml": "Malayalam", "pa": "Punjabi",
            "ur": "Urdu", "sd": "Sindhi", "as": "Assamese",
            "or": "Odia", "ne": "Nepali", "si": "Sinhala",
            "unknown": "Unknown",
        }
        return lang_map.get(code, code if code else "Unknown")
