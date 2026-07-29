"""
Sanjeevani Triage System - FastAPI Backend
============================================
Provides REST API endpoints for:
- Triage assessment
- Evidence retrieval
- Multimodal input processing
- Dataset management
"""

import logging
import tempfile
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("sanjeevani-api")

from app.settings import Settings
import re
from functools import lru_cache
from app.services.llm_service import LLMService
from app.services.multimodal_processor import MultimodalProcessor, ExtractedInput
from app.services.evidence_retriever import EvidenceRetriever
from app.services.triage_engine import TriageEngine, TriageLevel, TriageResult
from app.services.evidence_retriever import EvidenceChunk
from app.services.referral_service import ReferralService
from app.services.audit_logger import AuditLogger

# ─── Initialize App ─────────────────────────────────────────────────────────
app = FastAPI(
    title="Sanjeevani Medical Triage API",
    description="Evidence-based multilingual health triage system",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Global Services (lazy init) ────────────────────────────────────────────
_settings: Optional[Settings] = None
_llm: Optional[LLMService] = None
_retriever: Optional[EvidenceRetriever] = None
_triage: Optional[TriageEngine] = None
_processor: Optional[MultimodalProcessor] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def get_llm() -> LLMService:
    global _llm
    if _llm is None:
        _llm = LLMService()
    return _llm


def get_retriever() -> EvidenceRetriever:
    global _retriever
    if _retriever is None:
        _retriever = EvidenceRetriever()
        _retriever.build_index()
    return _retriever


def get_triage_engine() -> TriageEngine:
    global _triage
    if _triage is None:
        _triage = TriageEngine(retriever=get_retriever(), llm_service=get_llm())
    return _triage


def get_processor() -> MultimodalProcessor:
    global _processor
    if _processor is None:
        _processor = MultimodalProcessor(llm_service=get_llm())
    return _processor

@lru_cache()
def get_referral_service():
    return ReferralService()

@lru_cache()
def get_audit_logger():
    return AuditLogger()


# ─── Pydantic Models ────────────────────────────────────────────────────────
class TriageRequest(BaseModel):
    text: str
    language: Optional[str] = None  # User-selected language code (e.g., 'hi', 'te')
    age: Optional[str] = None
    gender: Optional[str] = None
    symptom_duration: Optional[str] = None
    session_id: Optional[str] = None


class SearchRequest(BaseModel):
    query: str
    topics: Optional[list[str]] = None
    top_k: Optional[int] = None


class DatasetAddRequest(BaseModel):
    filename: str
    source: str = "User Uploaded"
    title: str = ""
    topics: list[str] = []


# ─── Health Check ───────────────────────────────────────────────────────────
@app.get("/api/health")
async def health_check():
    settings = get_settings()
    llm = get_llm()
    return {
        "status": "healthy",
        "model": settings.get_model_identifier(),
        "model_info": llm.get_model_info(),
        "retriever_indexed": _retriever is not None and _retriever.index_built,
        "model_available": llm.is_model_available(),
    }


# ─── Triage Assessment ──────────────────────────────────────────────────────
@app.post("/api/triage")
async def triage_assessment(request: TriageRequest):
    """
    Perform a triage assessment on user-reported symptoms.

    This is NOT a diagnosis. It determines urgency level and
    provides evidence-based guidance on next steps.

    IMPORTANT: The response will be in the user's selected language.
    If no language is specified, the system auto-detects from the text.
    """
    logger.info(f"Received triage request: session_id={request.session_id} text_len={len(request.text) if request and request.text else 0}")
    try:
        settings = get_settings()
        processor = get_processor()
        retriever = get_retriever()
        engine = get_triage_engine()

        # Step 1: Process input text - pass user language to processor
        input_data = {
            "type": "text",
            "content": request.text,
            "language": request.language,  # User-selected language code
        }
        extracted = processor.process(input_data)

        # Normalize symptoms to plain strings (LLM sometimes returns dicts)
        raw_symptoms = extracted.symptoms if extracted.symptoms else [request.text]
        normalized_symptoms = []
        for s in raw_symptoms:
            if isinstance(s, dict):
                val = s.get('flag', s.get('category', ''))
                if val:
                    normalized_symptoms.append(val)
                else:
                    normalized_symptoms.append(request.text)
            elif isinstance(s, str):
                normalized_symptoms.append(s)
            else:
                normalized_symptoms.append(str(s))
        if not normalized_symptoms:
            normalized_symptoms = [request.text]

        logger.info(f"Normalized symptoms: {normalized_symptoms}")

        # Step 2: Retrieve evidence
        evidence = retriever.get_evidence_for_symptoms(
            symptoms=normalized_symptoms,
            language=extracted.detected_language,
        )

        # Step 3: Perform triage assessment
        # CRITICAL: Use the user-selected language (or detected if auto) for ALL output
        output_language = request.language or extracted.detected_language or "en"

        result = engine.assess(
            symptoms=normalized_symptoms,
            age=request.age or extracted.age,
            gender=request.gender or extracted.gender,
            symptom_duration=request.symptom_duration or extracted.symptom_duration,
            severity=extracted.severity or "unknown",
            extracted_text=request.text,
            evidence=evidence,
            language=output_language,
        )

        # Function Calling & Referral Logic
        # Activate for ALL non-green triage levels (emergency AND urgent)
        referral_service = get_referral_service()
        nearby_hospitals = []
        referral_details = None

        if result.level != TriageLevel.GREEN:
            # Location extraction: support both capitalized and lowercase city names,
            # and handle multi-word patterns like "in Hyderabad" or "at Lucknow"
            # Word boundary (\b) ensures "in" in "pain" doesn't match
            # First try: capitalized location (e.g., 'in Hyderabad', 'near New Delhi')
            location_match = re.search(
                r'\b(?:in|at|near|from|In|At|Near|From)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)',
                request.text
            )
            if not location_match:
                # Second try: lowercase location (e.g., 'in hyderabad')
                location_match = re.search(
                    r'\b(?:in|at|near|from|In|At|Near|From)\s+([a-z]+)\b',
                    request.text
                )
            if location_match:
                location = location_match.group(1).title()
            else:
                # Use the configured default location from settings
                location = settings.DEFAULT_LOCATION.split(',')[0].strip()

            logger.info(f"Location extracted: '{location}' from request text")
            nearby_hospitals = referral_service.find_nearby_care(location)
            logger.info(f"Found {len(nearby_hospitals)} nearby hospitals for location '{location}'")
            if nearby_hospitals:
                referral = referral_service.generate_referral(
                    {"age": request.age or extracted.age, "gender": request.gender or extracted.gender},
                    result.__dict__,
                    nearby_hospitals[0].id,
                    llm_service=get_llm()
                )
                if referral:
                    from dataclasses import asdict
                    referral_details = asdict(referral)
                    logger.info(f"Generated referral {referral.referral_id} for hospital {nearby_hospitals[0].name}")
            else:
                logger.warning(f"No hospitals found for location '{location}'. Consider adding hospitals for this city in ReferralService.")

        # Structured Logging
        audit_logger = get_audit_logger()
        audit_logger.log_triage_event(
            session_id=request.session_id or "default",
            request_data={
                "age": request.age or extracted.age,
                "gender": request.gender or extracted.gender,
                "language": request.language,
                "text": request.text,
                "file_path": None # Handled in upload route if needed
            },
            triage_result=result.__dict__,
            model_info={
                "provider": settings.LLM_PROVIDER,
                "model": settings.LLM_MODEL
            }
        )

        # Format response
        response_data = {
            "session_id": request.session_id or "default",
            "input_language": extracted.language_name,
            "detected_language": extracted.detected_language,
            "output_language": output_language,
            "symptoms_identified": result.symptoms_identified,
            "patient_info": {
                "age": result.patient_age,
                "gender": result.patient_gender,
                "duration": result.symptom_duration or "Not specified",
            },
            "triage_result": {
                "level": result.level.value,
                "display": result.level_display,
                "icon": result.level_icon,
            },
            "emergency_flags": result.emergency_flags,
            "recommendation": result.recommendation,
            "rationale": result.rationale,
            "response_source": result.response_source,
            "evidence_summary": result.evidence_summary,
            "disclaimer": result.disclaimer,
            "evidence": [
                {
                    "source": getattr(ev, 'document_title', '') or (ev.get('document_title', '') if isinstance(ev, dict) else ''),
                    "relevance": getattr(ev, 'similarity_score', 0) or (ev.get('similarity_score', 0) if isinstance(ev, dict) else 0),
                    "snippet": TriageEngine._clean_evidence_snippet(
                        getattr(ev, 'text', '') if isinstance(ev, EvidenceChunk) else (ev.get('text', '') if isinstance(ev, dict) else '')
                    )[:260],
                }
                for ev in result.raw_evidence[:5]
            ],
            "nearby_facilities": [h.__dict__ for h in nearby_hospitals],
            "referral": referral_details,
            "tools_available": engine.get_available_tools()
        }

        logger.info(f"Prepared triage response for session={request.session_id or 'default'} size={len(str(response_data))}")
        return JSONResponse(content=response_data)

    except Exception as e:
        logger.error(f"Triage assessment error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ─── Evidence Search ────────────────────────────────────────────────────────
@app.post("/api/search")
async def search_evidence(request: SearchRequest):
    """Search the evidence database."""
    try:
        retriever = get_retriever()
        results = retriever.retrieve(
            query=request.query,
            topics=request.topics,
            top_k=request.top_k,
        )

        return {
            "query": request.query,
            "num_results": len(results),
            "results": [
                {
                    "chunk_id": r.chunk_id if hasattr(r, 'chunk_id') else r.get('chunk_id', ''),
                    "document_title": r.document_title if hasattr(r, 'document_title') else r.get('document_title', ''),
                    "source": r.document_source if hasattr(r, 'document_source') else r.get('document_source', ''),
                    "topics": r.topics if hasattr(r, 'topics') else r.get('topics', []),
                    "similarity": r.similarity_score if hasattr(r, 'similarity_score') else r.get('similarity_score', 0),
                    "text": r.text[:300] if hasattr(r, 'text') else r.get('text', '')[:300],
                }
                for r in results
            ],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── File Upload (Multimodal) ───────────────────────────────────────────────
@app.post("/api/upload")
async def upload_file(
    file: UploadFile = File(...),
    audio_model: Optional[str] = Form("whisper"),
    language: Optional[str] = Form(None)
):
    """Upload a file for multimodal processing."""
    try:
        logger.info(f"Received file upload: {file.filename} ({file.content_type}), audio_model={audio_model}")
        settings = get_settings()
        content = await file.read()

        if len(content) > settings.MAX_UPLOAD_SIZE:
            logger.warning(f"File too large: {len(content)} bytes")
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Max size: {settings.MAX_UPLOAD_SIZE // 1024 // 1024}MB"
            )

        processor = get_processor()
        input_data = {
            "type": "file",
            "content": content,
            "filename": file.filename,
            "audio_model": audio_model,
            "language": language
        }

        logger.info("Processing multimodal input...")
        extracted = processor.process(input_data)
        logger.info(f"Successfully processed {extracted.original_input_type} input.")

        return {
            "filename": file.filename,
            "input_type": extracted.original_input_type,
            "detected_language": extracted.language_name,
            "extracted_text": extracted.extracted_text, # Return full text for triage
            "extracted_text_preview": extracted.extracted_text[:500],
            "has_clinical_data": extracted.has_clinical_data,
            "clinical_data_type": extracted.clinical_data_type,
            "symptoms_found": extracted.symptoms,
            "patient_info": {
                "age": extracted.age,
                "gender": extracted.gender,
                "duration": extracted.symptom_duration,
            },
        }
    except Exception as e:
        logger.error(f"Error processing upload: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")


# ─── Dataset Management ─────────────────────────────────────────────────────
@app.post("/api/dataset/upload")
async def add_to_dataset(
    file: UploadFile = File(...),
    source: str = Form("User Uploaded"),
    title: str = Form(""),
):
    """Add a new document to the dataset for future retrieval."""
    try:
        settings = get_settings()
        content = await file.read()

        # Save to dataset directory
        pdf_dir = settings.DATASET_DIR / "pdfs"
        txt_dir = settings.DATASET_DIR / "txt"
        pdf_dir.mkdir(parents=True, exist_ok=True)
        txt_dir.mkdir(parents=True, exist_ok=True)

        # Save file
        filepath = pdf_dir / file.filename
        with open(filepath, "wb") as f:
            f.write(content)

        # If it's a PDF, extract text
        if file.filename.lower().endswith(".pdf"):
            import fitz
            doc = fitz.open(str(filepath))
            text = "\n".join(page.get_text() for page in doc)
            doc.close()

            txt_path = txt_dir / f"{Path(file.filename).stem}.txt"
            with open(txt_path, "w") as f:
                f.write(text)

        # Rebuild retriever index
        global _retriever
        _retriever = None  # Force re-init

        return {
            "status": "added",
            "filename": file.filename,
            "source": source,
            "message": "Document added to dataset and index rebuilt",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/dataset/stats")
async def dataset_stats():
    """Get dataset statistics."""
    retriever = get_retriever()
    return retriever.get_stats()


# ─── Model Info ─────────────────────────────────────────────────────────────
@app.get("/api/model")
async def model_info():
    """Get current model configuration."""
    llm = get_llm()
    settings = get_settings()
    return {
        "model": llm.get_model_info(),
        "available": llm.is_model_available(),
        "settings": {
            "retrieval_engine": settings.RETRIEVAL_ENGINE,
            "top_k": settings.TOP_K,
        },
    }


# ─── Startup Event ──────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    print("=" * 60)
    print("  Sanjeevani Medical Triage System - API Starting")
    print("=" * 60)
    print(f"  Model: {get_settings().get_model_identifier()}")
    print(f"  Retrieval: {get_settings().RETRIEVAL_ENGINE}")
    print(f"  Dataset: {get_settings().DATASET_DIR}")
    print("  Pre-loading services and building index...")
    try:
        # Pre-initialize services to avoid first-request delay
        get_retriever()
        llm = get_llm()
        print(f"  LLM Provider: {llm.provider}")
        print(f"  LLM Model: {llm.model}")
        print(f"  LLM Available: {llm.is_model_available()}")
        get_processor()
        print("  Services pre-loaded successfully.")
    except Exception as e:
        print(f"  Warning during pre-load: {str(e)}")
    print("=" * 60)
