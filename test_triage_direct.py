#!/usr/bin/env python3
"""
Direct test of the triage engine to debug LLM response handling.
Bypasses Streamlit and FastAPI to isolate the issue.
"""

import sys
import os
import logging

# Setup logging
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("test-triage")

# Add app to path
sys.path.insert(0, os.path.dirname(__file__))

from app.settings import Settings
from app.services.llm_service import LLMService
from app.services.evidence_retriever import EvidenceRetriever
from app.services.multimodal_processor import MultimodalProcessor
from app.services.triage_engine import TriageEngine

def test_triage():
    logger.info("Initializing services...")
    
    # Initialize services
    settings = Settings()
    logger.info(f"LLM Provider: {settings.LLM_PROVIDER}")
    logger.info(f"LLM Model: {settings.LLM_MODEL}")
    logger.info(f"LLM Timeout: {settings.LLM_REQUEST_TIMEOUT_SECONDS}s")
    
    llm = LLMService()
    logger.info(f"LLM Available: {llm.is_model_available()}")
    
    retriever = EvidenceRetriever()
    logger.info("Building retriever index...")
    retriever.build_index()
    logger.info(f"Index built: {len(retriever.chunks)} chunks")
    
    processor = MultimodalProcessor(llm_service=llm)
    engine = TriageEngine(retriever=retriever, llm_service=llm)
    
    # Test input
    test_text = "I have cold and headache"
    logger.info(f"Test input: '{test_text}'")
    
    # Step 1: Process input
    logger.info("Step 1: Processing input...")
    input_data = {"type": "text", "content": test_text, "language": "en"}
    extracted = processor.process(input_data)
    logger.info(f"Detected language: {extracted.detected_language}")
    logger.info(f"Extracted symptoms: {extracted.symptoms}")
    
    # Step 2: Retrieve evidence
    logger.info("Step 2: Retrieving evidence...")
    evidence = retriever.get_evidence_for_symptoms(
        symptoms=extracted.symptoms or [test_text],
        language=extracted.detected_language,
    )
    logger.info(f"Retrieved {len(evidence)} evidence chunks")
    
    # Step 3: Assess
    logger.info("Step 3: Performing triage assessment...")
    result = engine.assess(
        symptoms=extracted.symptoms if extracted.symptoms else [test_text],
        age=None,
        gender=None,
        symptom_duration=None,
        severity="unknown",
        extracted_text=test_text,
        evidence=evidence,
        language="en",
    )
    
    logger.info(f"Triage Level: {result.level.value}")
    logger.info(f"Level Display: {result.level_display}")
    logger.info(f"Response Source: {result.response_source}")
    logger.info(f"Recommendation length: {len(result.recommendation)}")
    logger.info(f"Recommendation preview: {result.recommendation[:200]}")
    
    # Test LLM directly
    logger.info("\nDirect LLM test...")
    prompt = "Say 'Hello, this is a test' in exactly 5 words."
    logger.info(f"Prompt: {prompt}")
    response = llm.generate(prompt, temperature=0.3)
    logger.info(f"Response: '{response}'")
    logger.info(f"Response length: {len(response) if response else 0}")
    
    return result

if __name__ == "__main__":
    try:
        result = test_triage()
        logger.info("\n✅ Test completed successfully")
    except Exception as e:
        logger.error(f"❌ Test failed: {str(e)}", exc_info=True)
        sys.exit(1)
