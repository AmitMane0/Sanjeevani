#!/usr/bin/env python3
"""
Minimal test of Ollama LLM response directly without retriever.
"""

import logging
import sys  
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("test-llm")

sys.path.insert(0, os.path.dirname(__file__))

from app.settings import Settings
from app.services.llm_service import LLMService

def test_llm():
    logger.info("Testing Ollama LLM service...")
    
    settings = Settings()
    logger.info(f"LLM Provider: {settings.LLM_PROVIDER}")
    logger.info(f"LLM Model: {settings.LLM_MODEL}")
    logger.info(f"LLM Timeout: {settings.LLM_REQUEST_TIMEOUT_SECONDS}s")
    logger.info(f"LLM Temperature: {settings.LLM_TEMPERATURE}")
    logger.info(f"LLM Max Tokens: {settings.LLM_MAX_TOKENS}")
    
    llm = LLMService()
    logger.info(f"LLM Available: {llm.is_model_available()}")
    
    # Test 1: Simple completion
    logger.info("\n=== Test 1: Simple completion ===")
    prompt1 = "Say Hello five times."
    logger.info(f"Q: {prompt1}")
    response1 = llm.generate(prompt1, temperature=0.1)
    logger.info(f"A: {response1}")
    logger.info(f"Response length: {len(response1) if response1 else 0}")
    
    # Test 2: With system prompt
    logger.info("\n=== Test 2: With system prompt ===")
    system_prompt = "You are a medical assistant. Keep responses short."
    prompt2 = "What is a fever?"
    logger.info(f"System: {system_prompt}")
    logger.info(f"Q: {prompt2}")
    response2 = llm.generate(prompt2, system_prompt=system_prompt, temperature=0.3)
    logger.info(f"A: {response2}")
    logger.info(f"Response length: {len(response2) if response2 else 0}")
    
    # Test 3: With language parameter
    logger.info("\n=== Test 3: With language parameter ===")
    prompt3 = "Respond in Hindi. What is a cold?"
    logger.info(f"Q: {prompt3}")
    response3 = llm.generate(prompt3, temperature=0.2, language="hi")
    logger.info(f"A: {response3}")
    logger.info(f"Response length: {len(response3) if response3 else 0}")
    
    # Test 4: Medical triage prompt
    logger.info("\n=== Test 4: Medical triage prompt ===")
    triage_prompt = """You are a medical triage assistant. Classify this scenario:
    Symptoms: fever, headache
    Duration: 2 days
    
    Respond with:
    1. EMERGENCY / URGENT / ROUTINE
    2. One sentence recommendation"""
    logger.info(f"Q: {triage_prompt}")
    response4 = llm.generate(triage_prompt, temperature=0.3)
    logger.info(f"A: {response4}")
    logger.info(f"Response length: {len(response4) if response4 else 0}")
    
    return response1, response2, response3, response4

if __name__ == "__main__":
    try:
        r1, r2, r3, r4 = test_llm()
        logger.info("\n✅ All tests completed")
        if not any([r1, r2, r3, r4]):
            logger.error("❌ All LLM responses were empty!")
            sys.exit(1)
    except Exception as e:
        logger.error(f"❌ Test failed: {str(e)}", exc_info=True)
        sys.exit(1)
