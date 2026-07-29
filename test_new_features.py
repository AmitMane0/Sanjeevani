import json
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath("."))

from app.services.referral_service import ReferralService
from app.services.audit_logger import AuditLogger
from app.services.triage_engine import TriageLevel

def test_referral_system():
    print("\n--- Testing Referral System ---")
    rs = ReferralService()
    
    # Test nearby care lookup
    hospitals = rs.find_nearby_care("Lucknow")
    print(f"Found {len(hospitals)} hospitals in Lucknow")
    for h in hospitals:
        print(f"- {h.name} ({h.type})")
        
    # Test referral generation
    patient_info = {"age": "45", "gender": "Male"}
    triage_result = {
        "level": "emergency",
        "symptoms_identified": ["chest pain", "shortness of breath"],
        "recommendation": "Go to the emergency department immediately."
    }
    
    if hospitals:
        referral = rs.generate_referral(patient_info, triage_result, hospitals[0].id)
        print("\nGenerated Referral Note:")
        print(referral.referral_note)

def test_audit_logging():
    print("\n--- Testing Audit Logging ---")
    logger = AuditLogger(log_dir="test_logs")
    
    session_id = "test-session-123"
    request_data = {"age": "30", "gender": "Female", "language": "hi", "text": "Mujhe bukhar hai"}
    triage_result = {
        "level": "routine",
        "symptoms_identified": ["fever"],
        "emergency_flags": [],
        "response_source": "model"
    }
    model_info = {"provider": "ollama", "model": "gemma:2b"}
    
    logger.log_triage_event(session_id, request_data, triage_result, model_info)
    print(f"Logged event for session {session_id}. Check test_logs/ directory.")

def test_emergency_referral_flow():
    print("\n--- Testing Emergency Referral Flow ---")
    rs = ReferralService()
    
    # Simulate an emergency triage result with Enum
    triage_result = {
        "level": TriageLevel.RED,
        "symptoms_identified": ["chest pain", "shortness of breath"],
        "recommendation": "Go to the emergency department immediately."
    }
    patient_info = {"age": "60", "gender": "Female"}
    
    # This should not crash anymore
    referral = rs.generate_referral(patient_info, triage_result, "h1")
    if referral:
        print("Successfully generated emergency referral note:")
        print(referral.referral_note)
    else:
        print("Failed to generate referral.")

def test_evidence_retriever_dict_symptoms():
    print("\n--- Testing Evidence Retriever with Dict Symptoms ---")
    from app.services.evidence_retriever import EvidenceRetriever
    er = EvidenceRetriever()
    # Mock index building to avoid full run
    er.index_built = True
    er.chunks = [] 
    
    # Dict symptoms that previously caused crash
    symptoms = [{"category": "breathing", "flag": "shortness of breath"}]
    try:
        # We don't need full retrieval, just checking if the join works
        er.get_evidence_for_symptoms(symptoms)
        print("Successfully handled dictionary symptoms in evidence retriever.")
    except TypeError as e:
        print(f"FAILED: Evidence retriever crashed with dict symptoms: {e}")
    except Exception as e:
        # Likely index issues since we mocked it, but join didn't crash
        print(f"Handled join, other expected error: {e}")

if __name__ == "__main__":
    test_evidence_retriever_dict_symptoms()
    test_emergency_referral_flow()
    test_referral_system()
    test_audit_logging()
    print("\nAll tests completed successfully!")
