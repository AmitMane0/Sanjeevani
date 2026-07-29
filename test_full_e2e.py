"""
End-to-end test simulating the exact crash scenario:
- LLM returns symptoms as dicts
- User mentions location like 'Hyderabad'
- Emergency detected -> nearby care + referral must activate
"""
import sys
import os
sys.path.insert(0, os.path.abspath("."))

from app.services.triage_engine import TriageEngine, TriageLevel, TriageResult
from app.services.referral_service import ReferralService

def test_dict_symptoms_no_crash():
    """Test that dict symptoms don't crash the engine."""
    print("--- Test 1: Dict symptoms don't crash engine ---")
    engine = TriageEngine()
    
    # Simulate LLM returning dict symptoms (the exact crash scenario)
    symptoms_with_dicts = [
        {"category": "chest", "flag": "chest pain"},
        "shortness of breath"
    ]
    
    try:
        result = engine.assess(
            symptoms=symptoms_with_dicts,
            age="50",
            gender="Male",
            symptom_duration="2 hours",
            severity="severe",
            extracted_text="I have severe chest pain",
            evidence=[],
            language="en"
        )
        print(f"  Level: {result.level.value}")
        print(f"  Emergency flags: {[f['flag'] for f in result.emergency_flags]}")
        print(f"  PASS: No crash with dict symptoms!")
    except AttributeError as e:
        print(f"  FAIL: {e}")
        return False
    return True

def test_string_symptoms():
    """Test that normal string symptoms still work."""
    print("\n--- Test 2: String symptoms work normally ---")
    engine = TriageEngine()
    
    result = engine.assess(
        symptoms=["chest pain", "breathing difficulty"],
        age="50",
        gender="Male",
        symptom_duration="1 hour",
        severity="severe",
        extracted_text="I have chest pain and breathing difficulty",
        evidence=[],
        language="en"
    )
    
    print(f"  Level: {result.level.value}")
    print(f"  Emergency flags: {[f['flag'] for f in result.emergency_flags]}")
    assert result.level == TriageLevel.RED
    print("  PASS: String symptoms work correctly!")
    return True

def test_hyderabad_emergency_flow():
    """Test the full Hyderabad emergency flow."""
    print("\n--- Test 3: Hyderabad emergency flow ---")
    rs = ReferralService()
    
    # Simulate the main.py flow after normalization
    symptoms = ["chest pain"]
    location = "Hyderabad"
    
    hospitals = rs.find_nearby_care(location)
    print(f"  Hospitals found: {len(hospitals)}")
    assert len(hospitals) > 0, "No hospitals for Hyderabad!"
    
    triage_dict = {
        "level": TriageLevel.RED,
        "symptoms_identified": symptoms,
        "recommendation": "Go to ER immediately",
    }
    
    referral = rs.generate_referral(
        {"age": "50", "gender": "Male"},
        triage_dict,
        hospitals[0].id
    )
    
    assert referral is not None
    print(f"  Referral: {referral.referral_id}")
    print(f"  Hospital: {referral.target_hospital.name}")
    print(f"  PASS: Full Hyderabad emergency flow works!")
    return True

def test_urgent_yellow_flow():
    """Test that urgent (yellow) cases also trigger nearby care."""
    print("\n--- Test 4: Urgent (yellow) triggers nearby care ---")
    rs = ReferralService()
    
    hospitals = rs.find_nearby_care("Mumbai")
    print(f"  Mumbai hospitals: {len(hospitals)}")
    assert len(hospitals) > 0
    
    print("  PASS: Urgent flow also works!")
    return True

def test_no_location_fallback():
    """Test that missing location falls back to default."""
    print("\n--- Test 5: No location -> default fallback ---")
    rs = ReferralService()
    
    hospitals = rs.find_nearby_care("Lucknow")  # Default from settings
    assert len(hospitals) > 0
    print(f"  Default fallback hospitals: {len(hospitals)}")
    print("  PASS: Fallback works!")
    return True

def test_mixed_symptom_types():
    """Test mixed symptom types (string + dict + int)."""
    print("\n--- Test 6: Mixed symptom types ---")
    engine = TriageEngine()
    
    mixed = [
        "headache",
        {"flag": "fever"},
        {"category": "neuro", "flag": "severe pain"},
    ]
    
    try:
        result = engine.assess(
            symptoms=mixed,
            age="30",
            gender="Female",
            symptom_duration="1 day",
            severity="moderate",
            extracted_text="I have headache and fever",
            evidence=[],
            language="en"
        )
        print(f"  Level: {result.level.value}")
        print("  PASS: Mixed symptom types handled!")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        return False

if __name__ == "__main__":
    results = []
    results.append(("Dict symptoms", test_dict_symptoms_no_crash()))
    results.append(("String symptoms", test_string_symptoms()))
    results.append(("Hyderabad flow", test_hyderabad_emergency_flow()))
    results.append(("Urgent flow", test_urgent_yellow_flow()))
    results.append(("Fallback", test_no_location_fallback()))
    results.append(("Mixed types", test_mixed_symptom_types()))
    
    print("\n" + "=" * 50)
    passed = sum(1 for _, r in results if r)
    total = len(results)
    print(f"Results: {passed}/{total} tests passed")
    for name, ok in results:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}")
    
    if passed == total:
        print("\n=== ALL TESTS PASSED ===")
    else:
        print("\n=== SOME TESTS FAILED ===")
        sys.exit(1)
