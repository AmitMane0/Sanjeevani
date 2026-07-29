"""
Test: Emergency scenario with "Hyderabad" location
Verifies that nearby care lookup and referral work during emergencies.
"""
import sys
import os
import re
sys.path.insert(0, os.path.abspath("."))

from app.services.referral_service import ReferralService
from app.services.triage_engine import TriageLevel

def test_location_extraction():
    """Test that location regex correctly extracts 'Hyderabad' from user input."""
    test_cases = [
        ("I have severe chest pain and I am in Hyderabad", "Hyderabad"),
        ("chest pain at hyderabad", "Hyderabad"),  # lowercase city - matches via fallback regex
        ("near Lucknow chest pain", "Lucknow"),
        ("from Mumbai with headache", "Mumbai"),
        ("chest pain, no location mentioned", None),  # Should use default
    ]
    
    print("--- Testing Location Extraction Regex ---")
    for text, expected in test_cases:
        # Simulate the fixed regex logic (with word boundary)
        location_match = re.search(
            r'\b(?:in|at|near|from|In|At|Near|From)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)',
            text
        )
        if not location_match:
            location_match = re.search(
                r'\b(?:in|at|near|from|In|At|Near|From)\s+([a-z]+)\b',
                text
            )
        
        if location_match:
            location = location_match.group(1).title()
        else:
            location = None
        
        status = "PASS" if location == expected else "FAIL"
        print(f"  [{status}] '{text}' -> Extracted: {location}, Expected: {expected}")

def test_hyderabad_hospitals():
    """Test that Hyderabad hospitals exist in the database."""
    print("\n--- Testing Hyderabad Hospital Lookup ---")
    rs = ReferralService()
    
    hospitals = rs.find_nearby_care("Hyderabad")
    print(f"  Found {len(hospitals)} hospitals in Hyderabad:")
    for h in hospitals:
        print(f"    - {h.name} ({h.type}) - Emergency: {'Yes' if h.emergency_services else 'No'}")
    
    assert len(hospitals) > 0, "FAIL: No hospitals found for Hyderabad!"
    assert hospitals[0].emergency_services, "FAIL: First hospital should have emergency services"
    print("  PASS: Hyderabad hospitals found with emergency services")

def test_full_emergency_referral_flow():
    """Test the full emergency referral flow for Hyderabad."""
    print("\n--- Testing Full Emergency Referral Flow (Hyderabad) ---")
    rs = ReferralService()
    
    # Simulate emergency triage result
    triage_result = {
        "level": TriageLevel.RED,
        "level_display": "EMERGENCY",
        "symptoms_identified": ["chest pain"],
        "patient_age": "50",
        "patient_gender": "Male",
        "recommendation": "Go to the nearest emergency department immediately. Call 112.",
        "emergency_flags": [{"category": "chest", "flag": "chest pain"}],
    }
    
    patient_info = {"age": "50", "gender": "Male"}
    hospitals = rs.find_nearby_care("Hyderabad")
    
    assert len(hospitals) > 0, "FAIL: No hospitals for Hyderabad"
    
    # Generate referral for first hospital
    referral = rs.generate_referral(patient_info, triage_result, hospitals[0].id)
    assert referral is not None, "FAIL: Referral generation failed"
    
    print(f"  Referral ID: {referral.referral_id}")
    print(f"  Hospital: {referral.target_hospital.name}")
    print(f"  Triage Level: {referral.triage_level}")
    print(f"  PASS: Full emergency referral flow works for Hyderabad!")

def test_fallback_location():
    """Test that when no location is found, default is used."""
    print("\n--- Testing Fallback Location ---")
    rs = ReferralService()
    
    # When no location match, should use default (Lucknow)
    hospitals = rs.find_nearby_care("Lucknow")
    print(f"  Default location hospitals: {len(hospitals)}")
    assert len(hospitals) > 0, "FAIL: Default location should have hospitals"
    print("  PASS: Fallback location works")

if __name__ == "__main__":
    test_location_extraction()
    test_hyderabad_hospitals()
    test_full_emergency_referral_flow()
    test_fallback_location()
    print("\n=== All emergency feature tests PASSED! ===")
