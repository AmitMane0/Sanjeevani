import json
import logging
import uuid
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict

logger = logging.getLogger("sanjeevani-referral")

@dataclass
class Hospital:
    id: str
    name: str
    address: str
    city: str
    state: str
    phone: str
    specialties: List[str]
    type: str  # Public, Private, Community Health Center (CHC), Primary Health Center (PHC)
    emergency_services: bool

@dataclass
class Referral:
    referral_id: str
    patient_age: Optional[str]
    patient_gender: Optional[str]
    symptoms: List[str]
    triage_level: str
    target_hospital: Hospital
    timestamp: str
    referral_note: str

class ReferralService:
    """Service for nearby care lookup and referral generation."""

    def __init__(self):
        # Database of healthcare facilities across major Indian cities
        self.hospitals = [
            # ─── Hyderabad, Telangana ───
            Hospital(
                id="h1", name="Osmania General Hospital", address="Afzal Gunj", city="Hyderabad", 
                state="Telangana", phone="040-23318181", specialties=["General Medicine", "Cardiology", "Emergency"],
                type="Public", emergency_services=True
            ),
            Hospital(
                id="h3", name="Gandhi Hospital", address="Musheerabad", city="Hyderabad", 
                state="Telangana", phone="040-27524444", specialties=["Pediatrics", "Emergency", "Surgery"],
                type="Public", emergency_services=True
            ),
            Hospital(
                id="h5", name="Government Maternity Hospital", address="Sultan Bazaar", city="Hyderabad", 
                state="Telangana", phone="040-24754343", specialties=["General Medicine", "Immunization", "Maternity"],
                type="Public", emergency_services=False
            ),
            # ─── Sitapur, Uttar Pradesh ───
            Hospital(
                id="h2", name="Rural Health Center", address="Village Block A", city="Sitapur", 
                state="Uttar Pradesh", phone="05862-234567", specialties=["General Medicine", "Pediatrics"],
                type="CHC", emergency_services=True
            ),
            Hospital(
                id="h4", name="District Memorial Hospital", address="Hospital Road", city="Sitapur", 
                state="Uttar Pradesh", phone="05862-987654", specialties=["Surgery", "Maternity", "Emergency"],
                type="Public", emergency_services=True
            ),
            # ─── Hyderabad, Telangana ───
            Hospital(
                id="h6", name="Osmania General Hospital", address="Afzal Gunj", city="Hyderabad", 
                state="Telangana", phone="040-23318181", specialties=["General Medicine", "Emergency", "Trauma", "Cardiology"],
                type="Public", emergency_services=True
            ),
            Hospital(
                id="h7", name="Gandhi Hospital", address="Musheerabad", city="Hyderabad", 
                state="Telangana", phone="040-27524444", specialties=["General Medicine", "Emergency", "Surgery", "Cardiology", "Neurology"],
                type="Public", emergency_services=True
            ),
            Hospital(
                id="h8", name="KIMS Hospitals (Krishna Institute of Medical Sciences)", address="Minister Road, Secunderabad", city="Hyderabad", 
                state="Telangana", phone="040-44192020", specialties=["Cardiology", "Neurology", "Oncology", "Emergency", "Orthopedics"],
                type="Private", emergency_services=True
            ),
            Hospital(
                id="h9", name="Apollo Hospitals Hyderabad", address="Jubilee Hills", city="Hyderabad", 
                state="Telangana", phone="040-23607777", specialties=["Cardiology", "Neurology", "Oncology", "Emergency", "Transplant"],
                type="Private", emergency_services=True
            ),
            Hospital(
                id="h10", name="Yashoda Hospitals", address="Somajiguda", city="Hyderabad", 
                state="Telangana", phone="040-23444444", specialties=["Cardiology", "Neurology", "Oncology", "Emergency", "Pediatrics"],
                type="Private", emergency_services=True
            ),
            Hospital(
                id="h11", name="Government Maternity Hospital", address="Sultan Bazaar", city="Hyderabad", 
                state="Telangana", phone="040-24754343", specialties=["Maternity", "Gynecology", "Neonatology"],
                type="Public", emergency_services=True
            ),
            # ─── Delhi / New Delhi ───
            Hospital(
                id="h12", name="AIIMS (All India Institute of Medical Sciences)", address="Ansari Nagar West", city="New Delhi", 
                state="Delhi", phone="011-26588500", specialties=["All Specialties", "Emergency", "Trauma", "Cardiology", "Neurology", "Oncology"],
                type="Public", emergency_services=True
            ),
            Hospital(
                id="h13", name="Safdarjung Hospital", address="Ansari Nagar West", city="New Delhi", 
                state="Delhi", phone="011-26710232", specialties=["General Medicine", "Emergency", "Surgery", "Cardiology"],
                type="Public", emergency_services=True
            ),
            Hospital(
                id="h14", name="Ram Manohar Lohia Hospital", address="Baba Kharak Singh Marg", city="New Delhi", 
                state="Delhi", phone="011-23404040", specialties=["General Medicine", "Emergency", "Pediatrics", "Gynecology"],
                type="Public", emergency_services=True
            ),
            Hospital(
                id="h15", name="Max Super Speciality Hospital", address="Press Enclave Road, Saket", city="New Delhi", 
                state="Delhi", phone="011-26515050", specialties=["Cardiology", "Oncology", "Neurology", "Emergency", "Orthopedics"],
                type="Private", emergency_services=True
            ),
            # ─── Mumbai, Maharashtra ───
            Hospital(
                id="h16", name="KEM Hospital (King Edward Memorial)", address="Parel", city="Mumbai", 
                state="Maharashtra", phone="022-24142020", specialties=["General Medicine", "Emergency", "Cardiology", "Neurology", "Surgery"],
                type="Public", emergency_services=True
            ),
            Hospital(
                id="h17", name="Tata Memorial Hospital", address="Parel", city="Mumbai", 
                state="Maharashtra", phone="022-24177000", specialties=["Oncology", "Cancer Treatment", "Emergency"],
                type="Public", emergency_services=True
            ),
            Hospital(
                id="h18", name="Lilavati Hospital", address="A Bandra Reclamation", city="Mumbai", 
                state="Maharashtra", phone="022-67152222", specialties=["Cardiology", "Neurology", "Oncology", "Emergency", "Pediatrics"],
                type="Private", emergency_services=True
            ),
            # ─── Bangalore, Karnataka ───
            Hospital(
                id="h19", name="NIMHANS (National Institute of Mental Health)", address="Hosur Road", city="Bangalore", 
                state="Karnataka", phone="080-26995000", specialties=["Neurology", "Psychiatry", "Neurosurgery"],
                type="Public", emergency_services=True
            ),
            Hospital(
                id="h20", name="Victoria Hospital", address="K R Road", city="Bangalore", 
                state="Karnataka", phone="080-26701281", specialties=["General Medicine", "Emergency", "Surgery", "Maternity"],
                type="Public", emergency_services=True
            ),
            Hospital(
                id="h21", name="Narayana Health City", address="Bommasandra", city="Bangalore", 
                state="Karnataka", phone="080-71222200", specialties=["Cardiology", "Cardiac Surgery", "Oncology", "Emergency", "Pediatrics"],
                type="Private", emergency_services=True
            ),
            # ─── Chennai, Tamil Nadu ───
            Hospital(
                id="h22", name="Rajiv Gandhi Government General Hospital", address="Park Town", city="Chennai", 
                state="Tamil Nadu", phone="044-25305000", specialties=["General Medicine", "Emergency", "Surgery", "Cardiology", "Neurology"],
                type="Public", emergency_services=True
            ),
            Hospital(
                id="h23", name="Apollo Hospital Greams Road", address="Greams Road", city="Chennai", 
                state="Tamil Nadu", phone="044-28293333", specialties=["Cardiology", "Neurology", "Oncology", "Emergency", "Transplant"],
                type="Private", emergency_services=True
            ),
            # ─── Kolkata, West Bengal ───
            Hospital(
                id="h24", name="SSKM Hospital (Medical College Kolkata)", address="AJC Bose Road", city="Kolkata", 
                state="West Bengal", phone="033-22044238", specialties=["General Medicine", "Emergency", "Surgery", "Cardiology"],
                type="Public", emergency_services=True
            ),
            Hospital(
                id="h25", name="Fortis Hospital Kolkata", address="Anandapur", city="Kolkata", 
                state="West Bengal", phone="033-66284444", specialties=["Cardiology", "Neurology", "Oncology", "Emergency"],
                type="Private", emergency_services=True
            ),
            # ─── Pune, Maharashtra ───
            Hospital(
                id="h26", name="Ruby Hall Clinic", address="Sassoon Road", city="Pune", 
                state="Maharashtra", phone="020-66455000", specialties=["Cardiology", "Neurology", "Oncology", "Emergency"],
                type="Private", emergency_services=True
            ),
            Hospital(
                id="h27", name="Sassoon General Hospital", address="Sassoon Road", city="Pune", 
                state="Maharashtra", phone="020-26127100", specialties=["General Medicine", "Emergency", "Surgery", "Maternity"],
                type="Public", emergency_services=True
            ),
            # ─── Ahmedabad, Gujarat ───
            Hospital(
                id="h28", name="L G Hospital", address="Maninagar", city="Ahmedabad", 
                state="Gujarat", phone="079-25432005", specialties=["General Medicine", "Emergency", "Surgery"],
                type="Public", emergency_services=True
            ),
            Hospital(
                id="h29", name="Sterling Hospital", address="Off CG Road", city="Ahmedabad", 
                state="Gujarat", phone="079-40011000", specialties=["Cardiology", "Neurology", "Oncology", "Emergency"],
                type="Private", emergency_services=True
            ),
            # ─── Jaipur, Rajasthan ───
            Hospital(
                id="h30", name="SMS Hospital (Sawai Man Singh)", address="JLN Marg", city="Jaipur", 
                state="Rajasthan", phone="0141-2518121", specialties=["General Medicine", "Emergency", "Surgery", "Cardiology"],
                type="Public", emergency_services=True
            ),
            # ─── Patna, Bihar ───
            Hospital(
                id="h31", name="PMCH (Patna Medical College Hospital)", address="Ashok Rajpath", city="Patna", 
                state="Bihar", phone="0612-2261581", specialties=["General Medicine", "Emergency", "Surgery", "Maternity"],
                type="Public", emergency_services=True
            ),
            # ─── Bhopal, Madhya Pradesh ───
            Hospital(
                id="h32", name="AIIMS Bhopal", address="Bypass Road, Karond", city="Bhopal", 
                state="Madhya Pradesh", phone="0755-6714100", specialties=["General Medicine", "Emergency", "Surgery", "Cardiology", "Neurology"],
                type="Public", emergency_services=True
            ),
        ]

    def find_nearby_care(self, location_query: str, specialty_needed: Optional[str] = None) -> List[Hospital]:
        """Find hospitals matching location and specialty."""
        results = []
        query = location_query.lower().strip()
        
        for h in self.hospitals:
            # Match city, state, or address (case-insensitive)
            city_match = query in h.city.lower()
            state_match = query in h.state.lower()
            address_match = query in h.address.lower()
            
            if city_match or state_match or address_match:
                # If specialty requested, filter by it
                if specialty_needed:
                    if any(specialty_needed.lower() in s.lower() for s in h.specialties):
                        results.append(h)
                else:
                    results.append(h)
        
        # Return top 3 matches (prioritize those with emergency services)
        emergency_results = [h for h in results if h.emergency_services]
        non_emergency_results = [h for h in results if not h.emergency_services]
        
        # Return up to 3 results, prioritizing emergency-capable hospitals
        emergency_top = emergency_results[:3]
        remaining_slots = 3 - len(emergency_top)
        combined = emergency_top + non_emergency_results[:remaining_slots]
        return combined[:3]

    def generate_referral(self, patient_info: Dict, triage_result: Dict, hospital_id: str, llm_service=None) -> Optional[Referral]:
        """Generate a formal referral note for a specific hospital using Gemma 4 for clinical quality."""
        hospital = next((h for h in self.hospitals if h.id == hospital_id), None)
        if not hospital:
            return None
        
        referral_id = f"REF-{uuid.uuid4().hex[:8].upper()}"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        level = triage_result.get("level", "Routine")
        if hasattr(level, 'value'):
            level = level.value
        level = str(level).upper()
        
        symptoms_raw = triage_result.get("symptoms_identified", [])
        symptoms_list = []
        for s in symptoms_raw:
            if isinstance(s, dict):
                symptoms_list.append(s.get('flag', s.get('category', str(s))))
            else:
                symptoms_list.append(str(s))
        symptoms = ", ".join(symptoms_list)

        if llm_service:
            # Use Gemma 4 to generate a professional medical referral
            prompt = f"""### MEDICAL REFERRAL GENERATOR (Sanjeevani AI Triage)

Generate a PROFESSIONAL medical referral note with the following structure:

**PATIENT DATA:**
- Age: {patient_info.get('age', 'N/A')}
- Gender: {patient_info.get('gender', 'N/A')}
- Symptoms: {symptoms}
- Duration: {triage_result.get('patient_info', {}).get('duration', 'N/A')}
- Triage Level: {level}
- Clinical Rationale: {triage_result.get('rationale', 'N/A')}

**TARGET HOSPITAL:**
- Name: {hospital.name}
- Address: {hospital.address}, {hospital.city}, {hospital.state}
- Type: {hospital.type}

**FORMAT REQUIRED:**

---

**MEDICAL REFERRAL NOTE**

**TO:** {hospital.type} Department, {hospital.name}, {hospital.address}, {hospital.city}

**PATIENT SUMMARY**
**Age:** {patient_info.get('age', 'N/A')} years
**Gender:** {patient_info.get('gender', 'N/A')}
**Presenting Symptoms:** [List symptoms clearly]

**TRIAGE FINDINGS**
**Triage Level:** {level}
**Clinical Status:** [Describe the urgency and clinical significance]

**CLINICAL RATIONALE**
[Provide detailed justification for the triage level, potential life-threatening conditions to rule out, and why immediate assessment is required]

**INSTRUCTIONS FOR FACILITY**
1. [First action]
2. [Second action]
3. [Third action]
4. [Fourth action]
5. [Fifth action, if applicable]

**DISCLAIMER:** This is an AI-generated triage note for informational purposes only. A full clinical evaluation is required.

---

IMPORTANT:
- Use formal medical language
- Be specific about symptoms and conditions
- Provide 4-5 clear, actionable instructions
- Make the rationale clinically sound and evidence-based
- Return ONLY the formatted referral note"""
            
            try:
                note = llm_service.generate(prompt, temperature=0.2)
            except Exception as e:
                logger.error(f"LLM Referral generation failed: {e}")
                note = self._generate_fallback_note(referral_id, timestamp, hospital, patient_info, level, symptoms, triage_result)
        else:
            note = self._generate_fallback_note(referral_id, timestamp, hospital, patient_info, level, symptoms, triage_result)
        
        return Referral(
            referral_id=referral_id,
            patient_age=patient_info.get('age'),
            patient_gender=patient_info.get('gender'),
            symptoms=symptoms_list,
            triage_level=level,
            target_hospital=hospital,
            timestamp=timestamp,
            referral_note=note
        )

    def _generate_fallback_note(self, referral_id, timestamp, hospital, patient_info, level, symptoms, triage_result):
        """Generate a professionally formatted fallback referral note when LLM is unavailable."""
        
        # Parse triage level to clinical status
        if level == "EMERGENCY":
            clinical_status = "The patient requires urgent evaluation and immediate stabilization. Symptoms indicate potential life-threatening conditions requiring concurrent diagnostic investigation."
            instructions = [
                "Immediate stabilization and continuous hemodynamic monitoring.",
                "Urgent 12-lead ECG and relevant cardiac enzyme profiling.",
                "Comprehensive physical and neurological examination.",
                "Evaluation of vital signs, particularly blood pressure and heart rate.",
                "Escalate to appropriate specialty (Cardiology/Neurology) based on findings.",
            ]
        elif level == "URGENT":
            clinical_status = "The patient requires prompt evaluation and assessment. Symptoms suggest conditions that may deteriorate without timely intervention."
            instructions = [
                "Prioritize patient assessment within 30 minutes.",
                "Obtain complete vital signs and clinical examination.",
                "Perform relevant investigations based on presenting symptoms.",
                "Notify senior clinician for evaluation and triage decision.",
                "Arrange appropriate specialist consultation if indicated.",
            ]
        else:  # ROUTINE
            clinical_status = "The patient can be evaluated and managed through standard care pathways. No immediate life-threat identified, but clinical evaluation is necessary."
            instructions = [
                "Obtain full patient history and vital signs.",
                "Perform appropriate physical examination.",
                "Order relevant investigations as per clinical judgment.",
                "Provide appropriate treatment or follow-up recommendations.",
                "Ensure patient education and safety precautions.",
            ]
        
        instructions_text = "\n".join([f"{i+1}. {inst}" for i, inst in enumerate(instructions)])
        
        note = f"""**MEDICAL REFERRAL NOTE**

**TO:** {hospital.type} Department, {hospital.name}, {hospital.address}, {hospital.city}, {hospital.state}

**PATIENT SUMMARY**
**Age:** {patient_info.get('age', 'Not specified')} years
**Gender:** {patient_info.get('gender', 'Not specified')}
**Presenting Symptoms:** {symptoms}
**Duration:** {triage_result.get('patient_info', {}).get('duration', 'Not specified')}

**TRIAGE FINDINGS**
**Triage Level:** {level}
**Clinical Status:** {clinical_status}

**CLINICAL RATIONALE**
{triage_result.get('rationale', 'Assessment indicates need for immediate evaluation and intervention to rule out life-threatening conditions and provide appropriate medical management.')}

**INSTRUCTIONS FOR FACILITY**
{instructions_text}

**DISCLAIMER:** This is an AI-generated triage note for informational purposes only. A full clinical evaluation is required."""
        
        return note
