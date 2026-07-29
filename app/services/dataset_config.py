"""
Configuration file for the Sanjeevani Health Dataset Downloader.

Contains categorized PDF document URLs from WHO, CDC, ICMR, AIIMS, NHM, and NICE
covering emergency health topics relevant to multilingual health triage.
"""

# ─── Base Directories ────────────────────────────────────────────────────────
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
PDF_DIR = os.path.join(DATASET_DIR, "pdfs")
TXT_DIR = os.path.join(DATASET_DIR, "txt")

# ─── PDF Sources ─────────────────────────────────────────────────────────────

DOCUMENT_SOURCES = [
    # ── WHO (World Health Organization) ──────────────────────────────────
    {
        "source": "WHO",
        "title": "Integrated Management of Childhood Illness (IMCI) Chart Booklet",
        "topics": [
            "Emergency warning signs (red flags)",
            "Symptom assessment",
            "Primary care guidance",
            "Maternal and child health",
            "Fever",
            "Cough",
            "Difficulty breathing",
            "Diarrhea",
            "Vomiting",
        ],
        "url": "https://cdn.who.int/media/docs/default-source/mca-documents/child/imci-integrated-management-of-childhood-illness/imci-in-service-training/imci-chart-booklet.pdf",
        "filename": "WHO_IMCI_Chart_Booklet.pdf",
    },
    {
        "source": "WHO",
        "title": "IMCI - Integrated Management of Childhood Illness (Booklet)",
        "topics": [
            "Maternal and child health",
            "Fever",
            "Cough",
            "Difficulty breathing",
            "Diarrhea",
            "Common infectious diseases",
            "Emergency warning signs (red flags)",
        ],
        "url": "https://platform.who.int/docs/default-source/mca-documents/policy-documents/operational-guidance/AFG-MN-62-01-OPERATIONALGUIDANCE-2015-eng-IMCI-Booklet.pdf",
        "filename": "WHO_IMCI_Booklet_AFG.pdf",
    },
    {
        "source": "WHO",
        "title": "Integrated Management of Childhood Illness (ECU Edition)",
        "topics": [
            "Maternal and child health",
            "Symptom assessment",
            "Referral recommendations",
            "Emergency warning signs (red flags)",
        ],
        "url": "https://knowledgehub.health.gov.za/system/files/elibdownloads/2023-05/2022%20IMCI%20chart%20booklet_final.pdf",
        "filename": "WHO_IMCI_ECU_Edition.pdf",
    },
    {
        "source": "WHO",
        "title": "Standard Treatment Protocol of Emergency Health Service Package",
        "topics": [
            "Emergency warning signs (red flags)",
            "Symptom assessment",
            "Primary care guidance",
            "Referral recommendations",
            "Fever",
            "Chest pain",
            "Abdominal pain",
            "Difficulty breathing",
            "Stroke symptoms",
            "Seizures",
            "Pregnancy emergencies",
        ],
        "url": "https://cdn.who.int/media/docs/default-source/nepal-documents/hss_nepal/standard-treatment-protocol-of-emergency-health-service-package.pdf",
        "filename": "WHO_Emergency_Treatment_Protocol.pdf",
    },
    {
        "source": "WHO",
        "title": "Clinical Guideline of Acute Stroke Management",
        "topics": [
            "Stroke symptoms",
            "Emergency warning signs (red flags)",
            "Referral recommendations",
        ],
        "url": "https://extranet.who.int/ncdccs/Data/MNG_D1_1.%20Clinical%20guideline%20of%20Acute%20Stroke%20.pdf",
        "filename": "WHO_Acute_Stroke_Guideline.pdf",
    },
    {
        "source": "WHO",
        "title": "Antibiotic Guidelines (Copenhagen)",
        "topics": [
            "Common infectious diseases",
            "Fever",
            "Primary care guidance",
            "Home-care advice",
        ],
        "url": "https://platform.who.int/docs/default-source/mca-documents/policy-documents/guideline/COK-AD-17-05-GUIDELINE-2018-eng-Antibiotic-Guidelines.pdf",
        "filename": "WHO_Antibiotic_Guidelines.pdf",
    },
    {
        "source": "WHO",
        "title": "Early Warning Alert and Response in Emergencies (EWAR)",
        "topics": [
            "Emergency warning signs (red flags)",
            "Common infectious diseases",
            "Symptom assessment",
        ],
        "url": "https://applications.emro.who.int/docs/EMRPUB_2018_20364_EN.pdf",
        "filename": "WHO_EWAR_Emergencies.pdf",
    },

    # ── ICMR (Indian Council of Medical Research) ────────────────────────
    {
        "source": "ICMR",
        "title": "STW Manual Volume 1 - Standard Treatment Workflows",
        "topics": [
            "Symptom assessment",
            "Primary care guidance",
            "Referral recommendations",
            "Home-care advice",
            "Emergency warning signs (red flags)",
        ],
        "url": "https://www.icmr.gov.in/icmrobject/custom_data/pdf/downloadable-books/STW_Manual_v1.pdf",
        "filename": "ICMR_STW_Manual_Volume1.pdf",
    },
    {
        "source": "ICMR",
        "title": "Consensus Guidelines: Febrile Child in Emergency Department",
        "topics": [
            "Fever",
            "Emergency warning signs (red flags)",
            "Symptom assessment",
            "Referral recommendations",
            "Maternal and child health",
        ],
        "url": "https://www.icmr.gov.in/icmrobject/uploads/STWs/1725952338_paediatrics_fever_in_children.pdf",
        "filename": "ICMR_Febrile_Child_Guidelines.pdf",
    },
    {
        "source": "ICMR",
        "title": "Paediatrics STWs - Diarrhea Management",
        "topics": [
            "Diarrhea",
            "Maternal and child health",
            "Emergency warning signs (red flags)",
            "Home-care advice",
        ],
        "url": "https://www.icmr.gov.in/icmrobject/uploads/STWs/1725952338_paediatrics_diarrhea.pdf",
        "filename": "ICMR_Paediatrics_Diarrhea.pdf",
    },
    {
        "source": "ICMR",
        "title": "Neurology STWs - Headache",
        "topics": [
            "Headache",
            "Symptom assessment",
            "Referral recommendations",
            "Emergency warning signs (red flags)",
        ],
        "url": "https://www.icmr.gov.in/icmrobject/uploads/STWs/1725952344_neurology_headache.pdf",
        "filename": "ICMR_Neurology_Headache.pdf",
    },
    {
        "source": "ICMR",
        "title": "Neurology STWs - Stroke",
        "topics": [
            "Stroke symptoms",
            "Emergency warning signs (red flags)",
            "Referral recommendations",
            "Symptom assessment",
        ],
        "url": "https://www.icmr.gov.in/icmrobject/uploads/STWs/1725952342_neurology_stroke.pdf",
        "filename": "ICMR_Neurology_Stroke.pdf",
    },
    {
        "source": "ICMR",
        "title": "Neurology STWs - Epilepsy / Seizures",
        "topics": [
            "Seizures",
            "Emergency warning signs (red flags)",
            "Referral recommendations",
            "Symptom assessment",
        ],
        "url": "https://www.icmr.gov.in/icmrobject/uploads/STWs/1725952345_neurology_epilepsy.pdf",
        "filename": "ICMR_Neurology_Epilepsy_Seizures.pdf",
    },
    {
        "source": "ICMR",
        "title": "Neurology STWs - Acute Paralysis",
        "topics": [
            "Stroke symptoms",
            "Emergency warning signs (red flags)",
            "Referral recommendations",
        ],
        "url": "https://www.icmr.gov.in/icmrobject/uploads/STWs/1725952346_neurology_acute_paralysis.pdf",
        "filename": "ICMR_Neurology_Acute_Paralysis.pdf",
    },
    {
        "source": "ICMR",
        "title": "OBG STWs - Post Partum Haemorrhage (PPH)",
        "topics": [
            "Pregnancy emergencies",
            "Maternal and child health",
            "Emergency warning signs (red flags)",
            "Referral recommendations",
        ],
        "url": "https://www.icmr.gov.in/icmrobject/uploads/STWs/1768382528_updatedpostpartumhaemorrhage.pdf",
        "filename": "ICMR_OBG_Postpartum_Haemorrhage.pdf",
    },
    {
        "source": "ICMR",
        "title": "OBG STWs - Antenatal Management",
        "topics": [
            "Pregnancy emergencies",
            "Maternal and child health",
            "Symptom assessment",
            "Referral recommendations",
        ],
        "url": "https://www.icmr.gov.in/icmrobject/uploads/STWs/1771568619_ante-natalmanagementofnormalpregnancy-7.pdf",
        "filename": "ICMR_OBG_Antenatal_Management.pdf",
    },
    {
        "source": "ICMR",
        "title": "Paediatrics STWs - Dengue Fever",
        "topics": [
            "Fever",
            "Common infectious diseases",
            "Maternal and child health",
            "Emergency warning signs (red flags)",
        ],
        "url": "https://www.icmr.gov.in/icmrobject/uploads/STWs/1725952338_paediatrics_dengue_fever.pdf",
        "filename": "ICMR_Paediatrics_Dengue_Fever.pdf",
    },
    {
        "source": "ICMR",
        "title": "Paediatrics STWs - Sepsis and Septic Shock",
        "topics": [
            "Common infectious diseases",
            "Fever",
            "Emergency warning signs (red flags)",
            "Referral recommendations",
        ],
        "url": "https://www.icmr.gov.in/icmrobject/uploads/STWs/1725952338_paediatrics_sepsis_and_septic_shock_in_children.pdf",
        "filename": "ICMR_Paediatrics_Sepsis.pdf",
    },
    {
        "source": "ICMR",
        "title": "Neurology STWs - Neuro-infections",
        "topics": [
            "Common infectious diseases",
            "Headache",
            "Seizures",
            "Fever",
            "Emergency warning signs (red flags)",
        ],
        "url": "https://www.icmr.gov.in/icmrobject/uploads/STWs/1725952343_neurology_neuroinfections.pdf",
        "filename": "ICMR_Neurology_Neuroinfections.pdf",
    },

    # ── NHM (National Health Mission, India) ─────────────────────────────
    {
        "source": "NHM",
        "title": "Operational Guidelines for Management of Common Emergencies at HWC",
        "topics": [
            "Emergency warning signs (red flags)",
            "Symptom assessment",
            "Primary care guidance",
            "Referral recommendations",
            "Home-care advice",
            "Fever",
            "Chest pain",
            "Abdominal pain",
            "Difficulty breathing",
            "Pregnancy emergencies",
        ],
        "url": "https://nhsrcindia.org/sites/default/files/2021-07/Emergency%20OGs%20at%20HWC.pdf",
        "filename": "NHM_Emergency_OGs_HWC.pdf",
    },
    {
        "source": "NHM",
        "title": "Operational and Technical Guidelines on Emergency Care Services at District Hospital",
        "topics": [
            "Emergency warning signs (red flags)",
            "Symptom assessment",
            "Primary care guidance",
            "Referral recommendations",
            "Fever",
            "Chest pain",
            "Abdominal pain",
            "Cough",
            "Difficulty breathing",
            "Diarrhea",
            "Vomiting",
            "Stroke symptoms",
            "Seizures",
            "Pregnancy emergencies",
        ],
        "url": "https://nhsrcindia.org/sites/default/files/OT_emergency%20services%20at%20DH_inside_dt%2003%20march%202023_revised.pdf",
        "filename": "NHM_Emergency_Care_District_Hospital.pdf",
    },
    {
        "source": "NHM",
        "title": "IPHS Guidelines for District Hospitals (101-500 beds)",
        "topics": [
            "Primary care guidance",
            "Referral recommendations",
            "Emergency warning signs (red flags)",
            "Maternal and child health",
        ],
        "url": "https://nhm.gov.in/images/pdf/guidelines/iphs/iphs-revised-guidlines-2012/district-hospital.pdf",
        "filename": "NHM_IPHS_District_Hospital.pdf",
    },

    # ── NICE (National Institute for Health and Care Excellence) ─────────
    {
        "source": "NICE",
        "title": "Headaches in Over 12s: Diagnosis and Management (CG150)",
        "topics": [
            "Headache",
            "Symptom assessment",
            "Referral recommendations",
            "Emergency warning signs (red flags)",
            "Primary care guidance",
        ],
        "url": "https://emed.ie/_docs/Neuro-NICE_CG150_Headache_2012.pdf",
        "filename": "NICE_CG150_Headache.pdf",
    },
    {
        "source": "NICE",
        "title": "Chest Pain of Recent Onset (CG95)",
        "topics": [
            "Chest pain",
            "Emergency warning signs (red flags)",
            "Symptom assessment",
            "Referral recommendations",
        ],
        "url": "https://www.nice.org.uk/guidance/cg95/resources/assessment-and-diagnosis-of-chest-pain-of-recent-onset-pdf-66141619866693",
        "filename": "NICE_CG95_Chest_Pain.pdf",
    },
    {
        "source": "NICE",
        "title": "Cough (Acute): Antimicrobial Prescribing (NG120)",
        "topics": [
            "Cough",
            "Primary care guidance",
            "Home-care advice",
            "Common infectious diseases",
        ],
        "url": "https://www.nice.org.uk/guidance/ng120/resources/cough-acute-antimicrobial-prescribing-pdf-66141652166341",
        "filename": "NICE_NG120_Cough_Acute.pdf",
    },
    {
        "source": "NICE",
        "title": "Acute Abdominal Pain in Pregnancy",
        "topics": [
            "Abdominal pain",
            "Pregnancy emergencies",
            "Maternal and child health",
            "Emergency warning signs (red flags)",
            "Referral recommendations",
        ],
        "url": "https://www.rcp.ac.uk/media/pnsglw10/acute-care-toolkit-15_act_pregnancy_nov19_0.pdf",
        "filename": "NICE_RCP_Pregnancy_Abdominal_Pain.pdf",
    },
    {
        "source": "NICE",
        "title": "Intrapartum Care for Women with Medical Conditions (NG121)",
        "topics": [
            "Pregnancy emergencies",
            "Maternal and child health",
            "Emergency warning signs (red flags)",
            "Referral recommendations",
        ],
        "url": "https://www.ncbi.nlm.nih.gov/books/NBK576723/bin/bm1.pdf",
        "filename": "NICE_NG121_Intrapartum_Care.pdf",
    },

    # ── AIIMS (All India Institute of Medical Sciences) ──────────────────
    {
        "source": "AIIMS",
        "title": "Emergency and Injury Care at District Hospitals (NITI/AIIMS Study)",
        "topics": [
            "Emergency warning signs (red flags)",
            "Symptom assessment",
            "Primary care guidance",
            "Referral recommendations",
            "Fever",
            "Chest pain",
            "Abdominal pain",
            "Difficulty breathing",
            "Stroke symptoms",
            "Seizures",
        ],
        "url": "https://www.niti.gov.in/sites/default/files/2023-02/AIIMS_STUDY_2_0.pdf",
        "filename": "AIIMS_NITI_Emergency_Care_Study.pdf",
    },

    # ── CDC (Centers for Disease Control and Prevention) ─────────────────
    {
        "source": "CDC",
        "title": "CDC Guidelines - Antimicrobial Use and Symptom Assessment",
        "topics": [
            "Common infectious diseases",
            "Fever",
            "Primary care guidance",
            "Home-care advice",
            "Symptom assessment",
        ],
        "url": "https://www.cdc.gov/infection-control/media/pdfs/Outpatient-Guide-508.pdf",
        "filename": "CDC_Outpatient_Infection_Prevention.pdf",
    },
    {
        "source": "CDC",
        "title": "CDC Core Infection Prevention and Control Practices",
        "topics": [
            "Common infectious diseases",
            "Home-care advice",
            "Primary care guidance",
        ],
        "url": "https://www.cdc.gov/infection-control/media/pdfs/guideline-environmental-h.pdf",
        "filename": "CDC_Environmental_Infection_Control.pdf",
    },

    # ── NCDC India (National Centre for Disease Control) ─────────────────
    {
        "source": "NCDC",
        "title": "National Treatment Guidelines for Antimicrobial Use in Infectious Diseases",
        "topics": [
            "Common infectious diseases",
            "Fever",
            "Cough",
            "Difficulty breathing",
            "Diarrhea",
            "Vomiting",
            "Primary care guidance",
            "Home-care advice",
        ],
        "url": "https://ncdc.mohfw.gov.in/uploads/resource/1769332642_File622.pdf",
        "filename": "NCDC_National_Treatment_Guidelines.pdf",
    },
]

# ─── Topic Categories ────────────────────────────────────────────────────────
ALL_TOPICS = [
    "Emergency warning signs (red flags)",
    "Symptom assessment",
    "Primary care guidance",
    "Referral recommendations",
    "Home-care advice",
    "Maternal and child health",
    "Common infectious diseases",
    "Fever",
    "Chest pain",
    "Abdominal pain",
    "Cough",
    "Difficulty breathing",
    "Diarrhea",
    "Vomiting",
    "Headache",
    "Stroke symptoms",
    "Seizures",
    "Pregnancy emergencies",
]

TOPIC_KEYWORDS = {
    "Emergency warning signs (red flags)": [
        "emergency", "red flag", "warning sign", "life-threatening",
        "critical", "urgent", "danger", "emergency department", "triage",
        "red flags", "escalation", "immediate", "critical care",
    ],
    "Symptom assessment": [
        "symptom", "assessment", "evaluation", "clinical signs",
        "history", "examination", "presentation", "complaint",
        "clinical assessment", "diagnostic",
    ],
    "Primary care guidance": [
        "primary care", "general practice", "community health",
        "outpatient", "clinic", "general practitioner", "HWC",
        "health centre", "first line", "initial management",
    ],
    "Referral recommendations": [
        "referral", "transfer", "specialist", "hospital",
        "secondary care", "tertiary care", "higher centre",
        "consultation", "escalation", "admission",
    ],
    "Home-care advice": [
        "home care", "self-care", "home management", "home remedy",
        "oral rehydration", "rest", "monitoring", "follow-up",
        "home treatment", "conservative management",
    ],
    "Maternal and child health": [
        "maternal", "pregnancy", "antenatal", "postnatal", "child",
        "paediatric", "neonatal", "newborn", "infant", "IMCI",
        "obstetric", "gynecological", "prenatal", "perinatal",
    ],
    "Common infectious diseases": [
        "infectious", "infection", "bacterial", "viral", "antimicrobial",
        "antibiotic", "epidemic", "outbreak", "sepsis", "dengue",
        "malaria", "typhoid", "cholera",
    ],
    "Fever": [
        "fever", "pyrexia", "hyperthermia", "temperature",
        "febrile", "febrile child", "fever management",
    ],
    "Chest pain": [
        "chest pain", "cardiac", "angina", "myocardial infarction",
        "heart attack", "cardiovascular", "cardiac pain",
    ],
    "Abdominal pain": [
        "abdominal pain", "acute abdomen", "abdomen", "belly pain",
        "epigastric", "appendicitis", "gastrointestinal",
    ],
    "Cough": [
        "cough", "respiratory tract", "bronchitis", "pneumonia",
        "respiratory infection", "cough management",
    ],
    "Difficulty breathing": [
        "breathing", "dyspnea", "shortness of breath", "respiratory distress",
        "tachypnea", "wheezing", "stridor", "asthma", "respiratory failure",
    ],
    "Diarrhea": [
        "diarrhea", "diarrhoea", "dysentery", "dehydration",
        "ORS", "oral rehydration", "gastroenteritis", "watery stool",
    ],
    "Vomiting": [
        "vomiting", "emesis", "nausea", "gastritis",
        "food poisoning", "enteric",
    ],
    "Headache": [
        "headache", "migraine", "tension headache", "intracranial",
        "meningitis", "encephalitis",
    ],
    "Stroke symptoms": [
        "stroke", "CVA", "cerebrovascular", "FAST", "hemiplegia",
        "paralysis", "aphasia", "ischaemic", "haemorrhagic",
        "transient ischaemic",
    ],
    "Seizures": [
        "seizure", "convulsion", "epilepsy", "status epilepticus",
        "febrile seizure", "tonic-clonic",
    ],
    "Pregnancy emergencies": [
        "pregnancy emergency", "eclampsia", "preeclampsia",
        "haemorrhage", "abortion", "ectopic", "ante partum",
        "post partum", "obstetric emergency", "labor",
    ],
}
