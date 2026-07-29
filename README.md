# 🏥 Sanjeevani: Multilingual Health Triage System

## 📄 Problem Statement
In rural India (specifically targeting the Hindi and Telugu speaking populations in Uttar Pradesh and Telangana), patients often lack access to primary medical consultations and face severe language barriers when accessing digital health information. 

**Sanjeevani** is a GenAI-powered, multilingual assistant that conducts initial **health triaging** (not diagnosis) by analyzing user-reported symptoms in local dialects (e.g., Avadhi, Bundeli, and colloquial Telugu). It provides **evidence-based**, personalized guidance grounded in WHO and ICMR clinical protocols, recommending whether a patient needs immediate professional care, an urgent visit, or routine home monitoring.

### ⚠️ Safety & Compliance
- **Disclaimer**: Visible in all assessments. This tool is NOT for diagnosis.
- **Emergency Escalation**: Immediate recommendation to call 112/102 for red-flag symptoms.
- **Triage Logic**: Based on the WHO/ICMR traffic-light system (Red/Yellow/Green).
- **Audit Trail**: All assessments are logged for clinical compliance and review.

---

**Sanjeevani** utilizes a robust retrieval pipeline over WHO, CDC, ICMR, and NHM guidelines to ensure all recommendations are evidence-based.

---

## 🌟 Key Features

1. **Multimodal Input Processing**:
   - Supports plain text, **Real-time Microphone Voice Input**, audio files (Whisper), images (OCR), and PDF/structured reports.
   - Automatically detects languages and provides **Multilingual UI & Responses** (supports English, Hindi, Telugu, Tamil, Bengali, and more).
2. **Evidence-Based Triage Engine**:
   - Uses a traffic-light system (🟢 Routine, 🟡 Urgent, 🔴 Emergency).
   - Identifies emergency warning signs (red flags) like difficulty breathing, chest pain, or severe bleeding.
   - **Never diagnoses diseases or prescribes medication.**
3. **Dynamic LLM Integration**:
   - Supports multiple models via `.env` configuration (Google Gemma 4, OpenAI, Anthropic, HuggingFace).
   - Easily switch models without changing any code.
4. **Hybrid Evidence Retrieval**:
   - Combines BM25 (keyword matching) and Dense Embeddings (semantic search) for accurate medical evidence retrieval.
   - Extensible dataset: simply drop new PDFs/TXTs into the `dataset/` folder.
5. **Explainability Summary**:
   - Aggregates evidence sources and reasoning for every triage session.
   - Visualizes symptoms, emergency flags, evidence sources, and reasoning in the response.
6. **Professional Conversational UI**:
   - Built with Streamlit, featuring a clean chat interface.
   - Includes **Dark/Light mode** toggle and session management.

---

## 📁 Project Structure

```text
sanjeevani_triage/
├── .env                    # Configuration (HF_TOKEN, LLM Provider, Model selection)
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── app/                    # Core FastAPI Backend
│   ├── api/
│   │   └── main.py         # FastAPI routes (Triage, Upload, Search, Dataset)
│   ├── services/
│   │   ├── llm_service.py  # Dynamic LLM wrapper (Gemma, OpenAI, Anthropic)
│   │   ├── triage_engine.py# Traffic-light triage logic
│   │   ├── evidence_retriever.py # Hybrid search engine
│   │   ├── multimodal_processor.py # Text, Audio, Image, PDF processing
│   │   └── dataset_config.py       # Dataset metadata and topic mapping
├── frontend/
│   └── app.py              # Streamlit Conversational UI
└── dataset/                # Medical Guidelines Dataset
    ├── pdfs/               # Original WHO, ICMR, NHM PDFs
    └── txt/                # Extracted and chunked text files
```

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.10+ installed.

### 2. Installation
Install the required dependencies:
```bash
pip3 install -r requirements.txt
```
*Note: For audio/image processing, you may need to install system-level packages:*
```bash
# Ubuntu/Debian
sudo apt-get install -y tesseract-ocr ffmpeg
```

### 3. Configuration (`.env`)
The system is designed to be entirely configurable via the `.env` file.

**To use Gemma 4 (Default):**
```env
HF_TOKEN=hf_YOUR_HUGGING_FACE_TOKEN_HERE
LLM_PROVIDER=google
LLM_MODEL=gemma-3-27b-it
```

**To use Local Ollama (Offline Support):**
```env
LLM_PROVIDER=ollama
LLM_MODEL=gemma:2b  # or any model you have pulled in Ollama
```

**To switch to OpenAI (GPT-4o-mini):**
```env
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=sk-your-key-here
```

**To switch to Anthropic (Claude 3 Haiku):**
```env
LLM_PROVIDER=anthropic
LLM_MODEL=claude-3-haiku-20240307
ANTHROPIC_API_KEY=your-key-here
```

### 4. Running the Application

**Step 1: Start the FastAPI Backend**
```bash
cd sanjeevani_triage
uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload
```
*(The backend will automatically build the TF-IDF and Dense Embedding indexes on the first request. This may take 1-2 minutes.)*

**Step 2: Start the Streamlit UI**
Open a new terminal window:
```bash
cd sanjeevani_triage
streamlit run frontend/app.py --server.port 8501
```

Open your browser and navigate to `http://localhost:8501`.

---

## 💡 How to Integrate into Other Projects

Sanjeevani is designed as a decoupled microservice. You can integrate it into any web or mobile application by simply calling its REST API endpoints.

### API Endpoints

**1. Triage Assessment**
```bash
curl -X POST http://localhost:8000/api/triage \
  -H "Content-Type: application/json" \
  -d '{
    "text": "My chest hurts and I cannot breathe properly.",
    "age": "55",
    "session_id": "user_123"
  }'
```

**2. File Upload (Multimodal)**
```bash
curl -X POST http://localhost:8000/api/upload \
  -F "file=@/path/to/blood_report.pdf"
```

**3. Dynamic Dataset Extension**
To add new evidence to the system without restarting:
```bash
curl -X POST http://localhost:8000/api/dataset/upload \
  -F "file=@/path/to/new_guideline.pdf" \
  -F "source=NICE"
```

---

## 🧠 Triage Logic (Traffic Light System)

Sanjeevani strictly follows a **Triage** paradigm, not a **Diagnosis** paradigm.

| Level | Color | Indicators | Action |
| :--- | :--- | :--- | :--- |
| **Emergency** | 🔴 | Difficulty breathing, severe chest pain, unconsciousness, severe bleeding, stroke signs. | Call 112/911 immediately. Go to emergency department. Do not drive. |
| **Urgent** | 🟡 | Persistent fever (>3 days), worsening pain, severe dehydration, vulnerable patients (infants/elderly). | Contact healthcare provider today. Seek emergency care if it worsens. |
| **Routine** | 🟢 | Mild headache, tiredness, minor cuts, common cold symptoms. | Rest, hydrate, monitor symptoms for 24-48 hours. |

*Disclaimer: The system will always append a visible disclaimer stating it cannot diagnose diseases or prescribe medication.*

---

## Support & Guidance
**EdgeProc** website: https://edgeproc.ai/

