# Low-Bandwidth Vernacular Voice Assistant for Public Services

**Objective 1: Multilingual Voice Interaction**

A modular, offline-first voice assistant designed for rural citizens to interact using speech in **Marathi (`mr`)**, **Hindi (`hi`)**, and **English (`en`)** without typing. Built with **React.js + Bootstrap 5** on the frontend and **Python + Flask** on the backend.

---

## Project Structure

```text
frontend/
  index.html
  package.json
  vite.config.js
  src/
    components/
      AudioPlayer.jsx
      ConversationPanel.jsx
      LanguageSelector.jsx
      MicrophoneButton.jsx
    i18n/
      uiStrings.js
    styles/
      app.css
    App.jsx
    main.jsx

backend/
  app.py
  requirements.txt
  routes/
    voice_routes.py
  modules/
    speech_to_text.py
    text_to_speech.py
    language_processor.py
    conversation_manager.py
  utils/
    audio_processing.py
  models/
    README.md
  tests/
    test_voice_assistant.py
```

---

## Offline & Low-Bandwidth Design

- **Audio Preprocessing (`backend/utils/audio_processing.py`)**: Converts browser WebM/OGG/MP4/WAV audio to 16 kHz mono 16-bit PCM WAV using `ffmpeg` (or bundled `imageio-ffmpeg`), validates duration and RMS energy, and detects silence/background-noise-only clips before running STT.
- **Speech-to-Text (`backend/modules/speech_to_text.py`)**:
  1. **Primary Local Offline**: **AI4Bharat IndicConformer** (`ai4bharat/indic-conformer-600m-multilingual`)
  2. **Secondary Local Offline Fallback**: `faster-whisper` (quantized `int8` CPU multilingual model with VAD noise filtering)
  3. **Online Fallback** *(explicitly labeled in UI & `/api/health`)*: Google Web Speech API via `SpeechRecognition`
- **Language Processing (`backend/modules/language_processor.py`)**: Preserves original Devanagari (Marathi/Hindi) and Latin (English) text without translating to English. Includes `register_service_handler(...)` for plugging in Objective 2 (NLP/Intent Recognition) and Objective 3 (Public Service Modules).
- **Text-to-Speech (`backend/modules/text_to_speech.py`)**:
  1. **Disk Cache (`backend/cache/tts/`)**: Caches synthesized welcome messages and frequent replies locally so repeated playback uses zero bandwidth.
  2. **Primary Local Offline**: **AI4Bharat Indic-TTS / Indic-Parler-TTS** (`ai4bharat/indic-parler-tts`)
  3. **Local OS Fallback**: `pyttsx3` (Windows SAPI5, used only when a voice for the target language is installed)
  4. **Online Fallback** *(explicitly labeled)*: `gTTS`
- **Honest Status Reporting**: The UI and `/api/health` never claim full offline mode unless **both** STT and TTS are running locally offline for all supported languages.

---

## Windows Installation & Execution Commands

### 1. Backend Setup (Python + Flask)

Open PowerShell in the project root:

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Optional — for local offline AI4Bharat models, see [backend/models/README.md](backend/models/README.md).)*

Start the Flask server from the project root:

```powershell
python -m backend.app
```

The backend runs at `http://127.0.0.1:5000` (health check: `http://127.0.0.1:5000/api/health`).

### 2. Frontend Setup (React + Vite + Bootstrap)

Open a second PowerShell terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in Chrome or Edge and allow microphone access when prompted.

---

## Running Automated Tests

From the project root:

```powershell
python -m pytest backend/tests/ -v
```

---

## Objective 2: Speech Recognition & Natural Language Processing

Objective 2 extends Objective 1 via modular NLP components without replacing or duplicating existing STT/TTS/audio pipelines:

- **Multilingual Intent Dataset**: [backend/datasets/intent_dataset.csv](backend/datasets/intent_dataset.csv) (168 Marathi, Hindi, and English examples across 9 intents: `greeting`, `scheme_information`, `eligibility_check`, `required_documents`, `application_process`, `agricultural_information`, `help`, `goodbye`, `unknown`).
- **Training & Evaluation**: [backend/training/train_intent_model.py](backend/training/train_intent_model.py) trains a word (1, 2) + character-wb (2, 5) TF-IDF + Logistic Regression classifier and saves `tfidf_vectorizer.pkl`, `intent_classifier.pkl`, and `intent_eval_metrics.json` in `backend/models/`.
  ```powershell
  python -m backend.training.train_intent_model
  ```
- **Modular NLP Pipeline**:
  - [backend/modules/intent_classifier.py](backend/modules/intent_classifier.py) — predicts intent + confidence score, classifying low-confidence inputs as `unknown`.
  - [backend/modules/entity_extractor.py](backend/modules/entity_extractor.py) — extracts candidate `scheme_names`, `crop_names`, `document_names`, `village_names`, and `agricultural_terms` (all marked `confirmed: false` for Objective 3 safety).
  - [backend/modules/response_manager.py](backend/modules/response_manager.py) — generates concise, localized responses in Marathi, Hindi, and English.
  - [backend/modules/nlp_processor.py](backend/modules/nlp_processor.py) — orchestrates normalization, intent classification, entity extraction, and response generation, plugging into Objective 1 via `LanguageProcessor.register_service_handler(...)`.
  - [backend/routes/nlp_routes.py](backend/routes/nlp_routes.py) — exposes `POST /api/nlp/analyze` and `GET /api/nlp/intents`.

---

## Objective 3: Automated Government Form Filling

Objective 3 adds voice-guided government scheme application drafting while preserving Objectives 1 and 2:

- **Schemes & Templates**:
  - [backend/datasets/scheme_forms/schemes.json](backend/datasets/scheme_forms/schemes.json) (PM-KISAN, PM Fasal Bima Yojana, PM-KUSUM)
  - [backend/templates/application_templates/pm_kisan_demo.json](backend/templates/application_templates/pm_kisan_demo.json) (PM-KISAN **demonstration draft** template)
- **PostgreSQL Database Integration**:
  - Schema migration: [backend/migrations/001_objective3_schema.sql](backend/migrations/001_objective3_schema.sql) (`schemes`, `applications`, `application_fields`, `application_questions`)
  - SQLAlchemy ORM & seeder: [backend/modules/database.py](backend/modules/database.py)
  - Set `DATABASE_URL` in `.env` (never hardcode passwords):
    ```powershell
    $env:DATABASE_URL="postgresql+psycopg://USER:PASSWORD@localhost:5432/vernacular_voice_assistant"
    ```
    *(If `DATABASE_URL` is unset, it falls back to local SQLite at `backend/cache/local_applications.db` for offline testing.)*
- **Form Filling, Validation & PDF Modules**:
  - [backend/modules/scheme_manager.py](backend/modules/scheme_manager.py)
  - [backend/modules/form_field_mapper.py](backend/modules/form_field_mapper.py)
  - [backend/modules/form_validator.py](backend/modules/form_validator.py)
  - [backend/modules/form_manager.py](backend/modules/form_manager.py)
  - [backend/modules/application_manager.py](backend/modules/application_manager.py)
  - [backend/modules/pdf_generator.py](backend/modules/pdf_generator.py) (ReportLab **DRAFT** PDF saved in `backend/generated_forms/`)
- **REST API Endpoints** ([scheme_routes.py](backend/routes/scheme_routes.py), [application_routes.py](backend/routes/application_routes.py)):
  - `GET /api/schemes`, `GET /api/schemes/<scheme_id>`
  - `POST /api/applications/start`, `GET /api/applications`, `GET /api/applications/<id>`
  - `POST /api/applications/<id>/answer`, `PUT /api/applications/<id>/fields/<field_name>`
  - `POST /api/applications/<id>/review`, `POST /api/applications/<id>/save-draft`, `GET /api/applications/<id>/pdf`

---

## Manual Voice Testing Checklist

Test the live application across:
1. **Marathi speech**: e.g. *"नमस्कार"*, *"कसे आहात"*, *"मदत हवी आहे"*, *"धन्यवाद"*
2. **Hindi speech**: e.g. *"नमस्ते"*, *"कैसे हैं"*, *"मदद चाहिए"*, *"धन्यवाद"*
3. **English speech**: e.g. *"Hello"*, *"Help"*, *"Thank you"*
4. **Speaking speeds**: Slow vs normal vs fast speech
5. **Background noise & unclear pronunciation**: Verify retry prompt and audio validation feedback without crashing
6. **Language switching**: Switch between Marathi, Hindi, and English and verify localized welcome message + `<audio>` playback
