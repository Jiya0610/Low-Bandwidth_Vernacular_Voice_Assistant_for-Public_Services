# Local AI Models Directory (`backend/models/`)

Place or cache local speech models here for **offline, low-bandwidth** execution.

## 1. Speech-to-Text (STT)

### Preferred: AI4Bharat IndicConformer (Local Offline)
- Model ID: `ai4bharat/indic-conformer-600m-multilingual`
- Supports: **Marathi (`mr`)**, **Hindi (`hi`)**, **English (`en`)**, plus 19 other Indian languages.
- Download into `backend/models/indicconformer/` (or HuggingFace cache):
  ```powershell
  pip install torch torchaudio transformers
  python -c "from transformers import AutoModel; m = AutoModel.from_pretrained('ai4bharat/indic-conformer-600m-multilingual', trust_remote_code=True); m.save_pretrained('backend/models/indicconformer')"
  ```
  *(Note: If the HuggingFace repo requires access approval, log in first with `huggingface-cli login`.)*

### Secondary Local Offline Fallback: `faster-whisper`
- Automatically caches quantized `int8` Whisper models into `backend/models/whisper/`.
- Supports Marathi, Hindi, and English offline on CPU.

## 2. Text-to-Speech (TTS)

### Preferred: AI4Bharat Indic-TTS / Indic-Parler-TTS (Local Offline)
- Model ID: `ai4bharat/indic-parler-tts`
- Place downloaded weights in `backend/models/indic_tts/` or allow HuggingFace cache.
- If local Indic-TTS is not present, the backend uses:
  1. **Windows SAPI5 (`pyttsx3`)** offline (for languages with an installed Windows voice pack), and
  2. **gTTS** (explicitly marked as **Online Fallback**) when internet is available, caching generated audio in `backend/cache/tts/` for offline replay.
