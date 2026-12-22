# AI Medical Chatbot

An open-source, locally runnable **medical information chatbot** built with **Python**, **Gradio**, and local/open-source LLMs (**Ollama** or **Hugging Face Transformers**).

> **Medical Disclaimer:** This project is for **educational and informational purposes only**. It does not diagnose conditions, prescribe treatments, or replace professional medical advice. Always consult a qualified healthcare provider for personal medical decisions. In an emergency, call your local emergency number (e.g., **112** in India/EU, **911** in the US/Canada, **999** in the UK).

## Features

- **Chat-focused Gradio UI** with streaming responses and starter example prompts.
- **Pre-LLM emergency red-flag screening** (`src/safety.py`) that intercepts urgent symptom phrases (chest pain, breathing difficulty, stroke signs, severe bleeding, anaphylaxis/poisoning, self-harm crisis) and returns immediate emergency guidance instead of waiting on model generation.
- **Swappable local backends** (`src/llm.py`):
  - **Ollama** (default) — simple local serving with streaming support.
  - **Hugging Face Transformers** — direct local pipeline execution.
- **Environment-driven configuration** via `.env` (`src/config.py`).
- **Unit tests** for safety detection and conversation-history trimming (`tests/test_safety.py`).

## Project Structure

```text
AI-Medical-Chatbot/
├── app.py                # Gradio UI entrypoint
├── requirements.txt      # Dependencies (optional HF deps commented)
├── .env.example          # Environment configuration template
├── .gitignore
├── LICENSE
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py         # Settings loaded from environment
│   ├── llm.py            # Ollama & Hugging Face backends
│   ├── prompts.py        # System prompt & history builder
│   └── safety.py         # Red-flag detector & escalation messages
└── tests/
    └── test_safety.py    # Unit tests
```

## Quick Start

### 1. Clone and install dependencies

```bash
git clone https://github.com/prabhatrai11/AI-Medical-Chatbot.git
cd AI-Medical-Chatbot

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env
```

### 2. Option A: Run with Ollama (recommended)

1. Install Ollama from [ollama.com](https://ollama.com).
2. Pull a local model (default is `llama3.2`):

```bash
ollama pull llama3.2
```

3. Start the app:

```bash
python app.py
```

Open `http://127.0.0.1:7860` in your browser.

### 3. Option B: Run with Hugging Face Transformers

1. Uncomment `transformers`, `torch`, and `accelerate` in `requirements.txt` and install them:

```bash
pip install transformers torch accelerate
```

2. Update `.env`:

```env
LLM_PROVIDER=huggingface
HF_MODEL_ID=Qwen/Qwen2.5-3B-Instruct
```

3. Start the app:

```bash
python app.py
```

> Note: Larger models require more RAM/VRAM. For CPU-only machines, prefer a small quantized model via Ollama.

## Configuration

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `ollama` | Backend provider (`ollama` or `huggingface`) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama API base URL |
| `OLLAMA_MODEL` | `llama3.2` | Model tag pulled in Ollama |
| `HF_MODEL_ID` | `Qwen/Qwen2.5-3B-Instruct` | Hugging Face model ID when using `huggingface` |
| `HF_MAX_NEW_TOKENS` | `512` | Max tokens generated per HF reply |
| `EMERGENCY_NUMBER` | `112` | Local emergency number shown in red-flag alerts |
| `MAX_HISTORY_TURNS` | `8` | Conversation turns retained in model context |
| `GRADIO_SERVER_NAME` | `127.0.0.1` | Host interface for Gradio |
| `GRADIO_SERVER_PORT` | `7860` | Port for Gradio |
| `GRADIO_SHARE` | `false` | Whether to create a public Gradio share link |

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Roadmap Ideas

- Add Retrieval-Augmented Generation (RAG) over trusted medical guidelines (e.g., WHO, CDC, NHS PDFs) using FAISS or Chroma.
- Expand red-flag keyword/intent coverage and add multilingual symptom support.
- Add structured symptom intake and downloadable visit-prep summaries.
- Add Docker / Compose setup for one-command deployment with Ollama.

## License

Licensed under the [MIT License](LICENSE).
