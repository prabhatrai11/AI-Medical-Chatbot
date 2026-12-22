"""Environment-driven configuration for AI-Medical-Chatbot."""

from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2").strip()
    hf_model_id: str = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct").strip()
    hf_max_new_tokens: int = int(os.getenv("HF_MAX_NEW_TOKENS", "512"))
    emergency_number: str = os.getenv("EMERGENCY_NUMBER", "112").strip()
    max_history_turns: int = int(os.getenv("MAX_HISTORY_TURNS", "8"))
    gradio_server_name: str = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1").strip()
    gradio_server_port: int = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    gradio_share: bool = _as_bool(os.getenv("GRADIO_SHARE"), False)


def get_settings() -> Settings:
    return Settings()
