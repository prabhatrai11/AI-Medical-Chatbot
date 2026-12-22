"""LLM backend abstraction supporting Ollama and Hugging Face local pipelines."""

from typing import Iterator
import json
import requests

from src.config import Settings


class LLMBackendError(RuntimeError):
    """Raised when the configured local model backend cannot generate a reply."""


class MedicalChatBackend:
    """Unified interface for generating responses from local/open-source models."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._hf_pipeline = None

    def generate(self, messages: list[dict[str, str]]) -> str:
        """Return a complete assistant response."""
        chunks = list(self.stream(messages))
        return "".join(chunks).strip()

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Yield response chunks for Gradio streaming UI."""
        provider = self.settings.llm_provider
        if provider == "ollama":
            yield from self._stream_ollama(messages)
        elif provider == "huggingface":
            yield self._generate_huggingface(messages)
        else:
            raise LLMBackendError(
                f"Unsupported LLM_PROVIDER='{provider}'. Choose 'ollama' or 'huggingface'."
            )

    def _stream_ollama(self, messages: list[dict[str, str]]) -> Iterator[str]:
        url = f"{self.settings.ollama_base_url}/api/chat"
        payload = {
            "model": self.settings.ollama_model,
            "messages": messages,
            "stream": True,
        }
        try:
            with requests.post(url, json=payload, stream=True, timeout=120) as resp:
                if resp.status_code != 200:
                    raise LLMBackendError(
                        f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}"
                    )
                for line in resp.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    data = json.loads(line)
                    chunk = data.get("message", {}).get("content", "")
                    if chunk:
                        yield chunk
        except requests.ConnectionError as exc:
            raise LLMBackendError(
                f"Could not connect to Ollama at {self.settings.ollama_base_url}. "
                f"Start Ollama and pull your model first: `ollama pull {self.settings.ollama_model}`"
            ) from exc
        except requests.RequestException as exc:
            raise LLMBackendError(f"Ollama request failed: {exc}") from exc

    def _load_hf_pipeline(self):
        if self._hf_pipeline is not None:
            return self._hf_pipeline
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise LLMBackendError(
                "Hugging Face dependencies are not installed. "
                "Install them with: `pip install transformers torch accelerate`"
            ) from exc

        self._hf_pipeline = pipeline(
            "text-generation",
            model=self.settings.hf_model_id,
            device_map="auto",
        )
        return self._hf_pipeline

    def _generate_huggingface(self, messages: list[dict[str, str]]) -> str:
        pipe = self._load_hf_pipeline()
        output = pipe(
            messages,
            max_new_tokens=self.settings.hf_max_new_tokens,
            do_sample=True,
            temperature=0.3,
        )
        generated = output[0]["generated_text"]
        if isinstance(generated, list) and generated:
            last = generated[-1]
            if isinstance(last, dict):
                return str(last.get("content", "")).strip()
        return str(generated).strip()
