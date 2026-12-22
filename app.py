"""Gradio web interface entrypoint for AI-Medical-Chatbot."""

from typing import Iterator
import gradio as gr

from src.config import get_settings
from src.llm import LLMBackendError, MedicalChatBackend
from src.prompts import build_messages
from src.safety import (
    DISCLAIMER_TEXT,
    detect_emergency,
    format_emergency_response,
)

settings = get_settings()
backend = MedicalChatBackend(settings)


def respond(message: str, history: list[dict]) -> Iterator[str]:
    """Handle one chat turn with pre-LLM safety screening and streaming replies."""
    text = (message or "").strip()
    if not text:
        yield "Please enter a health question or describe your symptoms."
        return

    emergency_category = detect_emergency(text)
    if emergency_category:
        yield format_emergency_response(emergency_category, settings.emergency_number)
        return

    messages = build_messages(
        user_message=text,
        history=history,
        max_history_turns=settings.max_history_turns,
    )

    partial = ""
    try:
        for chunk in backend.stream(messages):
            partial += chunk
            yield partial
    except LLMBackendError as exc:
        yield f"**Backend error:** {exc}"
    except Exception as exc:
        yield f"**Unexpected error:** {exc}"


def build_demo() -> gr.Blocks:
    active_model = (
        settings.ollama_model
        if settings.llm_provider == "ollama"
        else settings.hf_model_id
    )

    with gr.Blocks(title="AI Medical Chatbot") as demo:
        gr.Markdown(
            f"# AI Medical Chatbot\n"
            f"> **Educational use only:** {DISCLAIMER_TEXT}\n\n"
            f"Running on **`{settings.llm_provider}`** (`{active_model}`)"
        )

        gr.ChatInterface(
            fn=respond,
            examples=[
                "What are common symptoms and home care tips for a mild viral fever?",
                "How can I tell the difference between a cold and seasonal allergies?",
                "What questions should I ask my doctor about high blood pressure?",
                "When should a sore throat be checked by a doctor?",
            ],
            cache_examples=False,
        )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(
        server_name=settings.gradio_server_name,
        server_port=settings.gradio_server_port,
        share=settings.gradio_share,
    )
