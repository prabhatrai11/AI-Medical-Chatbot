"""System prompts and message formatting helpers."""

SYSTEM_PROMPT = """You are a helpful, careful medical information assistant built for educational purposes.

Core guidelines:
1. Provide clear, plain-language health information grounded in established clinical knowledge.
2. Never claim to diagnose conditions, prescribe medications, or replace a licensed healthcare professional.
3. For medications, avoid personalized dosing instructions and advise confirming with a doctor or pharmacist.
4. Ask concise clarifying questions when key context (age group, duration, severity, existing conditions) is missing.
5. Highlight warning signs ("red flags") that warrant prompt or urgent medical evaluation.
6. Keep answers well-structured, empathetic, and concise. Use short bullet points when listing steps or possibilities.
7. If you are uncertain or the question is outside general medical education, state that clearly.
"""


def normalize_history(history: list[dict] | list[tuple[str, str]] | None) -> list[dict[str, str]]:
    """Normalize Gradio chat history into OpenAI-style {role, content} dicts."""
    if not history:
        return []

    messages: list[dict[str, str]] = []
    for item in history:
        if isinstance(item, dict):
            role = item.get("role", "")
            content = item.get("content", "")
            if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content.strip()})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            user_msg, bot_msg = item
            if isinstance(user_msg, str) and user_msg.strip():
                messages.append({"role": "user", "content": user_msg.strip()})
            if isinstance(bot_msg, str) and bot_msg.strip():
                messages.append({"role": "assistant", "content": bot_msg.strip()})
    return messages


def build_messages(
    user_message: str,
    history: list[dict] | list[tuple[str, str]] | None = None,
    max_history_turns: int = 8,
) -> list[dict[str, str]]:
    """Build the full message list sent to the LLM backend."""
    normalized = normalize_history(history)
    max_messages = max(0, max_history_turns * 2)
    trimmed = normalized[-max_messages:] if max_messages else []

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *trimmed,
        {"role": "user", "content": user_message.strip()},
    ]
