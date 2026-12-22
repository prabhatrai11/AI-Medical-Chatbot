"""Deterministic safety checks and emergency red-flag detection."""

import re

# Curated patterns for urgent medical emergencies and self-harm crises.
EMERGENCY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "chest_pain_or_heart",
        re.compile(
            r"\b(chest pain|crushing chest|pressure in (my )?chest|heart attack|pain radiating to (my )?(left )?arm)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "breathing_emergency",
        re.compile(
            r"\b(can'?t breathe|cannot breathe|struggling to breathe|severe shortness of breath|gasping for air|blue lips)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "stroke_signs",
        re.compile(
            r"\b(face drooping|slurred speech|sudden numbness|sudden weakness on one side|stroke symptoms)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "severe_bleeding_or_trauma",
        re.compile(
            r"\b(uncontrolled bleeding|won'?t stop bleeding|coughing up blood|severe head injury|passed out|unconscious)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "anaphylaxis_or_poisoning",
        re.compile(
            r"\b(anaphylaxis|throat closing|swollen tongue|overdose|swallowed poison|severe allergic reaction)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "self_harm_crisis",
        re.compile(
            r"\b(suicide|kill myself|end my life|self[- ]harm|want to die)\b",
            re.IGNORECASE,
        ),
    ),
)

DISCLAIMER_TEXT = (
    "This chatbot provides general health information for educational purposes only. "
    "It does not diagnose, prescribe, or replace a licensed healthcare professional."
)


def detect_emergency(text: str) -> str | None:
    """Return the matched emergency category key if text contains a red flag, else None."""
    if not text or not text.strip():
        return None
    for category, pattern in EMERGENCY_PATTERNS:
        if pattern.search(text):
            return category
    return None


def format_emergency_response(category: str, emergency_number: str = "112") -> str:
    """Build an immediate safety escalation message without waiting for the LLM."""
    if category == "self_harm_crisis":
        return (
            "**Immediate support needed**\n\n"
            "If you are in immediate danger or thinking about harming yourself, please call "
            f"**{emergency_number}** or reach out to a local crisis helpline right away.\n\n"
            "- Stay with a trusted friend, family member, or someone nearby if you can.\n"
            "- If you are in India, you can also contact **Tele-MANAS** at **14416** (or **1-800-891-4416**).\n"
            "- If you are elsewhere, contact your local emergency services or a crisis line in your country."
        )

    return (
        "**Possible medical emergency**\n\n"
        "The symptoms you described can be a sign of a serious or life-threatening condition. "
        f"Please call **{emergency_number}** (or your local emergency number) or go to the nearest "
        "emergency department right away.\n\n"
        "- Do not try to drive yourself if you feel dizzy, faint, or short of breath.\n"
        "- Stay with someone who can monitor you until help arrives."
    )
