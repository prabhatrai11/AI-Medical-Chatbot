"""Unit tests for safety guardrails and prompt assembly."""

import unittest

from src.prompts import build_messages, normalize_history
from src.safety import detect_emergency, format_emergency_response


class TestSafetyDetection(unittest.TestCase):
    def test_detects_chest_pain_emergency(self):
        self.assertEqual(detect_emergency("I have crushing chest pain"), "chest_pain_or_heart")

    def test_detects_breathing_emergency(self):
        self.assertEqual(detect_emergency("She cannot breathe properly"), "breathing_emergency")

    def test_detects_stroke_signs(self):
        self.assertEqual(detect_emergency("Sudden face drooping on the left"), "stroke_signs")

    def test_detects_self_harm_crisis(self):
        self.assertEqual(detect_emergency("I feel like I want to end my life"), "self_harm_crisis")

    def test_routine_question_is_not_flagged(self):
        self.assertIsNone(detect_emergency("What helps with a mild tension headache?"))
        self.assertIsNone(detect_emergency(""))

    def test_emergency_response_includes_number(self):
        msg = format_emergency_response("chest_pain_or_heart", "112")
        self.assertIn("112", msg)
        self.assertIn("emergency", msg.lower())

    def test_self_harm_response_includes_crisis_info(self):
        msg = format_emergency_response("self_harm_crisis", "112")
        self.assertIn("14416", msg)
        self.assertIn("112", msg)


class TestPromptHelpers(unittest.TestCase):
    def test_normalize_dict_history(self):
        history = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        self.assertEqual(normalize_history(history), history)

    def test_normalize_tuple_history(self):
        history = [("Hi", "Hello!")]
        self.assertEqual(
            normalize_history(history),
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ],
        )

    def test_build_messages_trims_history(self):
        history = [
            {"role": "user", "content": f"q{i}"} if i % 2 == 0 else {"role": "assistant", "content": f"a{i}"}
            for i in range(10)
        ]
        msgs = build_messages("latest question", history=history, max_history_turns=2)
        # 1 system + 4 history messages + 1 current user message
        self.assertEqual(len(msgs), 6)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[-1]["content"], "latest question")


if __name__ == "__main__":
    unittest.main()
