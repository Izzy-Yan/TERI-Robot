"""Hardware-free checks for TERI's Groq conversation fallback."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


def load_commands():
    modules = {name: types.ModuleType(name) for name in
               ("tts_module", "audio_module", "temporal_memory", "motor_control",
                "sleep_mode", "place_recognition")}
    modules["tts_module"].speak = Mock()
    modules["audio_module"].recognize_command = Mock()
    memory = modules["temporal_memory"]
    memory.temporal_memory = Mock()
    memory.EventType = Mock()
    memory.Priority = Mock()
    for name in ("move_forward", "move_backward", "turn_left", "turn_right"):
        setattr(modules["motor_control"], name, Mock())
    modules["sleep_mode"].sleep_mode = Mock()
    modules["place_recognition"].place_recognizer = Mock()
    spec = importlib.util.spec_from_file_location("teri_commands_test", ROOT / "TERI/commands.py")
    commands = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(commands)
    return commands


def groq_stub():
    sdk = types.ModuleType("groq")
    sdk.RateLimitError = type("RateLimitError", (Exception,), {})
    sdk.APIConnectionError = type("APIConnectionError", (Exception,), {})
    sdk.Groq = Mock()
    return sdk


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.commands = load_commands()
        self.handler = self.commands.CommandHandler()
        self.sdk = groq_stub()
        self.secret = "synthetic-test-value"

    def test_success_uses_default_model_and_teris_personality(self):
        response = types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content="  Hello, friend!  "))])
        client = self.sdk.Groq.return_value
        client.chat.completions.create.return_value = response
        with patch.dict(os.environ, {"GROQ_API_KEY": self.secret}, clear=True), \
                patch.dict(sys.modules, {"groq": self.sdk}):
            result = self.handler.groq_ai_response("Tell me about the moon")
        self.assertEqual(result, "Hello, friend!")
        self.sdk.Groq.assert_called_once_with(api_key=self.secret, timeout=15.0, max_retries=0)
        client.close.assert_called_once()
        args = client.chat.completions.create.call_args.kwargs
        self.assertEqual(args["model"], "openai/gpt-oss-20b")
        self.assertEqual(args["reasoning_format"], "hidden")
        self.assertEqual(args["reasoning_effort"], "low")
        self.assertIn("friendly AI assistant robot", args["messages"][0]["content"])
        self.assertIn("Tell me about the moon", args["messages"][1]["content"])

    def test_configurable_model(self):
        self.sdk.Groq.return_value.chat.completions.create.return_value = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="Hello!"))])
        with patch.dict(os.environ, {"GROQ_API_KEY": self.secret, "TERI_GROQ_MODEL": "custom/model"}, clear=True), \
                patch.dict(sys.modules, {"groq": self.sdk}):
            self.handler.groq_ai_response("Hi")
        kwargs = self.sdk.Groq.return_value.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["model"], "custom/model")

    def test_reasoning_markup_is_not_spoken(self):
        self.sdk.Groq.return_value.chat.completions.create.return_value = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(
                content="<think>private details</think> A friendly answer."))])
        with patch.dict(os.environ, {"GROQ_API_KEY": self.secret}, clear=True), \
                patch.dict(sys.modules, {"groq": self.sdk}):
            self.assertEqual(self.handler.groq_ai_response("Hello"), "A friendly answer.")

    def test_missing_key_does_not_create_client(self):
        with patch.dict(os.environ, {}, clear=True), patch.dict(sys.modules, {"groq": self.sdk}):
            result = self.handler.groq_ai_response("Hello")
        self.assertIn("isn't configured", result)
        self.sdk.Groq.assert_not_called()

    def test_provider_errors_are_safe_and_distinguishable(self):
        for error_type, expected in ((self.sdk.RateLimitError, "limit"),
                                     (self.sdk.APIConnectionError, "reach"),
                                     (RuntimeError, "trouble")):
            with self.subTest(error=error_type):
                self.sdk.Groq.return_value.chat.completions.create.side_effect = error_type(self.secret)
                output, errors = io.StringIO(), io.StringIO()
                with patch.dict(os.environ, {"GROQ_API_KEY": self.secret}, clear=True), \
                        patch.dict(sys.modules, {"groq": self.sdk}), \
                        contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                    result = self.handler.groq_ai_response("Hello")
                self.assertIn(expected, result)
                self.assertNotIn(self.secret, result + output.getvalue() + errors.getvalue())

    def test_empty_response_and_missing_sdk(self):
        self.sdk.Groq.return_value.chat.completions.create.return_value = types.SimpleNamespace(choices=[])
        with patch.dict(os.environ, {"GROQ_API_KEY": self.secret}, clear=True), \
                patch.dict(sys.modules, {"groq": self.sdk}):
            self.assertIn("trouble", self.handler.groq_ai_response("Hello"))
        with patch.dict(os.environ, {"GROQ_API_KEY": self.secret}, clear=True), \
                patch.dict(sys.modules, {"groq": None}):
            self.assertIn("isn't available", self.handler.groq_ai_response("Hello"))

    def test_built_in_commands_precede_groq_and_fallback_is_spoken(self):
        handlers = ("handle_face_recognition", "handle_place_recognition", "handle_sleep_commands",
                    "handle_temporal_commands", "handle_movement_commands", "handle_volume_control")
        for name in handlers:
            setattr(self.handler, name, Mock(return_value=False))
        self.handler.groq_ai_response = Mock(return_value="A helpful response.")
        with contextlib.redirect_stdout(io.StringIO()):
            self.handler.handle_command("hello", None)
            self.handler.groq_ai_response.assert_not_called()
            self.handler.handle_command("explain the moon", None)
        self.handler.groq_ai_response.assert_called_once_with("explain the moon")
        self.commands.speak.assert_any_call("A helpful response.")


if __name__ == "__main__":
    unittest.main()
