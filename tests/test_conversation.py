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
sys.path.insert(0, str(ROOT / "TERI"))
from conversation_response import ConversationReply, parse_conversation_reply
from conversation_session import run_session
import threading


def load_commands():
    modules = {name: types.ModuleType(name) for name in
               ("tts_module", "audio_module", "temporal_memory", "motor_control",
                "sleep_mode", "place_recognition")}
    modules["tts_module"].speak = Mock()
    modules["audio_module"].recognize_command = Mock()
    modules["audio_module"].listen_for_turn = Mock()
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
        self.assertEqual(result, ConversationReply("Hello, friend!"))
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
            self.assertEqual(self.handler.groq_ai_response("Hello").text, "A friendly answer.")

    def test_missing_key_does_not_create_client(self):
        with patch.dict(os.environ, {}, clear=True), patch.dict(sys.modules, {"groq": self.sdk}):
            result = self.handler.groq_ai_response("Hello")
        self.assertIn("isn't configured", result.text)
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
                self.assertIn(expected, result.text)
                self.assertNotIn(self.secret, result.text + output.getvalue() + errors.getvalue())

    def test_empty_response_and_missing_sdk(self):
        self.sdk.Groq.return_value.chat.completions.create.return_value = types.SimpleNamespace(choices=[])
        with patch.dict(os.environ, {"GROQ_API_KEY": self.secret}, clear=True), \
                patch.dict(sys.modules, {"groq": self.sdk}):
            self.assertIn("trouble", self.handler.groq_ai_response("Hello").text)
        with patch.dict(os.environ, {"GROQ_API_KEY": self.secret}, clear=True), \
                patch.dict(sys.modules, {"groq": None}):
            self.assertIn("isn't available", self.handler.groq_ai_response("Hello").text)

    def test_structured_reply_and_invalid_labels(self):
        self.assertEqual(parse_conversation_reply('{"response":"Hello!","expression":"smirk", "tone":"playful", "gesture":"eye-roll"}', 'Tell me a joke'),
                         ConversationReply('Hello!', 'smirking', 'eye-roll'))
        for label in ('"unknown"', 'null', '42', '[]'):
            response = parse_conversation_reply('{"response":"Hi", "expression":' + label + '}')
            self.assertEqual(response, ConversationReply('Hi'))
        self.assertEqual(parse_conversation_reply('{"response":"Hi"}'), ConversationReply('Hi'))
        self.assertEqual(parse_conversation_reply('```json\n{"response":"Hi", "expression":"happy"}\n```'),
                         ConversationReply('Hi', 'happy'))

    def test_malformed_output_never_speaks_metadata(self):
        bad = ('{"response": "Hello", "expression": "happy"',
               '{"response": 7, "expression":"happy"}',
               '{"response": "expression: happy"}',
               'expression: happy\nresponse: Hello',
               '["Hello", "happy"]', '```json\n{"response":',
               '{"response":"Hi [happy]", "expression":"happy"}', 'Hi [happy]')
        for text in bad:
            with self.subTest(text=text):
                reply = parse_conversation_reply(text)
                self.assertEqual(reply.expression, 'neutral')
                self.assertIsNone(reply.gesture)
                self.assertNotIn('happy', reply.text)
                self.assertNotIn('expression', reply.text)

    def test_invalid_expression_cannot_trigger_a_gesture(self):
        payload = '{"response":"Hello", "expression":"bogus", "tone":"playful", "gesture":"eye-roll"}'
        self.assertEqual(parse_conversation_reply(payload), ConversationReply('Hello'))

    def test_markdown_is_removed_from_spoken_response(self):
        self.assertEqual(parse_conversation_reply('{"response":"**Hello** there!", "expression":"happy"}'),
                         ConversationReply('Hello there!', 'happy'))

    def test_serious_context_suppresses_sassy_gesture_and_expression(self):
        payload = '{"response":"I am sorry to hear that.","expression":"smirk","tone":"playful","gesture":"eye-roll"}'
        self.assertEqual(parse_conversation_reply(payload, 'My friend died'),
                         ConversationReply('I am sorry to hear that.'))
        payload = '{"response":"That sounds hard.","expression":"happy","tone":"serious","gesture":"eye-roll"}'
        self.assertEqual(parse_conversation_reply(payload, 'Something happened'),
                         ConversationReply('That sounds hard.'))

    def test_groq_structured_response_is_parsed(self):
        self.sdk.Groq.return_value.chat.completions.create.return_value = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(
                content='{"response":"What a neat idea!","expression":"curious","tone":"playful","gesture":"none"}'))])
        with patch.dict(os.environ, {"GROQ_API_KEY": self.secret}, clear=True), \
                patch.dict(sys.modules, {"groq": self.sdk}):
            result = self.handler.groq_ai_response('Tell me about the moon')
        self.assertEqual(result, ConversationReply('What a neat idea!', 'curious'))

    def test_groq_receives_recent_bounded_history_in_order(self):
        self.sdk.Groq.return_value.chat.completions.create.return_value = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='A good question.'))])
        history = [(f'question {i}' + 'x' * 1500, f'answer {i}') for i in range(6)]
        with patch.dict(os.environ, {"GROQ_API_KEY": self.secret}, clear=True), \
                patch.dict(sys.modules, {"groq": self.sdk}):
            self.handler.groq_ai_response('Tell me more', history=history)
        messages = self.sdk.Groq.return_value.chat.completions.create.call_args.kwargs['messages']
        self.assertEqual(len(messages), 8)
        self.assertTrue(messages[1]['content'].startswith('question 3'))
        self.assertEqual(len(messages[1]['content']), 1200)
        self.assertEqual(messages[-2], {'role': 'assistant', 'content': 'answer 5'})
        self.assertEqual(messages[-1], {'role': 'user', 'content': 'Tell me more'})
        self.assertIn('longer story', messages[0]['content'])

    def test_thinking_covers_provider_wait_but_not_speech_or_builtins(self):
        for name in ('handle_face_recognition', 'handle_place_recognition', 'handle_sleep_commands',
                     'handle_temporal_commands', 'handle_movement_commands', 'handle_volume_control'):
            setattr(self.handler, name, Mock(return_value=False))
        events = []
        self.handler.groq_ai_response = Mock(side_effect=lambda *a, **k:
                                             events.append('groq') or ConversationReply('Hello.'))
        self.commands.speak.side_effect = lambda *a, **k: events.append('speak')
        with contextlib.redirect_stdout(io.StringIO()):
            self.handler.handle_command('explain a galaxy', None, on_thinking=lambda active: events.append(active))
        self.assertEqual(events, [True, 'groq', False, 'speak'])
        events.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            self.handler.handle_command('hello', None, on_thinking=lambda active: events.append(active))
        self.assertEqual(events, ['speak'])
        self.commands.speak.assert_called_with('Hello! How can I assist you today?', expression='happy')

    def test_thinking_clears_when_provider_raises(self):
        for name in ('handle_face_recognition', 'handle_place_recognition', 'handle_sleep_commands',
                     'handle_temporal_commands', 'handle_movement_commands', 'handle_volume_control',
                     'handle_built_in_command'):
            setattr(self.handler, name, Mock(return_value=False))
        self.handler.groq_ai_response = Mock(side_effect=RuntimeError('provider failed'))
        thinking = Mock()
        with contextlib.redirect_stdout(io.StringIO()):
            self.handler.handle_command('A new question', None, on_thinking=thinking)
        self.assertEqual(thinking.call_args_list, [unittest.mock.call(True), unittest.mock.call(False)])
        self.commands.speak.assert_called_once_with('I encountered an error processing that command. Please try again.')

    def test_end_phrase_cancels_place_naming_without_learning(self):
        self.handler.handle_face_recognition = Mock(return_value=False)
        self.commands.place_recognizer.recognize_place.return_value = None
        ready = Mock()
        self.commands.listen_for_turn.return_value = types.SimpleNamespace(status='ok', text="that's all")
        with contextlib.redirect_stdout(io.StringIO()):
            self.handler.handle_command('where are we', None, on_listening=ready)
        self.commands.listen_for_turn.assert_called_once_with(timeout=10, on_listening=ready, retry_unknown=True)
        self.commands.place_recognizer.learn_place.assert_not_called()
        self.commands.speak.assert_any_call('Of course. Just say my name if you need me.', expression='happy')

    def test_silent_place_followup_returns_without_apology_or_saving(self):
        self.handler.handle_face_recognition = Mock(return_value=False)
        self.commands.place_recognizer.recognize_place.return_value = None
        self.commands.listen_for_turn.return_value = types.SimpleNamespace(status='timeout', text=None)
        with contextlib.redirect_stdout(io.StringIO()):
            self.handler.handle_command('where are we', None, on_listening=Mock())
        self.commands.place_recognizer.learn_place.assert_not_called()
        self.assertEqual(self.commands.speak.call_args_list,
                         [unittest.mock.call("I don't recognize this place. What should I call it?")])
        self.assertTrue(self.commands.listen_for_turn.call_args.kwargs['retry_unknown'])

    def test_end_phrase_cancels_nested_face_enrollment(self):
        face = Mock()
        def enrollment(speak, listen):
            listen(timeout=8)
            self.fail('Enrollment must stop after the end phrase')
        face.handle_face_recognition.side_effect = enrollment
        self.commands.listen_for_turn.return_value = types.SimpleNamespace(status='ok', text="that's all")
        with contextlib.redirect_stdout(io.StringIO()):
            self.handler.handle_command('recognize face', face, on_listening=Mock())
        self.commands.speak.assert_called_once_with('Of course. Just say my name if you need me.', expression='happy')
        self.assertEqual(self.commands.listen_for_turn.call_args.kwargs['timeout'], 10)

    def test_builtin_question_opens_followup_and_supplies_context_to_groq(self):
        for name in ('handle_face_recognition', 'handle_place_recognition', 'handle_sleep_commands',
                     'handle_temporal_commands', 'handle_movement_commands', 'handle_volume_control'):
            setattr(self.handler, name, Mock(return_value=False))
        self.handler.groq_ai_response = Mock(return_value=ConversationReply('It is a star.'))
        listen = Mock(side_effect=[types.SimpleNamespace(status='ok', text='hello'),
                                   types.SimpleNamespace(status='ok', text='explain the sun')])
        with contextlib.redirect_stdout(io.StringIO()):
            run_session(listen, lambda command, history, thinking: self.handler.handle_command(
                command, None, history=history, on_thinking=thinking),
                self.commands.speak, Mock(), Mock(), threading.Event())
        self.handler.groq_ai_response.assert_called_once_with(
            'explain the sun', history=[('hello', 'Hello! How can I assist you today?')])
        self.commands.speak.assert_any_call('Hello! How can I assist you today?', expression='happy')
        self.commands.speak.assert_any_call('It is a star.', expression='neutral', gesture=None)
        self.assertEqual(listen.call_count, 2)

    def test_built_in_commands_precede_groq_and_fallback_is_spoken(self):
        handlers = ("handle_face_recognition", "handle_place_recognition", "handle_sleep_commands",
                    "handle_temporal_commands", "handle_movement_commands", "handle_volume_control")
        for name in handlers:
            setattr(self.handler, name, Mock(return_value=False))
        self.handler.groq_ai_response = Mock(return_value=ConversationReply("A helpful response.", "curious"))
        with contextlib.redirect_stdout(io.StringIO()):
            self.handler.handle_command("hello", None)
            self.handler.groq_ai_response.assert_not_called()
            self.handler.handle_command("explain the moon", None)
        self.handler.groq_ai_response.assert_called_once_with("explain the moon", history=None)
        self.commands.speak.assert_any_call("A helpful response.", expression="curious", gesture=None)


if __name__ == "__main__":
    unittest.main()
