"""Session flow and in-memory context, independent of microphone hardware."""
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import Mock, call

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'TERI'))
from conversation_session import run_session, is_end_phrase, MAX_FOLLOWUPS, MAX_EXCHANGES


def result(status, text=None):
    return types.SimpleNamespace(status=status, text=text)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.stop = threading.Event()
        self.speak = Mock()
        self.listening = Mock()
        self.thinking = Mock()

    def run_session(self, listen, handle):
        run_session(listen, handle, self.speak, self.listening, self.thinking, self.stop)

    def test_question_triggers_followup_and_passes_bounded_history(self):
        listen = Mock(side_effect=[result('ok', 'What should I name my cat?'),
                                   result('ok', 'Why that name?')])
        handle = Mock(side_effect=['How about Luna?', 'It suggests the moon.'])
        self.run_session(listen, handle)
        self.assertEqual(listen.call_count, 2)
        self.assertEqual(handle.call_args_list[0].args[1], [])
        self.assertEqual(handle.call_args_list[1].args[1], [('What should I name my cat?', 'How about Luna?')])
        self.assertEqual([c.kwargs['timeout'] for c in listen.call_args_list], [4, 10])
        self.assertEqual([c.kwargs['retry_unknown'] for c in listen.call_args_list], [False, True])
        self.assertIs(listen.call_args.kwargs['on_listening'], self.listening)
        self.speak.assert_called_once_with('Yes?')
        self.assertEqual(self.listening.call_args, call(False))
        self.assertEqual(self.thinking.call_args, call(False))

    def test_timeout_and_failure_return_to_wake_without_extra_prompt(self):
        for status in ('timeout', 'error'):
            with self.subTest(status=status):
                self.speak.reset_mock()
                handle = Mock(return_value='Any questions?')
                listen = Mock(side_effect=[result('ok', 'hello'), result(status)])
                self.run_session(listen, handle)
                self.assertEqual(handle.call_count, 1)
                self.assertEqual(self.speak.call_args_list,
                                 [call('Yes?')] + ([call("I'm having trouble listening right now. Please try again.")]
                                                  if status == 'error' else []))

    def test_initial_silence_apologizes_but_followup_silence_is_quiet(self):
        for status in ('timeout', 'unknown'):
            with self.subTest(status=status):
                self.speak.reset_mock()
                self.run_session(Mock(return_value=result(status)), Mock())
                self.speak.assert_has_calls([call('Yes?'),
                                            call("Sorry, I didn't catch that.", expression='curious')])
                self.speak.reset_mock()
                self.run_session(Mock(side_effect=[result('ok', 'hello'), result(status)]),
                                 Mock(return_value='What next?'))
                self.speak.assert_called_once_with('Yes?')

    def test_not_understood_gets_a_curious_response_and_exits(self):
        handle = Mock()
        self.run_session(Mock(return_value=result('unknown')), handle)
        handle.assert_not_called()
        self.speak.assert_has_calls([call('Yes?'), call("Sorry, I didn't catch that.", expression='curious')])

    def test_end_phrase_recognizes_common_transcriptions_without_matching_sentences(self):
        for text in ("that's all", 'thats all', 'that is all, thank you', 'that will be all', 'no thanks'):
            self.assertTrue(is_end_phrase(text), text)
        self.assertFalse(is_end_phrase('tell me why that is all there is'))

    def test_explicit_end_does_not_dispatch_or_reopen(self):
        handle = Mock(return_value='What else?')
        listen = Mock(side_effect=[result('ok', 'hello'), result('ok', "That's all.")])
        self.run_session(listen, handle)
        self.assertEqual(handle.call_count, 1)
        self.assertEqual(listen.call_count, 2)
        self.speak.assert_any_call('Of course. Just say my name if you need me.', expression='happy')

    def test_followups_are_capped_and_history_cleared_after_session(self):
        handle = Mock(return_value='And then?')
        listen = Mock(return_value=result('ok', 'another thing'))
        self.run_session(listen, handle)
        self.assertEqual(listen.call_count, MAX_FOLLOWUPS + 1)
        self.assertLessEqual(len(handle.call_args.args[1]), MAX_EXCHANGES)
        handle.reset_mock()
        self.run_session(Mock(return_value=result('ok', 'fresh')), handle)
        self.assertEqual(handle.call_args_list[0].args[1], [])

    def test_shutdown_and_exception_clear_visual_states(self):
        def stop_during_listen(**kwargs):
            self.stop.set()
            return result('ok', 'hello')
        handle = Mock()
        self.run_session(stop_during_listen, handle)
        handle.assert_not_called()
        self.assertEqual(self.listening.call_args, call(False))
        self.assertEqual(self.thinking.call_args, call(False))
        self.stop.clear()
        with self.assertRaises(RuntimeError):
            self.run_session(Mock(side_effect=RuntimeError('device')), handle)
        self.assertEqual(self.listening.call_args, call(False))
        self.assertEqual(self.thinking.call_args, call(False))


if __name__ == '__main__':
    unittest.main()
