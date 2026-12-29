"""Bounded wake-word interaction; no hardware or permanent conversation storage."""
from collections import deque
import logging
import re

MAX_EXCHANGES = 3
MAX_FOLLOWUPS = 3
INITIAL_LISTEN_TIMEOUT = 4
FOLLOWUP_LISTEN_TIMEOUT = 10
MAX_TURN_CHARS = 1200
logger = logging.getLogger("Teri.Conversation")
END_PHRASES = re.compile(r"^(?:that(?:'?s| is) all|that(?:'?s| is) it|that will be all|no thanks|no thank you|nothing else|goodbye|bye)(?:[, ]+(?:thanks|thank you))?[.!? ]*$", re.I)


class SessionEnded(Exception):
    """A nested command's listening window was cancelled or shut down."""
    def __init__(self, shutdown=False, silent=False):
        self.shutdown = shutdown
        self.silent = silent


def is_end_phrase(text):
    return bool(text and END_PHRASES.fullmatch(text.strip()))


def asks_question(text):
    """Only keep the mic open when the spoken turn contains a question."""
    return isinstance(text, str) and '?' in text


def run_session(listen, handle, speak, set_listening, set_thinking, stop_event):
    """Handle one wake interaction and at most three question-driven follow-ups.

    The caller owns the already-paused wake stream for the entire session.
    History exists only here and is discarded even on timeout or failure.
    """
    history = deque(maxlen=MAX_EXCHANGES)
    try:
        if stop_event.is_set():
            return
        speak('Yes?')
        for turn in range(MAX_FOLLOWUPS + 1):
            if stop_event.is_set():
                return
            timeout = INITIAL_LISTEN_TIMEOUT if turn == 0 else FOLLOWUP_LISTEN_TIMEOUT
            logger.info("Starting %s listening window", "initial" if turn == 0 else "follow-up")
            result = listen(timeout=timeout, on_listening=set_listening, retry_unknown=(turn > 0))
            if stop_event.is_set():
                return
            if result.status in ('timeout', 'unknown'):
                logger.info("%s listening ended without understood speech: %s",
                            "Initial" if turn == 0 else "Follow-up", result.status)
                if turn == 0:
                    speak("Sorry, I didn't catch that.", expression='curious')
                return
            if result.status == 'error':
                speak("I'm having trouble listening right now. Please try again.")
                return
            if result.status != 'ok' or not result.text:
                logger.info("Listening window ended without an answer; returning to wake-word mode")
                return
            command = result.text.strip()
            if is_end_phrase(command):
                speak('Of course. Just say my name if you need me.', expression='happy')
                return
            reply = handle(command, list(history), set_thinking)
            if isinstance(reply, str) and reply:
                history.append((command[:MAX_TURN_CHARS], reply[:MAX_TURN_CHARS]))
            if not asks_question(reply) or turn == MAX_FOLLOWUPS:
                return
    finally:
        try:
            set_listening(False)
        finally:
            try:
                set_thinking(False)
            finally:
                history.clear()
