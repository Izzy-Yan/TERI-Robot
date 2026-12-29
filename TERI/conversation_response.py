"""Validate Groq's speech and face metadata before either reaches playback."""
import json
import re
from typing import NamedTuple


class ConversationReply(NamedTuple):
    text: str
    expression: str = 'neutral'
    gesture: str = None


FALLBACK = "I'm having trouble finding an answer right now. Please try again."
EXPRESSIONS = {'neutral': 'neutral', 'curious': 'curious', 'happy': 'happy',
               'smirk': 'smirking', 'smirking': 'smirking'}
# This is deliberately conservative; it is not a complete emotional classifier.
SENSITIVE = re.compile(
    r"\b(?:died|dying|death|dead|grief|grieving|mourning|bereavement|funeral|"
    r"lost|loss|cancer|illness|sick|hospital|injur(?:y|ed)|pain|abuse|assault|"
    r"violence|rape|trauma|suicid\w*|self[- ]harm|depress\w*|anxiet\w*|"
    r"anxious|scared|afraid|terrified|distress\w*|upset|sad|crying|"
    r"divorce|breakup|homeless|fired|emergency|crisis|war|murder|hurt|suffer\w*)\b"
    r"|\b(?:passed away|can.t go on|don.t want to live|not safe)\b", re.I)
LABEL_TAG = re.compile(r'\[(?:neutral|curious|happy|smirk|smirking|eye-roll|expression|gesture|tone|response|emotion)\]', re.I)
STRUCTURED_LEAK = re.compile(r'(?i)(?:["\']?(?:response|expression|gesture|tone|emotion)["\']?\s*[:=]|```|[{}]|</?(?:response|expression|gesture|tone|emotion)\b)')


def clean_spoken_text(text):
    """Remove common Markdown decoration from otherwise validated speech."""
    text = re.sub(r'\[([^]\n]+)\]\(https?://[^)]+\)', r'\1', text)
    text = re.sub(r'(?m)^\s*(?:#{1,6}\s+|[-*]\s+)', '', text)
    text = re.sub(r'(?<!\w)(?:\*\*|__|\*|_|`)(.+?)(?:\*\*|__|\*|_|`)(?!\w)', r'\1', text)
    return ' '.join(text.split())


def parse_conversation_reply(content, prompt=''):
    """Accept JSON or legacy plain speech; never speak malformed metadata."""
    if not isinstance(content, str):
        return ConversationReply(FALLBACK)
    text = re.sub(r'<think>.*?</think>', '', content, flags=re.I | re.S)
    text = re.sub(r'<think>.*\Z', '', text, flags=re.I | re.S).strip()
    fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text, flags=re.I | re.S)
    if fenced:
        text = fenced.group(1).strip()
    try:
        payload = json.loads(text)
    except (ValueError, TypeError):
        # Plain legacy answers are usable only when they contain no metadata.
        if not text or STRUCTURED_LEAK.search(text) or LABEL_TAG.search(text) or text.startswith(('[', '"')):
            return ConversationReply(FALLBACK)
        return ConversationReply(clean_spoken_text(text) or FALLBACK)
    if not isinstance(payload, dict):
        return ConversationReply(FALLBACK)
    speech = payload.get('response')
    if not isinstance(speech, str):
        return ConversationReply(FALLBACK)
    speech = speech.strip()
    # Reject structured or formatted material even if embedded inside response.
    if not speech or STRUCTURED_LEAK.search(speech) or LABEL_TAG.search(speech):
        return ConversationReply(FALLBACK)
    label = payload.get('expression')
    normalized = label.strip().lower() if isinstance(label, str) else ''
    valid_expression = normalized in EXPRESSIONS
    expression = EXPRESSIONS.get(normalized, 'neutral')
    tone = payload.get('tone')
    tone = tone.strip().lower() if isinstance(tone, str) else ''
    playful = tone == 'playful'
    sensitive = bool(SENSITIVE.search(prompt + ' ' + speech))
    if sensitive or tone == 'serious' or (not playful and expression == 'smirking'):
        expression = 'neutral'
    gesture = payload.get('gesture')
    gesture = 'eye-roll' if (isinstance(gesture, str) and gesture.strip().lower() == 'eye-roll'
                             and playful and not sensitive and valid_expression) else None
    return ConversationReply(clean_spoken_text(speech) or FALLBACK, expression, gesture)
