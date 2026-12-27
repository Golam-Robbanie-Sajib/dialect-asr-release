"""Transcript normalisation used for training text, references, hypotheses and language models."""
import re
import unicodedata

_PUNCT = r'[।॥!?,.;:"\'`()\[\]{}<>«»…—–\-_/\\|@#\$%\^&\*\+=~]'


def norm_bn(t):
    """NFC, punctuation to spaces, single spaces."""
    if not isinstance(t, str) or not t:
        return ""
    t = unicodedata.normalize("NFC", t)
    t = re.sub(_PUNCT, " ", t)
    return re.sub(r"\s+", " ", t).strip()
