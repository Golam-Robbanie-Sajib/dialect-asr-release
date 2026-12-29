"""Transcript normalisation for training text, references and language models.

System outputs are scored without it, except in scripts/24_speaker_overlap.py, which normalises both sides.
Scripts 15 and 16 only merge repeated spaces in the outputs.
"""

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
