"""Quick checks of the scoring code. No GPU, model or data needed: python -m pytest tests"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr.audio import SR, envelope
from dialect_asr.cache import store
from dialect_asr.labels import Labels
from dialect_asr.lm import char_line
from dialect_asr.metrics import paired_bootstrap, score, utt_stats
from dialect_asr.text import norm_bn

PIECES = ["<s>", "<pad>", "</s>", "<unk>", "▁", "আ", "ম", "ি"]


def frames(*ids):
    """Model output in the cached form: candidate label ids and their log-probabilities per frame."""
    candidates = np.arange(len(PIECES))
    return candidates, np.log(np.eye(len(PIECES))[list(ids)] + 1e-6)


def test_norm_bn_removes_punctuation_and_extra_spaces():
    assert norm_bn("  আমি,  ভাত   খাই। ") == "আমি ভাত খাই"
    assert norm_bn(None) == ""


def test_norm_bn_composes_vowel_signs():
    assert norm_bn("ক\u09c7\u09be") == "ক\u09cb"


def test_score_counts_errors_over_the_whole_corpus():
    # 1 of 6 characters and 1 of 3 words are wrong; the mean over clips would be different
    cer, wer = score(["ab cd", "e"], ["ab cx", "e"])
    assert cer == pytest.approx(100 / 6)
    assert wer == pytest.approx(100 / 3)


def test_bootstrap_sign_and_repeatability():
    refs = ["abcd"] * 50
    good, bad = utt_stats(refs, ["abcd"] * 50), utt_stats(refs, ["abxx"] * 50)
    low, high, p = paired_bootstrap([(good, bad)], n=100)
    assert (low, high, p) == (-50.0, -50.0, 0.0)
    assert paired_bootstrap([(good, bad)], n=100) == (low, high, p)


def test_greedy_merges_repeats_and_drops_blanks():
    assert Labels(PIECES).greedy(*frames(5, 5, 0, 6, 7, 4, 5, 0, 5)) == "আমি আআ"


def test_decoder_text_returns_to_plain_text():
    labels = Labels(PIECES)
    assert labels.from_decoder(f"▁আ ▁ম {labels.break_symbol} ▁আ") == "আম আ"


def test_char_line_marks_word_breaks():
    assert char_line("আম আ", "#") == "আ ম # আ"


def test_store_adds_outputs_and_scores():
    cache = {"REFS": {("ctg", "dev"): ["আমি"]}, "SPARSE": {}, "GREEDY": {}}
    store(cache, Labels(PIECES), "base", ("ctg", "dev"), [frames(5, 6, 7)])
    assert cache["GREEDY"] == {"base|ctg|dev": (0.0, 0.0)}
    assert ("base", "ctg", "dev") in cache["SPARSE"]


def test_envelope_has_fifty_steps_per_second():
    assert len(envelope(np.ones(SR, np.float32))) == 50
    assert len(envelope(np.ones(10, np.float32))) == 1
