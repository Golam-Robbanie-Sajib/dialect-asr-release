"""CPU. Ben-10 is a subset of RegSpeech12: is any of our test clips also in the Ben-10 train or dev data?

    python scripts/23_leak_audit.py          # output: work/eval/leak_audit.json

Same text: identical normalised transcript. Same recording: in addition, length within 2 % and a correlation of the
50 Hz loudness envelopes of at least 0.95.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr.audio import envelope, iter_split
from dialect_asr.config import DIALECTS, data_dir, eval_dir
from dialect_asr.text import norm_bn


def standardised_envelope(w):
    e = envelope(w)
    return (e - e.mean()) / (e.std() + 1e-6)


def same_recording(a, b):
    if abs(len(a) - len(b)) > 0.02 * max(len(a), len(b)):
        return False
    ea, eb = standardised_envelope(a), standardised_envelope(b)
    n = min(len(ea), len(eb))
    return n > 10 and float(np.dot(ea[:n], eb[:n]) / n) >= 0.95


report = {}
for d in DIALECTS:
    test = [(norm_bn(t), w) for t, w in iter_split(data_dir("regspeech12-test5"), f"test_{d}")]
    for split in ("train", "dev"):
        pool = defaultdict(list)
        for t, w in iter_split(data_dir(f"ben10-{d}"), split):
            pool[norm_bn(t)].append(w)
        text = [i for i, (t, _) in enumerate(test) if t in pool]
        recording = [i for i in text if any(same_recording(test[i][1], w) for w in pool[test[i][0]])]
        report[f"{d}|test_vs_ben10_{split}"] = {
            "n_test": len(test),
            "same_text": len(text),
            "same_recording": len(recording),
        }
        print(
            f"{d}: {len(test)} test clips against Ben-10 {split}: same text {len(text)}, same recording {len(recording)}",
            flush=True,
        )
eval_dir("").mkdir(parents=True, exist_ok=True)
json.dump(report, open(eval_dir("leak_audit.json"), "w"), indent=1)
