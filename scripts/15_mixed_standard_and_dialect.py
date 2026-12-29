"""GPU. Standard and dialect speech together: a six-class gate (five dialects + standard Bangla) in front of the system.

    python scripts/15_mixed_standard_and_dialect.py --fleurs DIR [--public-model model.pt]     # after script 13 --size 300m

DIR holds dev.tsv, dev.tar.gz, test.tsv and test.tar.gz of google/fleurs, configuration bn_in.
FLEURS dev trains the "standard" class, FLEURS test measures it. Clips the gate calls standard go to the base model with
the adapters off, the rest to their dialect's residual adapter. Everything is decoded greedily.
Outputs in work/eval/mixed_traffic: mixed_traffic.json (Table 5, Figures 5 and 6), gate_six_classes.pt
"""

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr import acoustic
from dialect_asr.audio import load_fleurs
from dialect_asr.config import DIALECTS as D, best_checkpoint, eval_dir
from dialect_asr.gate import confusion, fit_linear, proba, save_gate
from dialect_asr.labels import Labels, read_pieces
from dialect_asr.metrics import paired_bootstrap, utt_stats
from dialect_asr.text import norm_bn

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--fleurs", type=Path, required=True)
ap.add_argument("--public-model", type=Path)
args = ap.parse_args()
OUT = eval_dir("mixed_traffic")
OUT.mkdir(parents=True, exist_ok=True)
C = pickle.load(open(eval_dir("matched_300m") / "final_cache.pkl", "rb"))
FEATS, REFS, SPARSE = C["FEATS"], C["REFS"], C["SPARSE"]
NAMES = D + ["standard"]
K, STANDARD = len(NAMES), len(D)
variant = C["GATE"]["variant"]
layer = re.fullmatch(r"ms(\d+)", variant)
assert layer, f"this script expects a mean + std gate of one layer, script 12 chose {variant}"
layer = int(layer.group(1)) - 1
labels = Labels(read_pieces())
fleurs = {s: load_fleurs(args.fleurs, s, norm_bn) for s in ("dev", "test")}
print("FLEURS clips", {s: len(v) for s, v in fleurs.items()}, flush=True)


def tidy(s):
    return " ".join(s.split())


def transcribe(model, items):
    return [tidy(labels.greedy(*x)) for x in acoustic.score_clips(model, items)]


base = acoustic.build(8)
fleurs_feats = {s: acoustic.gate_features(base, items, [layer])[layer] for s, items in fleurs.items()}
standard = {"base": transcribe(acoustic.adapters_off(base), fleurs["test"])}
standard["pool5_15k"] = transcribe(
    acoustic.load_adapter(acoustic.build(40), best_checkpoint("matched_pool")), fleurs["test"]
)
model = acoustic.build(8, best_checkpoint("matched_pool"))
for d in D:
    standard[f"ss_{d}"] = transcribe(
        acoustic.load_adapter(model, best_checkpoint(f"matched_residual_{d}")), fleurs["test"]
    )
if args.public_model:
    standard["rs12full"] = transcribe(acoustic.load_full_finetune(args.public_model), fleurs["test"])

X, y = [], []
for split in ("train", "train_rs"):
    for c, d in enumerate(D):
        X.append(FEATS[(d, split)][layer])
        y.append(np.full(len(X[-1]), c))
X.append(fleurs_feats["dev"])
y.append(np.full(len(X[-1]), STANDARD))
gate = fit_linear(np.concatenate(X), np.concatenate(y), K)
save_gate(OUT / "gate_six_classes.pt", gate, NAMES, layer + 1)

# one row per test clip: true class, gate decision, reference, text of every model
rows = []
for c, d in enumerate(D):
    texts = {m: [tidy(labels.greedy(*x)) for x in SPARSE[(m, d, "test")]] for m in standard if (m, d, "test") in SPARSE}
    for i, p in enumerate(proba(gate, FEATS[(d, "test")][layer]).argmax(1)):
        rows.append((c, int(p), REFS[(d, "test")][i], {m: t[i] for m, t in texts.items()}))
for i, p in enumerate(proba(gate, fleurs_feats["test"]).argmax(1)):
    rows.append((STANDARD, int(p), fleurs["test"][i][0], {m: t[i] for m, t in standard.items()}))


def text_of(system, row):
    true, picked, _, texts = row
    if system in ("ours_routed", "ours_oracle"):
        c = picked if system == "ours_routed" else true
        return texts["base"] if c == STANDARD else texts[f"ss_{D[c]}"]
    return texts[system]


SUBSETS = {
    "dialect": [r for r in rows if r[0] != STANDARD],
    "standard": [r for r in rows if r[0] == STANDARD],
    "all": rows,
}
systems = [
    s for s in ("base", "pool5_15k", "rs12full", "ours_routed", "ours_oracle") if s.startswith("ours") or s in standard
]
results, stats = {}, {}
for s in systems:
    results[s] = {}
    for name, part in SUBSETS.items():
        stats[(s, name)] = e = utt_stats([r[2] for r in part], [text_of(s, r) for r in part])
        results[s][name] = {
            "cer": round(100 * e[0].sum() / e[1].sum(), 2),
            "wer": round(100 * e[2].sum() / e[3].sum(), 2),
            "n": len(part),
        }
    print(f"{s:<12}", {k: (v["cer"], v["wer"]) for k, v in results[s].items()}, flush=True)


def rate(s, name):
    return stats[(s, name)][0].sum() / stats[(s, name)][1].sum()


# CER of a mix in which a given share of the characters is standard speech (Figure 5)
curve = {
    s: {
        f"{x:.1f}": round(100 * (x * rate(s, "standard") + (1 - x) * rate(s, "dialect")), 2)
        for x in np.arange(0, 1.01, 0.1)
    }
    for s in systems
    if s in ("ours_routed", "rs12full", "pool5_15k")
}
matrix = np.array(confusion(np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), K))
report = {
    "gate_variant": variant,
    "gate_confusion_rows_true": {"labels": NAMES, "matrix": matrix.tolist()},
    "standard_detect_rate": round(float(matrix[STANDARD, STANDARD] / matrix[STANDARD].sum()), 4),
    "dialect_to_standard_rate": round(float(matrix[:STANDARD, STANDARD].sum() / matrix[:STANDARD].sum()), 4),
    "results": results,
    "mix_curve_cer": curve,
}
if "rs12full" in systems:
    lo, hi, _ = paired_bootstrap([(stats[("ours_routed", "all")], stats[("rs12full", "all")])])
    report["boot_mixed_ours_minus_rs12full"] = [round(lo, 2), round(hi, 2)]
json.dump(report, open(OUT / "mixed_traffic.json", "w"), indent=1)
