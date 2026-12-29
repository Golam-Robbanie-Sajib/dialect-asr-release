"""CPU. The seven regions no model was trained on, and the full twelve-region RegSpeech12 test set.

    python scripts/14_unseen_and_all_regions.py --family matched_1b_cer      # after script 11 for the same family

Unseen clips are decoded with the pooled Ben-10 LM and the weights that script 11 chose on dev.
Outputs in work/eval/<family>: unseen_results.json, all12_results.json, unseen_hyps.jsonl (transcripts, do not publish)
"""

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr.config import eval_dir, load_family
from dialect_asr.labels import Labels, ReducedVocab, read_pieces
from dialect_asr.metrics import paired_bootstrap, score, utt_stats

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--family", required=True)
ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
args = ap.parse_args()
FAM, OUT = load_family(args.family), eval_dir(args.family)
C = pickle.load(open(eval_dir(FAM["cache"]) / "final_cache.pkl", "rb"))
D, U, REFS, SPARSE = C["D"], C["UNSEEN"], C["REFS"], C["SPARSE"]
FROZEN = json.load(open(OUT / "frozen_configs.json"))
POOL_LM = str(OUT / "lm" / "pool_char_o6.bin")
MODELS = [
    m for m in ("base", "pool5", "pool5_15k", "routed", "routed_ss", "soft", "rs12full") if (m, U[0], "test") in SPARSE
]
labels = Labels(read_pieces())
vocab = ReducedVocab(labels, [SPARSE[(m, u, "test")] for m in MODELS for u in U])
L1 = FROZEN["L1"]
WEIGHTS = {
    "routed": L1["experts"],
    "routed_ss": L1["experts"],
    "soft": L1.get("soft", L1["experts"]),
    "rs12full": L1.get("rs12full", L1.get("pool5_15k")),
    **{m: L1.get(m) for m in ("base", "pool5", "pool5_15k")},
}
_decoder = {}


def _decode(task):
    from pyctcdecode import build_ctcdecoder

    m, u, clips, a, b = task
    if (a, b) not in _decoder:
        _decoder.clear()
        _decoder[(a, b)] = build_ctcdecoder(vocab.decoder_labels, kenlm_model_path=POOL_LM, alpha=a, beta=b)
    return (
        m,
        u,
        clips,
        [
            labels.from_decoder(_decoder[(a, b)].decode(vocab.dense(*SPARSE[(m, u, "test")][i]), beam_width=64))
            for i in clips
        ],
    )


tasks = [
    (m, u, list(range(s, min(s + 8, len(REFS[(u, "test")])))), *WEIGHTS[m])
    for m in MODELS
    if WEIGHTS[m]
    for u in U
    for s in range(0, len(REFS[(u, "test")]), 8)
]
tasks.sort(key=lambda t: t[3:])
decoded = defaultdict(dict)
with mp.get_context("fork").Pool(args.workers) as pool:
    for m, u, clips, texts in pool.imap_unordered(_decode, tasks, chunksize=4):
        decoded[(m, u)].update(zip(clips, texts))

texts = {}
for m in MODELS:
    texts[f"{m} greedy"] = {u: [labels.greedy(*x) for x in SPARSE[(m, u, "test")]] for u in U}
    if WEIGHTS[m]:
        texts[f"{m} pooledLM"] = {u: [decoded[(m, u)][i] for i in range(len(REFS[(u, "test")]))] for u in U}
# below the confidence threshold chosen on dev, the gated system uses the shared adapter alone
routed, gate = "routed" if FAM["experts"] == "" else "routed_ss", FROZEN["gate"]
for lm in ("greedy", "pooledLM"):
    a, b = texts.get(f"{routed} {lm}"), texts.get(f"{gate['fallback']} {lm}")
    if a and b:
        texts[f"gated {lm}"] = {
            u: [x if p >= gate["tau"] else y for x, y, p in zip(a[u], b[u], C["ROUTE_P"][f"{u}|test"].max(1))]
            for u in U
        }
rows, stats = [], {}
with open(OUT / "unseen_hyps.jsonl", "w", encoding="utf-8") as fh:
    for name, H in texts.items():
        stats[name] = {u: utt_stats(REFS[(u, "test")], H[u]) for u in U}
        row = {"system": name}
        for u in U:
            c, w = score(REFS[(u, "test")], H[u])
            row[f"{u}_cer"], row[f"{u}_wer"] = round(c, 2), round(w, 2)
            for r, h in zip(REFS[(u, "test")], H[u]):
                fh.write(json.dumps({"system": name, "dialect": u, "ref": r, "hyp": h}, ensure_ascii=False) + "\n")
        c, w = score([r for u in U for r in REFS[(u, "test")]], [h for u in U for h in H[u]])
        row["all_cer"], row["all_wer"] = round(c, 2), round(w, 2)
        row["macro_cer"] = round(float(np.mean([row[f"{u}_cer"] for u in U])), 2)
        rows.append(row)
        print(
            f"{name:<20} "
            + " ".join(f"{u} {row[f'{u}_cer']:6.2f}" for u in U)
            + f" | {row['all_cer']:6.2f} / {row['all_wer']:6.2f}",
            flush=True,
        )
boot = []
for a, b in [
    ("routed_ss pooledLM", "pool5_15k pooledLM"),
    ("routed_ss greedy", "pool5_15k greedy"),
    ("routed_ss pooledLM", "rs12full pooledLM"),
    ("pool5_15k pooledLM", "rs12full pooledLM"),
    ("pool5_15k greedy", "rs12full greedy"),
    ("routed greedy", "pool5_15k greedy"),
    ("routed pooledLM", "pool5_15k pooledLM"),
    ("soft greedy", "pool5_15k greedy"),
    ("soft greedy", "routed greedy"),
    ("soft pooledLM", "pool5_15k pooledLM"),
]:
    if a in stats and b in stats:
        lo, hi, p = paired_bootstrap([(stats[a][u], stats[b][u]) for u in U])
        boot.append({"A": a, "B": b, "dCER_lo": round(lo, 2), "dCER_hi": round(hi, 2), "p_A_not_better": round(p, 4)})
        print(f"{a} minus {b}: [{lo:+.2f}, {hi:+.2f}]")
assigned = {
    u: {d: round(float((C["ROUTE_P"][f"{u}|test"].argmax(1) == c).mean()), 3) for c, d in enumerate(D)} for u in U
}
json.dump(
    {"systems": rows, "bootstrap": boot, "router_assignment": assigned, "n": {u: len(REFS[(u, "test")]) for u in U}},
    open(OUT / "unseen_results.json", "w"),
    indent=1,
)

# ---------------------------------------------------------------- all twelve regions
# On the unseen regions a routed system has no dialect LM of its own, so it is paired with "routed ... pooledLM".
seen = defaultdict(list)
for line in open(OUT / "test_hyps.jsonl", encoding="utf-8"):
    r = json.loads(line)
    seen[r["system"]].append((r["ref"], r["hyp"]))


def counterpart(system):
    model = (
        "gated"
        if system.startswith("experts CONFIDENCE")
        else routed if system.startswith("experts") else system.split(" ")[0]
    )
    name = f"{model} {'pooledLM' if 'LM' in system else 'greedy'}"
    return name if name in texts else None


rows = []
for system, pairs in seen.items():
    row = {"seen_system": system, "seen5_n": len(pairs), "seen5_cer_wer": [round(x, 2) for x in score(*zip(*pairs))]}
    other = counterpart(system)
    if other:
        extra = [(r, h) for u in U for r, h in zip(REFS[(u, "test")], texts[other][u])]
        row.update(
            {
                "unseen_system": other,
                "unseen7_n": len(extra),
                "unseen7_cer_wer": [round(x, 2) for x in score(*zip(*extra))],
                "all12_n": len(pairs) + len(extra),
                "all12_cer_wer": [round(x, 2) for x in score(*zip(*(pairs + extra)))],
            }
        )
        print(f"{system[:64]:<64} twelve regions CER {row['all12_cer_wer'][0]:.2f} WER {row['all12_cer_wer'][1]:.2f}")
    rows.append(row)
json.dump({"rows": rows}, open(OUT / "all12_results.json", "w"), indent=1)
