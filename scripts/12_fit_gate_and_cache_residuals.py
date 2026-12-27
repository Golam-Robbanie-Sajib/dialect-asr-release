"""GPU. Fits the paper's gate, then scores the Ben-10 shared + residual adapters, soft routing and the unseen regions.

    python scripts/12_fit_gate_and_cache_residuals.py [--public-model model.pt]     # after 10 and 11 --family ben10_experts

The gate: features of the base encoder, trained on Ben-10 train + up to 500 RegSpeech12 train clips per dialect.
The layer and pooling are chosen by transfer between the two corpora (train on one, score the other, both ways).
RegSpeech12 test and all dev sets play no part in that choice.
Outputs in work/eval/ben10_residual: gate.pt (the weights), gate_comparison.json (Table 6), final_cache.pkl
--public-model: checkpoint of cykyy/bn-regional-asr-300m on Hugging Face, an outside reference in the appendix.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import kenlm
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr import acoustic
from dialect_asr.audio import load_split
from dialect_asr.config import DIALECTS as D, UNSEEN, best_checkpoint, data_dir, eval_dir
from dialect_asr.gate import balanced_accuracy, fit_linear, load_gate, proba, save_gate, summary
from dialect_asr.labels import Labels, read_pieces
from dialect_asr.lm import char_line
from dialect_asr.metrics import score
from dialect_asr.text import norm_bn

GATE_CLIPS = 500          # RegSpeech12 train clips per dialect
K = len(D)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--public-model", type=Path)
args = ap.parse_args()
source, out = eval_dir("ben10_experts"), eval_dir("ben10_residual")
out.mkdir(parents=True, exist_ok=True)
C = pickle.load(open(source / "final_cache.pkl", "rb"))
LAYERS, REFS, FEATS, SPARSE, GREEDY = C["LAYERS"], C["REFS"], C["FEATS"], C["SPARSE"], C["GREEDY"]
labels = Labels(read_pieces())

audio = {}
for d in D:
    audio[(d, "dev")] = load_split(data_dir(f"ben10-{d}"), "dev")
    audio[(d, "test")] = load_split(data_dir("regspeech12-test5"), f"test_{d}")
    for s in ("dev", "test"):
        assert [t for t, _ in audio[(d, s)]] == REFS[(d, s)], f"{d}/{s} differs from the cache"
for u in UNSEEN:
    audio[(u, "test")] = load_split(data_dir("regspeech12-unseen7"), f"test_{u}")
    REFS[(u, "test")] = [t for t, _ in audio[(u, "test")]]
rank8, rank40 = acoustic.build(8), acoustic.build(40)
residual = acoustic.build(8, best_checkpoint("pool_15k"))


def put(name, key, clips):
    SPARSE[(name,) + key] = clips
    GREEDY["|".join((name,) + key)] = c, w = score(REFS[key], [labels.greedy(*x) for x in clips])
    print(f"{name:>10} {key[0]}/{key[1]} greedy CER {c:.2f} WER {w:.2f}", flush=True)


# ---------------------------------------------------------------- gate
for u in UNSEEN:
    FEATS[(u, "test")] = acoustic.gate_features(rank8, audio[(u, "test")])
for d in D:
    audio[(d, "train_rs")] = load_split(data_dir("regspeech12-train5"), f"train_{d}", limit=GATE_CLIPS)
    FEATS[(d, "train_rs")] = acoustic.gate_features(rank8, audio[(d, "train_rs")])
half = FEATS[(D[0], "train")][LAYERS[0]].shape[1] // 2
VARIANTS = [("ms", i) for i in LAYERS] + [("m", i) for i in LAYERS] + [("cat_m", None)]


def variant_name(v):
    return v[0] if v[1] is None else f"{v[0]}{v[1] + 1}"


def feat(key, v):
    """ms: mean + std of one layer; m: mean only; cat_m: means of all six layers"""
    if v[0] == "ms":
        return FEATS[key][v[1]]
    if v[0] == "m":
        return FEATS[key][v[1]][:, :half]
    return np.concatenate([FEATS[key][i][:, :half] for i in LAYERS], 1)


def xy(split, v):
    X = [feat((d, split), v) for d in D]
    return np.concatenate(X), np.concatenate([np.full(len(x), c) for c, x in enumerate(X)])


transfer = {}
for v in VARIANTS:
    (xa, ya), (xb, yb) = xy("train", v), xy("train_rs", v)
    ab = balanced_accuracy(yb, proba(fit_linear(xa, ya, K), xb).argmax(1), K)
    ba = balanced_accuracy(ya, proba(fit_linear(xb, yb, K), xa).argmax(1), K)
    transfer[variant_name(v)] = {"ben10_to_rs12": ab, "rs12_to_ben10": ba, "mean": (ab + ba) / 2}
    print(f"gate {variant_name(v):>6}: Ben-10 to RegSpeech12 {100 * ab:.2f} %, back {100 * ba:.2f} %", flush=True)
best = max(VARIANTS, key=lambda v: transfer[variant_name(v)]["mean"])
(xa, ya), (xb, yb) = xy("train", best), xy("train_rs", best)
gate = fit_linear(np.concatenate([xa, xb]), np.concatenate([ya, yb]), K)
save_gate(out / "gate.pt", gate, D, layer=None if best[1] is None else best[1] + 1,
          pooling={"ms": "mean+std", "m": "mean", "cat_m": "means of all six layers"}[best[0]])
PROB = {(d, s): proba(gate, feat((d, s), best)) for d in D for s in ("dev", "test")}
PROB.update({(u, "test"): proba(gate, feat((u, "test"), best)) for u in UNSEEN})

# ---------------------------------------------------------------- the two gates it is compared with (Table 6)
single, info = load_gate(source / "gate_ben10.pt")
PROB_BEN = {k: proba(single, FEATS[k][info["layer"] - 1]) for k in PROB}
acoustic.load_adapter(rank40, best_checkpoint("pool_15k"))
for u in UNSEEN:
    put("pool5_15k", (u, "test"), acoustic.score_clips(rank40, audio[(u, "test")]))
char_lms = {d: kenlm.Model(str(source / "lm" / f"{d}_char_o6.bin")) for d in D}


def text_scores(texts):
    """Log-probability per symbol of the greedy transcript under each dialect's character LM."""
    out_ = np.zeros((len(texts), K), dtype=np.float32)
    for j, t in enumerate(texts):
        line = char_line(norm_bn(t), labels.break_symbol)
        if line:
            s = np.array([char_lms[d].score(line, bos=True, eos=True) / (len(line.split()) + 1) for d in D])
            out_[j] = s - s.max()
    return out_


TEXT = {k: text_scores([labels.greedy(*x) for x in SPARSE[("pool5_15k",) + k]]) for k in PROB}
report = {"variant": variant_name(best), "transfer": transfer,
          "train_clips": {d: [len(FEATS[(d, s)][LAYERS[0]]) for s in ("train", "train_rs")] for d in D}}
for name, table in (("ben10_only", PROB_BEN), ("acoustic_multi", PROB), ("text_lm_only", TEXT)):
    for s in ("dev", "test"):
        y = np.concatenate([np.full(len(table[(d, s)]), c) for c, d in enumerate(D)])
        p = np.concatenate([table[(d, s)].argmax(1) for d in D])
        report[f"{name}_{s}"] = summary(y, p, K)
        print(f"{name:>14} {s}: accuracy {100 * report[f'{name}_{s}']['acc']:.2f} % "
              f"balanced {100 * report[f'{name}_{s}']['balanced']:.2f} %", flush=True)
json.dump(report, open(out / "gate_comparison.json", "w"), indent=1)

# ---------------------------------------------------------------- shared + residual adapters on every dialect
for d in D:
    acoustic.load_adapter(residual, best_checkpoint(f"residual_{d}"))
    for e in D:
        for s in ("dev", "test"):
            put(f"ss_{d}", (e, s), acoustic.score_clips(residual, audio[(e, s)]))

# ---------------------------------------------------------------- soft routing: sum_k p_k 2 B_k A_k as one rank-40 adapter
expert_sd = {d: torch.load(best_checkpoint(f"expert_{d}"), map_location="cpu", weights_only=True) for d in D}
slots = acoustic.lora_modules(rank40)
A = {n: torch.cat([expert_sd[d][f"{n}.lora_A"] for d in D], 0).to(acoustic.DEVICE) for n in slots}
B = {n: [expert_sd[d][f"{n}.lora_B"].to(acoustic.DEVICE) for d in D] for n in slots}


def soft(key):
    clips = []
    for p, item in zip(PROB[key], audio[key]):
        with torch.no_grad():
            for n, m in slots.items():
                m.lora_A.data.copy_(A[n])
                m.lora_B.data.copy_(torch.cat([float(p[k]) * B[n][k] for k in range(K)], 1))
        clips += acoustic.score_clips(rank40, [item], batch=1)
    return clips


for d in D:
    for s in ("dev", "test"):
        put("soft", (d, s), soft((d, s)))

# ---------------------------------------------------------------- seven unseen regions
for u in UNSEEN:
    key = (u, "test")
    put("soft", key, soft(key))
    put("base", key, acoustic.score_clips(acoustic.adapters_off(rank8), audio[key]))
    route = PROB[key].argmax(1)
    for family, model, run in (("routed", rank8, "expert"), ("routed_ss", residual, "residual")):
        clips = [None] * len(audio[key])
        for c, d in enumerate(D):
            idx = [i for i in range(len(route)) if route[i] == c]
            if idx:
                acoustic.load_adapter(model, best_checkpoint(f"{run}_{d}"))
                for i, x in zip(idx, acoustic.score_clips(model, [audio[key][i] for i in idx])):
                    clips[i] = x
        put(family, key, clips)
acoustic.load_adapter(rank40, best_checkpoint("pool_3k"))
for u in UNSEEN:
    put("pool5", (u, "test"), acoustic.score_clips(rank40, audio[(u, "test")]))

if args.public_model:
    public = acoustic.load_full_finetune(args.public_model)
    for d in D:
        for s in ("dev", "test"):
            put("rs12full", (d, s), acoustic.score_clips(public, audio[(d, s)]))
    for u in UNSEEN:
        put("rs12full", (u, "test"), acoustic.score_clips(public, audio[(u, "test")]))

C.update({"UNSEEN": UNSEEN, "GATE": report, "ROUTE_P": {"|".join(k): v for k, v in PROB.items()},
          "ROUTE_P_BEN": {"|".join(k): v for k, v in PROB_BEN.items()}})
C["NAME_MAP"].update({f"ss_{d}": str(best_checkpoint(f"residual_{d}")) for d in D})
with open(out / "final_cache.pkl", "wb") as fh:
    pickle.dump(C, fh, protocol=4)
print("wrote", out / "final_cache.pkl")
