"""CPU. Language models, LM weights tuned on dev, final test tables and paired bootstrap for one model family.

    python scripts/11_tune_and_score.py --family ben10_experts      # families: configs/eval_families.yaml

Nothing here looks at test data before the settings are fixed: LM weights and the confidence threshold are chosen on the
Ben-10 dev clips. Language models are character 6-grams over Ben-10 train transcripts (one per dialect, one pooled).

Outputs in work/eval/<family>:
  systems.json          CER/WER of every system on dev and test
  bootstrap_test.json   95 % intervals of the CER differences
  cross_dialect.json    greedy CER of every model on every dialect
  router.json           gate accuracy and confusion
  frozen_configs.json   the chosen settings
  lm_grid_dev.json      every setting tried on dev
  test_hyps.jsonl       references and hypotheses (contains dataset transcripts: do not publish)

"L1" is the pooled LM, "L2" the dialect LM; "ORACLE" uses the true dialect, "LEARNED" the gate.
"""

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr.config import eval_dir, load_family
from dialect_asr.gate import balanced_accuracy, fit_linear, proba, save_gate, summary
from dialect_asr.labels import Labels, ReducedVocab, read_pieces
from dialect_asr.lm import char_line, train_kenlm
from dialect_asr.metrics import paired_bootstrap, score, utt_stats
from dialect_asr.text import norm_bn

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--family", required=True)
ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
args = ap.parse_args()
FAM = load_family(args.family)
OUT = eval_dir(args.family)
OUT.mkdir(parents=True, exist_ok=True)
C = pickle.load(open(eval_dir(FAM["cache"]) / "final_cache.pkl", "rb"))
D, REFS, SPARSE = C["D"], C["REFS"], C["SPARSE"]
K = len(D)
EXPERT = {d: FAM["experts"] + d for d in D}
present = {k[0] for k in SPARSE}
POOLED = [m for m in FAM["pooled"] if m in present]
BASE = ["base"] if "base" in present else []
TUNE_ON = FAM.get("tune_on", "cer")


def log(*a):
    print(*a, flush=True)


labels = Labels(read_pieces())
vocab = ReducedVocab(labels, SPARSE.values())
GREEDY = {k: [labels.greedy(*x) for x in clips] for k, clips in SPARSE.items()}  # (model, dialect, split) -> texts
log(f"family {args.family} | models {[EXPERT[d] for d in D] + POOLED + BASE} | {len(vocab.keep)} labels in use")

# ---------------------------------------------------------------- every model on every dialect
rows = []
for split in ("dev", "test"):
    for name in [EXPERT[d] for d in D] + POOLED + BASE:
        for d in D:
            c, w = score(REFS[(d, split)], GREEDY[(name, d, split)])
            rows.append({"split": split, "model": name, "eval": d, "cer": round(c, 2), "wer": round(w, 2)})
json.dump(rows, open(OUT / "cross_dialect.json", "w"), indent=1)


# ---------------------------------------------------------------- gate
def stacked(split, layer):
    return np.concatenate([C["FEATS"][(d, split)][layer] for d in D])


y = {s: np.concatenate([np.full(len(REFS[(d, s)]), c) for c, d in enumerate(D)]) for s in ("train", "dev", "test")}
if FAM["gate"] == "cache":
    gate_info = {"source": "two-corpus gate of script 12", "variant": C["GATE"]["variant"]}
    gate_prob = {s: np.concatenate([C["ROUTE_P"][f"{d}|{s}"] for d in D]) for s in ("dev", "test")}
else:  # the gate trained on Ben-10 alone; its layer is chosen by 5-fold cross-validation inside Ben-10 train
    rng, folds = np.random.RandomState(42), np.zeros(len(y["train"]), dtype=int)
    for c in range(K):
        idx = np.where(y["train"] == c)[0]
        rng.shuffle(idx)
        for f, part in enumerate(np.array_split(idx, 5)):
            folds[part] = f
    cv = {}
    for i in C["LAYERS"]:
        X = stacked("train", i)
        cv[i] = float(
            np.mean(
                [
                    balanced_accuracy(
                        y["train"][folds == f],
                        proba(fit_linear(X[folds != f], y["train"][folds != f], K), X[folds == f]).argmax(1),
                        K,
                    )
                    for f in range(5)
                ]
            )
        )
        log(f"gate layer {i + 1:2d}: cross-validated balanced accuracy {100 * cv[i]:.2f} %")
    layer = max(cv, key=cv.get)
    gate = fit_linear(stacked("train", layer), y["train"], K)
    save_gate(OUT / "gate_ben10.pt", gate, D, layer + 1)
    gate_info = {"source": "Ben-10 only", "layer": layer + 1, "cv": {str(i + 1): v for i, v in cv.items()}}
    gate_prob = {s: proba(gate, stacked(s, layer)) for s in ("dev", "test")}
ROUTE, CONFIDENCE = {}, {}
for s, p in gate_prob.items():
    gate_info[s] = summary(y[s], p.argmax(1), K)
    log(f"gate {s}: accuracy {100 * gate_info[s]['acc']:.2f} % balanced {100 * gate_info[s]['balanced']:.2f} %")
    start = 0
    for d in D:
        part = p[start : start + len(REFS[(d, s)])]
        ROUTE[(d, s)], CONFIDENCE[(d, s)] = [D[c] for c in part.argmax(1)], part.max(1)
        start += len(part)
json.dump(gate_info, open(OUT / "router.json", "w"), indent=1)

# ---------------------------------------------------------------- language models (train transcripts only)
held = {norm_bn(t) for d in D for s in ("dev", "test") for t in REFS[(d, s)]}


def lm_sentences(lines):
    """Unique, non-empty, and never a dev or test sentence."""
    return list(dict.fromkeys(l for l in lines if l and l not in held))


sentences = {d: lm_sentences(norm_bn(t) for t in REFS[(d, "train")]) for d in D}
sentences["pool"] = lm_sentences(s for d in D for s in sentences[d])
(OUT / "lm").mkdir(exist_ok=True)
LM = {}
for name, lines in sentences.items():
    text = OUT / "lm" / f"{name}_char.txt"
    text.write_text("\n".join(char_line(l, labels.break_symbol) for l in lines) + "\n", encoding="utf-8")
    LM[name] = train_kenlm(text, 6, OUT / "lm" / f"{name}_char_o6")
    log(f"LM {name}: {len(lines)} sentences")

# ---------------------------------------------------------------- beam search in parallel, with a cache on disk
_decoder = {}


def _decode(task):
    from pyctcdecode import build_ctcdecoder

    key, clips = task
    model, d, split, lm, alpha, beta = key
    if (lm, alpha, beta) not in _decoder:
        _decoder.clear()
        _decoder[(lm, alpha, beta)] = build_ctcdecoder(
            vocab.decoder_labels, kenlm_model_path=LM[lm], alpha=alpha, beta=beta
        )
    dec = _decoder[(lm, alpha, beta)]
    return (
        key,
        clips,
        [labels.from_decoder(dec.decode(vocab.dense(*SPARSE[(model, d, split)][i]), beam_width=64)) for i in clips],
    )


MEMO_FILE = eval_dir(FAM["cache"]) / f"decoded_{args.family.removesuffix('_wer').removesuffix('_cer')}.pkl"
MEMO = pickle.load(open(MEMO_FILE, "rb")) if MEMO_FILE.exists() else {}
_saved = [time.time()]


def save_memo():
    tmp = MEMO_FILE.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(MEMO, fh, protocol=4)
    tmp.replace(MEMO_FILE)
    _saved[0] = time.time()


def decode(jobs):
    """jobs: [((model, dialect, split, lm, alpha, beta), clip numbers)]; fills MEMO"""
    tasks = []
    for key, clips in jobs:
        todo = [i for i in clips if i not in MEMO.get(key, {})]
        tasks += [(key, todo[s : s + 8]) for s in range(0, len(todo), 8)]
    if not tasks:
        return
    tasks.sort(key=lambda t: t[0][3:])  # same LM settings together, so workers can reuse their decoder
    with mp.get_context("fork").Pool(args.workers) as pool:
        for key, clips, texts in pool.imap_unordered(_decode, tasks, chunksize=4):
            MEMO.setdefault(key, {}).update(zip(clips, texts))
            if time.time() - _saved[0] > 900:
                save_memo()
    log(f"    decoded {sum(len(c) for _, c in tasks)} clips ({time.strftime('%H:%M:%S')})")


def everything(model, d, split, lm, ab):
    return (model, d, split, lm, *ab), list(range(len(REFS[(d, split)])))


def lm_texts(model, d, split, lm, ab):
    key, clips = everything(model, d, split, lm, ab)
    decode([(key, clips)])
    return [MEMO[key][i] for i in clips]


# ---------------------------------------------------------------- LM weights, tuned on dev
# Grid search over (alpha, beta). When the best point lies on the edge of the grid, the grid grows in that direction.
WIDE = ([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
SMALL = ([0.3, 0.4, 0.5, 0.6, 0.7], [0.0, 0.5, 1.0, 1.5, 2.0])
ALPHA_MAX, BETA_MAX, MAX_GROWTH = 2.0, 5.0, 4
GRID = []


def tune(arm, where, grid, model_of, dialects, lm):
    """Best (alpha, beta) for the dev clips of `dialects`, each decoded by model_of(dialect) with the given LM."""
    A, B, res = sorted(grid[0]), sorted(grid[1]), {}
    refs = [r for d in dialects for r in REFS[(d, "dev")]]
    for _ in range(MAX_GROWTH + 1):
        todo = [(a, b) for a in A for b in B if (a, b) not in res]
        decode([everything(model_of(d), d, "dev", lm, ab) for d in dialects for ab in todo])
        for ab in todo:
            res[ab] = score(refs, [h for d in dialects for h in lm_texts(model_of(d), d, "dev", lm, ab)])
            GRID.append(
                {"arm": arm, "dialect": where, "alpha": ab[0], "beta": ab[1], "cer": res[ab][0], "wer": res[ab][1]}
            )
        a, b = min(res, key=lambda k: res[k][::-1] if TUNE_ON == "wer" else res[k])
        grew = False
        if a == A[-1] and a + (A[-1] - A[-2]) <= ALPHA_MAX:
            A.append(round(a + (A[-1] - A[-2]), 3))
            grew = True
        if a == A[0] and a - (A[1] - A[0]) > 0:
            A.insert(0, round(a - (A[1] - A[0]), 3))
            grew = True
        if b == B[-1] and b + (B[-1] - B[-2]) <= BETA_MAX:
            B.append(round(b + (B[-1] - B[-2]), 3))
            grew = True
        if b == B[0] and b > 0:
            B.insert(0, round(max(0.0, b - (B[1] - B[0])), 3))
            grew = True
        if not grew:
            break
    log(
        f"{arm} {where}: alpha {a} beta {b}, dev CER {res[(a, b)][0]:.2f} WER {res[(a, b)][1]:.2f} ({len(res)} settings)"
    )
    return a, b


FROZEN, RULE = {}, FAM.get("frozen", {})
if RULE:
    FROZEN = json.load(open(eval_dir(RULE["from"]) / "frozen_configs.json"))
    if "only" in RULE:
        FROZEN = {"L1": {k: v for k, v in FROZEN["L1"].items() if k in RULE["only"]}}


def reused(section, model, key, is_expert=False):
    if is_expert and FAM["experts"] and not RULE.get("expert_settings"):
        return None
    v = FROZEN.get(section, {}).get(key.format(RULE.get("rename", {}).get(model, model)))
    if v is not None:
        log(f"{section} {model} {key}: {v} (tuned on the same dev clips by {RULE['from']})")
        return tuple(v)
    return None


L2 = {d: reused("L2", d, "{}", True) or tune("L2 experts", d, WIDE, EXPERT.get, [d], d) for d in D}
L2_POOLED = {
    (m, d): reused("L2_pooled", m, "{}|" + d) or tune(f"L2 {m}", d, SMALL, lambda _, m=m: m, [d], d)
    for m in POOLED
    for d in D
}
L1 = {m: reused("L1", m, "{}") or tune(f"L1 {m}", "all", SMALL, lambda _, m=m: m, D, "pool") for m in BASE + POOLED}
L1["experts"] = reused("L1", "experts", "{}", True) or tune("L1 experts", "all", SMALL, EXPERT.get, D, "pool")

# confidence threshold of the gated system: below it, the clip goes to the pooled adapter
FALLBACK, TAU = "pool5_15k" if "pool5_15k" in POOLED else POOLED[-1], None
best = None
for tau in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01):
    refs, hyps = [], []
    for d in D:
        for i, r in enumerate(ROUTE[(d, "dev")]):
            refs.append(REFS[(d, "dev")][i])
            hyps.append(GREEDY[(EXPERT[r] if CONFIDENCE[(d, "dev")][i] >= tau else FALLBACK, d, "dev")][i])
    c, w = score(refs, hyps)
    GRID.append({"arm": "gate_tau", "tau": tau, "cer": c, "wer": w})
    if best is None or c < best:
        best, TAU = c, tau
json.dump(GRID, open(OUT / "lm_grid_dev.json", "w"), indent=1)
json.dump(
    {
        "gate": {"tau": TAU, "fallback": FALLBACK},
        "L2": L2,
        "L2_pooled": {"|".join(k): v for k, v in L2_POOLED.items()},
        "L1": L1,
        "router": gate_info,
        "beam": 64,
        "lm_order": 6,
    },
    open(OUT / "frozen_configs.json", "w"),
    indent=1,
)


# ---------------------------------------------------------------- systems, settings now fixed
def plan(split, acoustic, lm):
    """Per clip: (model, LM, (alpha, beta)), LM None for greedy.
    acoustic: 'oracle', 'learned', 'gated' or a single model; lm: None, 'L1' (pooled LM), 'L2' (dialect LM)."""
    out = {}
    for d in D:
        out[d] = []
        for i, gate_choice in enumerate(ROUTE[(d, split)]):
            dialect = d if acoustic == "oracle" else gate_choice
            single = acoustic if acoustic not in ("oracle", "learned", "gated") else None
            if acoustic == "gated" and CONFIDENCE[(d, split)][i] < TAU:
                single = FALLBACK
            model = single or EXPERT[dialect]
            if lm is None:
                out[d].append((model, None, None))
            elif lm == "L1":
                out[d].append((model, "pool", L1[single or "experts"]))
            else:
                out[d].append((model, dialect, L2_POOLED[(single, dialect)] if single else L2[dialect]))
    return out


def system_texts(split, acoustic, lm):
    p, need = plan(split, acoustic, lm), {}
    for d in D:
        for i, (model, name, ab) in enumerate(p[d]):
            if name:
                need.setdefault((model, d, split, name, *ab), []).append(i)
    decode(list(need.items()))
    return {
        d: [
            MEMO[(m, d, split, name, *ab)][i] if name else GREEDY[(m, d, split)][i]
            for i, (m, name, ab) in enumerate(p[d])
        ]
        for d in D
    }


FULL = "experts LEARNED + dialect LM (L2) [full system]"
GATED = f"experts CONFIDENCE-GATED (tau={TAU}, fallback {FALLBACK})"
SYSTEMS = [(f"{b} (zero-shot) greedy", b, None) for b in BASE] + [
    (f"{b} (zero-shot) + pooled LM (L1)", b, "L1") for b in BASE
]
for m in POOLED:
    SYSTEMS += [
        (f"{m} greedy", m, None),
        (f"{m} + pooled LM (L1)", m, "L1"),
        (f"{m} + routed dialect LM (LM-only routing)", m, "L2"),
    ]
SYSTEMS += [
    ("experts ORACLE greedy", "oracle", None),
    ("experts LEARNED greedy", "learned", None),
    ("experts ORACLE + pooled LM (L1)", "oracle", "L1"),
    ("experts ORACLE + dialect LM (L2)", "oracle", "L2"),
    (FULL, "learned", "L2"),
    (f"{GATED} greedy", "gated", None),
    (f"{GATED} + dialect LM (L2)", "gated", "L2"),
]
results, stats = [], {}
hyp_file = open(OUT / "test_hyps.jsonl", "w", encoding="utf-8")
for split in ("dev", "test"):
    log(f"\n==== {split} ====")
    for name, acoustic, lm in SYSTEMS:
        H, row = system_texts(split, acoustic, lm), {"split": split, "system": name}
        for d in D:
            c, w = score(REFS[(d, split)], H[d])
            row[f"{d}_cer"], row[f"{d}_wer"] = round(c, 2), round(w, 2)
        c, w = score([r for d in D for r in REFS[(d, split)]], [h for d in D for h in H[d]])
        row["all_cer"], row["all_wer"] = round(c, 2), round(w, 2)
        row["macro_cer"] = round(float(np.mean([row[f"{d}_cer"] for d in D])), 2)
        row["macro_wer"] = round(float(np.mean([row[f"{d}_wer"] for d in D])), 2)
        results.append(row)
        log(
            f"{name:<62} "
            + " ".join(f"{row[f'{d}_cer']:6.2f}" for d in D)
            + f" | all {row['all_cer']:6.2f} / {row['all_wer']:6.2f}"
        )
        if split == "test":
            stats[name] = {d: utt_stats(REFS[(d, split)], H[d]) for d in D}
            for d in D:
                for r, h in zip(REFS[(d, split)], H[d]):
                    hyp_file.write(
                        json.dumps({"system": name, "dialect": d, "ref": r, "hyp": h}, ensure_ascii=False) + "\n"
                    )
hyp_file.close()
json.dump(results, open(OUT / "systems.json", "w"), indent=1)

# ---------------------------------------------------------------- paired bootstrap on test
PAIRS = [("experts ORACLE greedy", f"{b} (zero-shot) greedy") for b in BASE]
PAIRS += [("experts ORACLE greedy", f"{m} greedy") for m in POOLED]
PAIRS += [("experts LEARNED greedy", f"{m} greedy") for m in POOLED]
PAIRS += [(FULL, f"{m} + pooled LM (L1)") for m in POOLED]
PAIRS += [(FULL, f"{m} + routed dialect LM (LM-only routing)") for m in POOLED]
PAIRS += [
    ("experts ORACLE + dialect LM (L2)", "experts ORACLE + pooled LM (L1)"),
    (FULL, "experts ORACLE + dialect LM (L2)"),
    (f"{GATED} + dialect LM (L2)", FULL),
    (f"{GATED} + dialect LM (L2)", f"{FALLBACK} + routed dialect LM (LM-only routing)"),
]
if {"rs12full", "pool5_15k"} <= set(POOLED):
    PAIRS += [
        ("pool5_15k + pooled LM (L1)", "rs12full + pooled LM (L1)"),
        ("pool5_15k greedy", "rs12full greedy"),
        ("pool5_15k + routed dialect LM (LM-only routing)", "rs12full + pooled LM (L1)"),
    ]
rows = []
for a, b in PAIRS:
    for scope in D + ["all"]:
        pair = [(stats[a][d], stats[b][d]) for d in (D if scope == "all" else [scope])]
        lo, hi, p = paired_bootstrap(pair)
        wlo, whi, _ = paired_bootstrap(pair, metric="wer")
        rows.append(
            {
                "A": a,
                "B": b,
                "scope": scope,
                "dCER_lo": round(lo, 2),
                "dCER_hi": round(hi, 2),
                "p_A_not_better": round(p, 4),
                "dWER_lo": round(wlo, 2),
                "dWER_hi": round(whi, 2),
            }
        )
    log(
        f"{a} minus {b}: CER [{rows[-1]['dCER_lo']:+.2f}, {rows[-1]['dCER_hi']:+.2f}] WER [{rows[-1]['dWER_lo']:+.2f}, {rows[-1]['dWER_hi']:+.2f}]"
    )
json.dump(rows, open(OUT / "bootstrap_test.json", "w"), indent=1)
save_memo()
