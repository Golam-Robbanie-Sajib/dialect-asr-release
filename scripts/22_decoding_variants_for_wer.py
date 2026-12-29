"""CPU. Can decoding close part of the gap between WER and CER? (paragraph on WER in the paper)

    python scripts/22_decoding_variants_for_wer.py          # after script 11 --family ben10_experts

All choices are made on Ben-10 dev by WER; a variant may cost at most 0.5 points of dev CER against A0.
  A0  character 6-gram, weights tuned for CER (the paper's setting)
  A1  character 6-gram, weights tuned for WER
  A2  character 8-gram, weights tuned for WER
  A3  word 3-gram with a lexicon, weights tuned for WER (also without the CER limit)
  A4  the best 16 results of A0 re-ranked with the word 3-gram
Needs KenLM built with KENLM_MAX_ORDER of 8 or more (setup/kenlm.sh). Output: work/eval/decoding_variants.json
"""

import json
import math
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import kenlm
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr.config import eval_dir
from dialect_asr.labels import SPECIAL, Labels, ReducedVocab, read_pieces
from dialect_asr.lm import train_kenlm
from dialect_asr.metrics import score, utt_stats

WORKERS = max(1, (os.cpu_count() or 2) - 1)
SOURCE, LM_DIR = eval_dir("ben10_experts"), eval_dir("decoding_variants_lm")
LM_DIR.mkdir(parents=True, exist_ok=True)
C = pickle.load(open(SOURCE / "final_cache.pkl", "rb"))
D, REFS, SPARSE = C["D"], C["REFS"], C["SPARSE"]
FROZEN = json.load(open(SOURCE / "frozen_configs.json"))
MODELS = {"pool5_15k": lambda d: "pool5_15k", "expert": lambda d: d}
GRID = {
    "char6": ([0.4, 0.6, 0.8, 1.0], [0.5, 1.5, 2.5, 3.5]),
    "char8": ([0.4, 0.6, 0.8, 1.0], [0.5, 1.5, 2.5, 3.5]),
    "word3": ([0.3, 0.5, 0.8, 1.2], [0.0, 1.0, 2.0, 3.0]),
}
CER_ALLOWANCE, RERANK = 0.5, 16

labels = Labels(read_pieces())
vocab = ReducedVocab(labels, [SPARSE[(m(d), d, s)] for m in MODELS.values() for d in D for s in ("dev", "test")])
word_labels = [SPECIAL.get(i, labels.plain[i]) for i in vocab.keep]
LM, LEXICON = {}, {}
for d in D:
    text = SOURCE / "lm" / f"{d}_char.txt"
    words = [" ".join("".join(line.split()).split(labels.break_symbol)) for line in open(text, encoding="utf-8")]
    (LM_DIR / f"{d}_word.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
    LM[("char6", d)] = str(SOURCE / "lm" / f"{d}_char_o6.bin")
    LM[("char8", d)] = train_kenlm(text, 8, LM_DIR / f"{d}_char_o8")
    LM[("word3", d)] = train_kenlm(LM_DIR / f"{d}_word.txt", 3, LM_DIR / f"{d}_word_o3")
    LEXICON[d] = sorted({w for line in words for w in line.split()})
WORD_LM = {d: kenlm.Model(LM[("word3", d)]) for d in D}


def word_text(s):
    for ph in SPECIAL.values():
        s = s.replace(ph, "")
    return " ".join(s.split())


_decoder = {}


def _decode(task):
    from pyctcdecode import build_ctcdecoder

    (m, d, s, kind, a, b, beams), clips = task
    if (kind, d, a, b) not in _decoder:
        _decoder.clear()
        _decoder[(kind, d, a, b)] = (
            build_ctcdecoder(word_labels, kenlm_model_path=LM[(kind, d)], unigrams=LEXICON[d], alpha=a, beta=b)
            if kind == "word3"
            else build_ctcdecoder(vocab.decoder_labels, kenlm_model_path=LM[(kind, d)], alpha=a, beta=b)
        )
    dec, out = _decoder[(kind, d, a, b)], []
    for i in clips:
        x = vocab.dense(*SPARSE[(m, d, s)][i])
        if beams:
            out.append([(labels.from_decoder(y[0]), float(y[-1])) for y in dec.decode_beams(x, beam_width=64)[:RERANK]])
        else:
            y = dec.decode(x, beam_width=64)
            out.append(word_text(y) if kind == "word3" else labels.from_decoder(y))
    return task[0], clips, out


MEMO = {}


def run(keys):
    tasks = [
        (k, list(range(i, min(i + 8, len(REFS[k[1:3]])))))
        for k in dict.fromkeys(keys)
        if k not in MEMO
        for i in range(0, len(REFS[k[1:3]]), 8)
    ]
    if tasks:
        tasks.sort(key=lambda t: (t[0][3], t[0][1], t[0][4], t[0][5]))
        with mp.get_context("fork").Pool(WORKERS) as pool:
            for k, clips, out in pool.imap_unordered(_decode, tasks, chunksize=2):
                MEMO.setdefault(k, {}).update(zip(clips, out))


def texts(m, d, s, kind, ab, beams=False):
    k = (m, d, s, kind, *ab, beams)
    run([k])
    return [MEMO[k][i] for i in range(len(REFS[(d, s)]))]


def wer_cer(d, s, hyps):
    c, w = score(REFS[(d, s)], hyps)
    return w, c


def tune(m, d, kind, cer_limit):
    settings = [(a, b) for a in GRID[kind][0] for b in GRID[kind][1]]
    run([(m, d, "dev", kind, a, b, False) for a, b in settings])
    res = {ab: wer_cer(d, "dev", texts(m, d, "dev", kind, ab)) for ab in settings}
    allowed = {k: v for k, v in res.items() if cer_limit is None or v[1] <= cer_limit}
    return min(allowed, key=allowed.get) if allowed else None


rows, test_texts = [], {}


def record(model, d, arm, setting, hyps):
    for s in ("dev", "test"):
        w, c = wer_cer(d, s, hyps[s])
        rows.append(
            {
                "model": model,
                "dialect": d,
                "arm": arm,
                "split": s,
                "setting": list(setting),
                "wer": round(w, 2),
                "cer": round(c, 2),
            }
        )
    test_texts[(model, arm, d)] = hyps["test"]
    print(f"{model:>9} {d} {arm:<18} test WER {w:.2f} CER {c:.2f}", flush=True)


for name, model_of in MODELS.items():
    for d in D:
        m = model_of(d)
        a0 = tuple(FROZEN["L2"][d] if name == "expert" else FROZEN["L2_pooled"][f"pool5_15k|{d}"])
        limit = wer_cer(d, "dev", texts(m, d, "dev", "char6", a0))[1] + CER_ALLOWANCE
        arms = {
            "A0_c6_cerTuned": ("char6", a0),
            "A1_c6_werTuned": ("char6", tune(m, d, "char6", limit)),
            "A2_c8_werTuned": ("char8", tune(m, d, "char8", limit)),
            "A3_word3": ("word3", tune(m, d, "word3", limit)),
            "A3_word3_noCERcap": ("word3", tune(m, d, "word3", None)),
        }
        for arm, (kind, ab) in arms.items():
            if ab is not None:
                record(name, d, arm, ab, {s: texts(m, d, s, kind, ab) for s in ("dev", "test")})
        beams = {s: texts(m, d, s, "char6", a0, beams=True) for s in ("dev", "test")}

        def rerank(s, lam, mu):
            out = []
            for candidates in beams[s]:
                value = [
                    x[1] + lam * math.log(10) * WORD_LM[d].score(x[0], bos=True, eos=True) + mu * len(x[0].split())
                    for x in candidates
                ]
                out.append(candidates[int(np.argmax(value))][0] if candidates else "")
            return out

        grid = {
            (l, u): wer_cer(d, "dev", rerank("dev", l, u))
            for l in (0.0, 0.1, 0.2, 0.4, 0.8)
            for u in (-1.0, 0.0, 1.0, 2.0)
        }
        grid = {k: v for k, v in grid.items() if v[1] <= limit} or {(0.0, 0.0): grid[(0.0, 0.0)]}
        lam_mu = min(grid, key=grid.get)
        record(name, d, "A4_rescore_word3", lam_mu, {s: rerank(s, *lam_mu) for s in ("dev", "test")})


def pooled(name, arm):
    return np.concatenate([np.stack(utt_stats(REFS[(d, "test")], test_texts[(name, arm, d)]), 1) for d in D]).astype(
        float
    )


result, rng = [], np.random.RandomState(0)
for name in MODELS:
    base = pooled(name, "A0_c6_cerTuned")
    idx = rng.randint(0, len(base), (2000, len(base)))
    for arm in (
        "A0_c6_cerTuned",
        "A1_c6_werTuned",
        "A2_c8_werTuned",
        "A3_word3",
        "A3_word3_noCERcap",
        "A4_rescore_word3",
    ):
        if any((name, arm, d) not in test_texts for d in D):
            continue  # no setting inside the CER limit for at least one dialect
        x = pooled(name, arm)
        diff = 100 * (x[idx, 2].sum(1) / x[idx, 3].sum(1) - base[idx, 2].sum(1) / base[idx, 3].sum(1))
        result.append(
            {
                "model": name,
                "arm": arm,
                "test_WER": round(100 * x[:, 2].sum() / x[:, 3].sum(), 2),
                "test_CER": round(100 * x[:, 0].sum() / x[:, 1].sum(), 2),
                "dWER_vs_A0_CI95": [round(float(np.percentile(diff, q)), 2) for q in (2.5, 97.5)],
            }
        )
        print(result[-1], flush=True)
json.dump({"rows": rows, "summary": result}, open(eval_dir("decoding_variants.json"), "w"), indent=1)
