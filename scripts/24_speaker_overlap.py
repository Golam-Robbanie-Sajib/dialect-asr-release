"""GPU for the embeddings, CPU for the rest. Do the gains hold on test clips whose speaker is unlikely to be in training?

    pip install speechbrain==1.0.3 "huggingface_hub<1.0"
    python scripts/24_speaker_overlap.py          # after script 11 for the families below

The corpora have no speaker labels. Each test clip is compared (ECAPA-TDNN, cosine) with every training clip of its own
region; it is marked "likely seen" when its best match exceeds the 99th percentile of the best matches that test clips
reach against OTHER regions. Table 8 repeats the comparison on the clips that are not marked.
Output: work/eval/speaker_overlap/results.json. Embeddings and per-clip marks stay local: they describe real speakers.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr.audio import SR, iter_split, load_split
from dialect_asr.config import DIALECTS, data_dir, eval_dir
from dialect_asr.metrics import utt_stats
from dialect_asr.text import norm_bn

OUT = eval_dir("speaker_overlap")
OUT.mkdir(parents=True, exist_ok=True)
FAMILIES = ["ben10_experts", "ben10_residual", "matched_300m", "matched_1b_cer"]
RATES = [0.005, 0.01, 0.05]
MAX_SECONDS = 30
_encoder = []


def embed(w):
    import torch

    if not _encoder:
        import torchaudio

        if not hasattr(torchaudio, "list_audio_backends"):  # speechbrain 1.0.3 asks for it; newer torchaudio dropped it
            torchaudio.list_audio_backends = lambda: ["soundfile"]
        from speechbrain.inference.speaker import EncoderClassifier

        _encoder.append(
            EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=str(OUT / "ecapa"),
                run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
            )
        )
    with torch.no_grad():
        e = _encoder[0].encode_batch(torch.from_numpy(w).unsqueeze(0)).squeeze()
        return torch.nn.functional.normalize(e, dim=0).cpu().numpy().astype(np.float32)


def embeddings(name, clips, halves=False):
    """Embedding of every clip (first 30 s); with halves=True also of its first and second half."""
    path = OUT / f"embeddings_{name}.npz"
    if not path.exists():
        whole, first, second = [], [], []
        for _, w in clips():
            w = w[: MAX_SECONDS * SR]
            whole.append(embed(w))
            if halves:
                first.append(embed(w[: len(w) // 2]))
                second.append(embed(w[len(w) // 2 :]))
        np.savez(
            path, whole=np.stack(whole), **({"first": np.stack(first), "second": np.stack(second)} if halves else {})
        )
    return np.load(path)


test = {
    d: embeddings(f"test_{d}", lambda d=d: load_split(data_dir("regspeech12-test5"), f"test_{d}"), halves=True)
    for d in DIALECTS
}
train = {
    d: np.concatenate(
        [
            embeddings(f"ben10_{d}", lambda d=d: iter_split(data_dir(f"ben10-{d}"), "train"))["whole"],
            embeddings(f"rs12_{d}", lambda d=d: iter_split(data_dir("regspeech12-train5"), f"train_{d}"))["whole"],
        ]
    )
    for d in DIALECTS
}
best = {d: (test[d]["whole"] @ train[d].T).max(1) for d in DIALECTS}
null = np.concatenate(
    [(test[d]["whole"] @ np.concatenate([train[o] for o in DIALECTS if o != d]).T).max(1) for d in DIALECTS]
)
same = np.concatenate([(test[d]["first"] * test[d]["second"]).sum(1) for d in DIALECTS])
threshold = {r: float(np.quantile(null, 1 - r)) for r in RATES}
report = {
    "n_train": {d: len(train[d]) for d in DIALECTS},
    "threshold_max_stat": threshold,
    "same_speaker_halves": {
        "median": float(np.median(same)),
        "recall_at_thr": {str(r): float((same > t).mean()) for r, t in threshold.items()},
    },
    "flagged": {
        str(r): {
            **{d: int((best[d] > t).sum()) for d in DIALECTS},
            "all": int(sum((best[d] > t).sum() for d in DIALECTS)),
        }
        for r, t in threshold.items()
    },
    "rescored": {},
    "bootstrap": {},
}
print("likely seen:", report["flagged"])

per_clip = {}
for family in FAMILIES:
    path = eval_dir(family) / "test_hyps.jsonl"
    if not path.exists():
        continue
    rows = defaultdict(lambda: defaultdict(list))
    for line in open(path, encoding="utf-8"):
        x = json.loads(line)
        rows[x["system"]][x["dialect"]].append((norm_bn(x["ref"]), norm_bn(x["hyp"])))
    for system, by_dialect in rows.items():
        assert all(len(by_dialect[d]) == len(best[d]) for d in DIALECTS)
        pairs = [p for d in DIALECTS for p in by_dialect[d]]
        per_clip[(family, system)] = utt_stats([r for r, _ in pairs], [h for _, h in pairs])
scores = np.concatenate([best[d] for d in DIALECTS])
subsets = {"all": np.ones(len(scores), bool), **{f"unseen_fpr{r}": scores <= t for r, t in threshold.items()}}
for (family, system), (ce, cn, we, wn) in per_clip.items():
    report["rescored"][f"{family} | {system}"] = {
        k: [round(100 * ce[m].sum() / cn[m].sum(), 2), round(100 * we[m].sum() / wn[m].sum(), 2), int(m.sum())]
        for k, m in subsets.items()
    }
for family in FAMILIES:
    for a, b in [
        ("experts LEARNED greedy", "pool5_15k greedy"),
        ("experts ORACLE greedy", "pool5_15k greedy"),
        ("experts LEARNED + dialect LM (L2) [full system]", "pool5_15k + pooled LM (L1)"),
    ]:
        if (family, a) not in per_clip:
            continue
        ea, eb, n = per_clip[(family, a)][0], per_clip[(family, b)][0], per_clip[(family, a)][1]
        for name in ("all", "unseen_fpr0.01"):
            idx, rng, diffs = np.where(subsets[name])[0], np.random.default_rng(42), []
            for _ in range(2000):
                s = idx[rng.integers(0, len(idx), len(idx))]
                diffs.append(100 * (ea[s].sum() - eb[s].sum()) / n[s].sum())
            report["bootstrap"][f"{family} | {a}  MINUS  {family} | {b} [{name}]"] = [
                round(100 * (ea[idx].sum() - eb[idx].sum()) / n[idx].sum(), 2),
                *(round(float(np.percentile(diffs, q)), 2) for q in (2.5, 97.5)),
                len(idx),
            ]
json.dump(report, open(OUT / "results.json", "w"), indent=1, ensure_ascii=False)
