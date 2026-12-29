"""GPU. Runs every Ben-10 model over every dialect's dev and test clips and stores the frame log-probabilities.

    python scripts/10_cache_independent_experts.py

Models: base encoder, pooled adapter after 3,000 and 15,000 steps, five independent experts.
Also stores the gate features of the base encoder. Output: work/eval/ben10_experts/final_cache.pkl
"""

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr import acoustic
from dialect_asr.audio import load_split
from dialect_asr.config import DIALECTS, EXPECTED, best_checkpoint, data_dir, eval_dir
from dialect_asr.labels import Labels, read_pieces, tokenizer_file
from dialect_asr.metrics import score

out = eval_dir("ben10_experts")
out.mkdir(parents=True, exist_ok=True)
audio = {}
for d in DIALECTS:
    audio[(d, "train")] = load_split(data_dir(f"ben10-{d}"), "train")
    audio[(d, "dev")] = load_split(data_dir(f"ben10-{d}"), "dev")
    audio[(d, "test")] = load_split(data_dir("regspeech12-test5"), f"test_{d}")
    for s in ("dev", "test"):
        assert (
            len(audio[(d, s)]) == EXPECTED[s][d]
        ), f"{d}/{s}: {len(audio[(d, s)])} clips, the paper has {EXPECTED[s][d]}"
refs = {k: [t for t, _ in v] for k, v in audio.items()}
labels = Labels(read_pieces())

rank8, rank40 = acoustic.build(8), acoustic.build(40)
feats = {}
for k, items in audio.items():
    feats[k] = acoustic.gate_features(rank8, items)
    print("gate features", k, len(items), flush=True)

models = {d: (rank8, best_checkpoint(f"expert_{d}")) for d in DIALECTS}
models["pool5"] = (rank40, best_checkpoint("pool_3k"))
models["pool5_15k"] = (rank40, best_checkpoint("pool_15k"))
models["base"] = (rank8, None)
sparse, greedy = {}, {}
for name, (model, path) in models.items():
    acoustic.load_adapter(model, path) if path else acoustic.adapters_off(model)
    for d in DIALECTS:
        for s in ("dev", "test"):
            sparse[(name, d, s)] = acoustic.score_clips(model, audio[(d, s)])
            greedy[f"{name}|{d}|{s}"] = score(refs[(d, s)], [labels.greedy(*x) for x in sparse[(name, d, s)]])
            print(
                f"{name:>10} {d}/{s} greedy CER {greedy[f'{name}|{d}|{s}'][0]:.2f} WER {greedy[f'{name}|{d}|{s}'][1]:.2f}",
                flush=True,
            )

with open(out / "final_cache.pkl", "wb") as fh:
    pickle.dump(
        {
            "D": DIALECTS,
            "LAYERS": acoustic.GATE_LAYERS,
            "REFS": refs,
            "FEATS": feats,
            "SPARSE": sparse,
            "GREEDY": greedy,
            "TOKENIZER": tokenizer_file(),
            "NAME_MAP": {n: str(p) if p else "base model" for n, (_, p) in models.items()},
        },
        fh,
        protocol=4,
    )
print("wrote", out / "final_cache.pkl")
