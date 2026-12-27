"""GPU. Scores the data-matched shared + residual system (300M or 1B) with the gate fitted by script 12.

    python scripts/13_cache_matched_family.py --size 300m
    python scripts/13_cache_matched_family.py --size 1b

Output: work/eval/matched_300m or matched_1b / final_cache.pkl. Inside the cache (and in the result files made from it)
the models keep the names of the Ben-10 system: pool5_15k = the data-matched shared adapter, ss_<dialect> = its residual
adapters, routed_ss = residual adapters picked by the gate. NAME_MAP.json lists the adapter file behind each name.
The 1B system uses the same gate, fitted on the 300M encoder.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr import acoustic
from dialect_asr.audio import load_split
from dialect_asr.config import (BACKBONE_1B, BACKBONE_300M, DIALECTS as D, UNSEEN, best_checkpoint, data_dir, eval_dir)
from dialect_asr.labels import Labels, read_pieces
from dialect_asr.metrics import score

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--size", required=True, choices=["300m", "1b"])
size = ap.parse_args().size
suffix, backbone = ("", BACKBONE_300M) if size == "300m" else ("_1b", BACKBONE_1B)
out = eval_dir(f"matched_{size}")
out.mkdir(parents=True, exist_ok=True)
C = pickle.load(open(eval_dir("ben10_residual") / "final_cache.pkl", "rb"))
REFS = C["REFS"]
# keep only the base model and the public model; everything trained on Ben-10 alone is replaced
SPARSE = C["SPARSE"] = {k: v for k, v in C["SPARSE"].items() if k[0] in ("base", "rs12full")}
GREEDY = C["GREEDY"] = {k: v for k, v in C["GREEDY"].items() if k.split("|")[0] in ("base", "rs12full")}
labels = Labels(read_pieces())
audio = {}
for d in D:
    audio[(d, "dev")] = load_split(data_dir(f"ben10-{d}"), "dev")
    audio[(d, "test")] = load_split(data_dir("regspeech12-test5"), f"test_{d}")
for u in UNSEEN:
    audio[(u, "test")] = load_split(data_dir("regspeech12-unseen7"), f"test_{u}")
for k, items in audio.items():
    assert [t for t, _ in items] == REFS[k], f"{k} differs from the cache"


def put(name, key, clips):
    SPARSE[(name,) + key] = clips
    GREEDY["|".join((name,) + key)] = c, w = score(REFS[key], [labels.greedy(*x) for x in clips])
    print(f"{name:>10} {key[0]}/{key[1]} greedy CER {c:.2f} WER {w:.2f}", flush=True)


shared = best_checkpoint(f"matched_pool{suffix}")
adapters = {d: best_checkpoint(f"matched_residual_{d}{suffix}") for d in D}
model = acoustic.load_adapter(acoustic.build(40, backbone=backbone), shared)
for key, items in audio.items():
    put("pool5_15k", key, acoustic.score_clips(model, items))
del model
model = acoustic.build(8, shared, backbone)
for d in D:
    acoustic.load_adapter(model, adapters[d])
    for e in D:
        for s in ("dev", "test"):
            put(f"ss_{d}", (e, s), acoustic.score_clips(model, audio[(e, s)]))
for u in UNSEEN:
    key = (u, "test")
    route, clips = np.asarray(C["ROUTE_P"][f"{u}|test"]).argmax(1), [None] * len(audio[key])
    for c, d in enumerate(D):
        idx = [i for i in range(len(route)) if route[i] == c]
        if idx:
            acoustic.load_adapter(model, adapters[d])
            for i, x in zip(idx, acoustic.score_clips(model, [audio[key][i] for i in idx])):
                clips[i] = x
    put("routed_ss", key, clips)

C["NAME_MAP"] = {"base": "base model (300M)", "rs12full": "cykyy/bn-regional-asr-300m", "pool5_15k": str(shared),
                 **{f"ss_{d}": str(p) for d, p in adapters.items()}, "routed_ss": "ss_<dialect> picked by the gate"}
json.dump(C["NAME_MAP"], open(out / "NAME_MAP.json", "w"), indent=1)
json.dump({k: list(v) for k, v in GREEDY.items()}, open(out / "greedy.json", "w"), indent=0)
with open(out / "final_cache.pkl", "wb") as fh:
    pickle.dump(C, fh, protocol=4)
print("wrote", out / "final_cache.pkl")
