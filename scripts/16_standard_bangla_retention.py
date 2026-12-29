"""GPU. Standard Bangla (FLEURS bn_in test) through every Ben-10 adapter: how much does adaptation cost there?

    python scripts/16_standard_bangla_retention.py --fleurs DIR [--public-model model.pt]

Output: work/eval/retention/retain_fleurs.json (retention figures in the text)
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr import acoustic
from dialect_asr.audio import load_fleurs
from dialect_asr.config import DIALECTS, best_checkpoint, eval_dir
from dialect_asr.labels import Labels, read_pieces
from dialect_asr.metrics import score
from dialect_asr.text import norm_bn

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--fleurs", type=Path, required=True)
ap.add_argument("--public-model", type=Path)
args = ap.parse_args()
OUT = eval_dir("retention")
OUT.mkdir(parents=True, exist_ok=True)
items = load_fleurs(args.fleurs, "test", norm_bn)
labels, results = Labels(read_pieces()), {}


def record(name, model):
    c, w = score(
        [t for t, _ in items], [" ".join(labels.greedy(*x).split()) for x in acoustic.score_clips(model, items)]
    )
    results[name] = {"cer": round(c, 2), "wer": round(w, 2)}
    print(f"{name:<24} CER {c:.2f} WER {w:.2f}", flush=True)


rank8, rank40 = acoustic.build(8), acoustic.build(40)
record("base (adapters off)", acoustic.adapters_off(rank8))
record("pooled-15k r40", acoustic.load_adapter(rank40, best_checkpoint("pool_15k")))
record("pooled-3k r40", acoustic.load_adapter(rank40, best_checkpoint("pool_3k")))
for d in DIALECTS:
    record(f"expert {d}", acoustic.load_adapter(rank8, best_checkpoint(f"expert_{d}")))
residual = acoustic.build(8, best_checkpoint("pool_15k"))
for d in DIALECTS:
    record(f"shared+specific {d}", acoustic.load_adapter(residual, best_checkpoint(f"residual_{d}")))
if args.public_model:
    record("rs12full", acoustic.load_full_finetune(args.public_model))
json.dump({"n": len(items), "results": results}, open(OUT / "retain_fleurs.json", "w"), indent=1)
