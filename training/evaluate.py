"""Greedy CER and WER of every saved adapter of a run, on the dev split and its test splits (called by train.py).

    python training/evaluate.py --run matched_residual_ctg

The choice of checkpoint everywhere else (lowest dev WER, ties by dev CER) reads the file written here.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import jiwer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr import acoustic
from dialect_asr.audio import load_split
from dialect_asr.config import UNSEEN, best_checkpoint, data_dir, load_runs, run_dir
from dialect_asr.labels import Labels, read_pieces


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    run = ap.parse_args().run
    spec, out = load_runs()[run], run_dir(run)
    files = sorted(out.glob(f"adapter_{run}_step_*.pt"), key=lambda p: int(re.search(r"step_(\d+)", p.name).group(1)))
    assert files, f"no adapters in {out}"
    shared = best_checkpoint(spec["shared"]) if spec["shared"] else None
    model = acoustic.build(spec["rank"], shared, spec["backbone"])
    labels = Labels(read_pieces())
    sets = {"dev": load_split(data_dir(spec["data"]), "dev")}
    for t in spec["tests"]:
        root = data_dir("regspeech12-unseen7" if t in UNSEEN else "regspeech12-test5")
        sets[f"test_{t}"] = load_split(root, f"test_{t}")
    rows = []
    for f in files:
        acoustic.load_adapter(model, f)
        for name, items in sets.items():
            refs = [t for t, _ in items]
            hyps = [labels.greedy(*x) for x in acoustic.score_clips(model, items)]
            rows.append(
                {
                    "adapter": f.name,
                    "set": name,
                    "n": len(refs),
                    "cer": round(100 * jiwer.cer(refs, hyps), 2),
                    "wer": round(100 * jiwer.wer(refs, hyps), 2),
                    "empty": sum(1 for h in hyps if not h),
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(out / f"eval_{run}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
