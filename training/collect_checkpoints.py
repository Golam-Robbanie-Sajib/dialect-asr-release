"""Take the adapter tensors out of fairseq2's checkpoints and write the training curve (called by train.py)."""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr.config import run_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    run = ap.parse_args().run
    out = run_dir(run)
    found = 0
    for ck in sorted(glob.glob(f"{out}/checkpoints/ws_*/checkpoints/step_*/")):
        state = {}
        for f in sorted(glob.glob(f"{ck}/model/**/*.pt", recursive=True)):
            obj = torch.load(f, map_location="cpu", weights_only=False)  # files this machine has just written
            if isinstance(obj, dict):
                state.update(obj.get("model", obj))
        # shared_A / shared_B are the frozen adapter of another run and are not saved again
        adapter = {k: v for k, v in state.items() if "lora_" in k and torch.is_tensor(v)}
        if adapter:
            step = os.path.basename(ck.rstrip("/"))
            torch.save(adapter, out / f"adapter_{run}_{step}.pt")
            print(f"{step}: {len(adapter)} tensors, {sum(v.numel() for v in adapter.values()):,} parameters")
            found += 1
    if not found:
        raise SystemExit("no adapter tensors found in the checkpoints")

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    curve = {}
    for d in sorted(glob.glob(f"{out}/checkpoints/ws_*/tb/*")):
        ea = EventAccumulator(d, size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            curve.setdefault(os.path.basename(d), {})[tag] = [(e.step, round(e.value, 4)) for e in ea.Scalars(tag)]
    json.dump(curve, open(out / "curve.json", "w"), indent=1)


if __name__ == "__main__":
    main()
