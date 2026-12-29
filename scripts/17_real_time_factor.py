"""GPU. Time per second of audio for the 300M and 1B encoders with a rank-40 adapter (200 Sylhet test clips, batch 1).

    python scripts/17_real_time_factor.py          # output: work/eval/rtf.json
"""

import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr import acoustic
from dialect_asr.audio import SR, load_split
from dialect_asr.config import BACKBONE_1B, BACKBONE_300M, best_checkpoint, data_dir, eval_dir


def wait():
    if acoustic.DEVICE == "cuda":
        torch.cuda.synchronize()


clips = [w for _, w in load_split(data_dir("regspeech12-test5"), "test_syl")]
random.Random(0).shuffle(clips)
clips = clips[:200]
seconds = sum(len(w) for w in clips) / SR
result = {
    "clips": len(clips),
    "audio_seconds": round(seconds, 1),
    "batch": 1,
    "dtype": "fp32",
    "gpu": torch.cuda.get_device_name(0) if acoustic.DEVICE == "cuda" else "none (CPU)",
}
for name, backbone, run in (("300M", BACKBONE_300M, "matched_pool"), ("1B", BACKBONE_1B, "matched_pool_1b")):
    model = acoustic.load_adapter(acoustic.build(40, backbone=backbone), best_checkpoint(run))
    for w in clips[:5]:
        acoustic.forward(model, [w])
    wait()
    start = time.time()
    for w in clips:
        acoustic.forward(model, [w])
    wait()
    result[f"rtf_{name}_r40"] = (time.time() - start) / seconds
    result[f"params_{name}_frozen_lora"] = [
        sum(p.numel() for n, p in model.named_parameters() if ("lora_" in n) == lora) for lora in (False, True)
    ]
    del model
print(result)
json.dump(result, open(eval_dir("rtf.json"), "w"), indent=1)
