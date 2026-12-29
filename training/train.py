"""Train one adapter run from configs/runs.yaml, then score every kept checkpoint.

    python training/train.py --run pool_15k
    python training/train.py --run pool_15k --prepare-only     # write the config files without training

Needs the environment from setup/training_env.sh. Results go to work/runs/<run>/:
adapter_<run>_step_<N>.pt (best and last checkpoint), eval_<run>.json, curve.json, train.yaml, train.log
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr.config import N_ADAPTED, WORK, best_checkpoint, data_dir, load_runs, run_dir

HERE = Path(__file__).resolve().parent
OMNI = Path(os.environ.get("OMNILINGUAL_ASR", WORK / "tools" / "omnilingual-asr"))
RECIPE = OMNI / "workflows/recipes/wav2vec2/asr/recipe.py"
WER = OMNI / "workflows/recipes/wav2vec2/asr/wer_calculator.py"
CARDS = OMNI / "src/omnilingual_asr/cards/datasets"
DATASET_CARD = "dialect_asr_run"

CONFIG = """model:
  name: "{backbone}"

dataset:
  name: "{card}"
  train_split: "train"
  valid_split: "dev"
  storage_mode: "MIXTURE_PARQUET"
  task_mode: "ASR"
  mixture_parquet_storage_config:
    dataset_summary_path: "{data}/language_distribution_0.tsv"
    beta_corpus: 1.0
    beta_language: 1.0
    fragment_loading:
      cache: True
  asr_task_config:
    min_audio_len: 48_000
    max_audio_len: 481_000
    max_num_elements: {max_num_elements}
    batch_size: {batch_size}
    normalize_audio: true
    example_shuffle_window: 1
    batch_shuffle_window: 1

tokenizer:
  name: "omniASR_tokenizer_written_v2"

optimizer:
  config:
    lr: 5e-05

trainer:
  mixed_precision:
    dtype: "torch.bfloat16"
  grad_accumulation:
    num_batches: {grad_accumulation}
  freeze_encoder_for_n_steps: 999_999

regime:
  num_steps: {steps}
  validate_after_n_steps: 0
  validate_every_n_steps: {validate_every}
  checkpoint_after_n_steps: 0
  checkpoint_every_n_steps: {validate_every}
  keep_last_n_checkpoints: 1
  score_metric: "wer"
  keep_best_n_checkpoints: 1
  publish_metrics_after_n_steps: 0
  publish_metrics_every_n_steps: 100

common:
  seed: {seed}
"""


def original(path):
    """Text of an upstream file as it was before the first patch."""
    keep = path.with_suffix(path.suffix + ".orig")
    if not keep.exists():
        shutil.copy(path, keep)
    return keep.read_text()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(
            "omnilingual-asr has changed: use the commit pinned in setup/training_env.sh.\nMissing:\n" + old
        )
    return text.replace(old, new)


def patch_recipe(spec, shared, init):
    """Attach the adapters in omnilingual-asr's fine-tuning recipe."""
    text = original(RECIPE) + (HERE / "recipe_extension.py").read_text()
    anchor = "        freeze_parameters(asr_module.encoder_frontend.feature_extractor)\n"
    call = (
        f"\n        _apply_lora(asr_module, r={spec['rank']}, expect={N_ADAPTED[spec['backbone']]}, "
        f"shared={str(shared) if shared else None!r}, init={str(init) if init else None!r})\n"
    )
    text = replace_once(text, anchor, anchor + call)
    unit = "        unit = {}(\n            criterion, config.trainer.freeze_encoder_for_n_steps\n        )"
    text = replace_once(text, unit.format("Wav2Vec2AsrTrainUnit"), unit.format("LoRATrainUnit"))
    RECIPE.write_text(text)
    # A clip whose greedy output is all blanks gives an empty hypothesis, which fairseq2 rejects during validation.
    add = "            hyp_seqs.append(hyp_seq)\n"
    guard = (
        "            if hyp_seq.numel() == 0:\n"
        "                hyp_seq = logits.new_full((1,), self._pad_idx).long()\n"
    )
    WER.write_text(replace_once(original(WER), add, guard + add))


def main():
    runs = load_runs()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, choices=sorted(runs), metavar="NAME", help="a run in configs/runs.yaml")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    spec, out, data = runs[args.run], run_dir(args.run), data_dir(runs[args.run]["data"])
    if (out / f"eval_{args.run}.json").exists():
        print(f"{args.run} is finished: {out}")
        return
    shared = best_checkpoint(spec["shared"]) if spec["shared"] else None
    init = best_checkpoint(spec["init"]) if spec["init"] else None
    out.mkdir(parents=True, exist_ok=True)

    CARDS.mkdir(parents=True, exist_ok=True)
    (CARDS / f"{DATASET_CARD}.yaml").write_text(
        f"name: {DATASET_CARD}\ndataset_family: mixture_parquet_asr_dataset\ndataset_config:\n"
        f"  data: {data}/version=0\ntokenizer_ref: omniASR_tokenizer_written_v2\n"
    )
    (CARDS / "example_dataset.yaml").unlink(missing_ok=True)
    patch_recipe(spec, shared, init)
    config = out / "train.yaml"
    config.write_text(CONFIG.format(card=DATASET_CARD, **{**spec, "data": data}))
    print(f"run {args.run}: {spec}\nshared adapter: {shared}\nstarting adapter: {init}\nconfig: {config}")
    if args.prepare_only:
        return

    ckpt = out / "checkpoints"
    cmd = [sys.executable, "-m", "workflows.recipes.wav2vec2.asr", str(ckpt), "--config-file", str(config)]
    with open(out / "train.log", "w") as log:
        p = subprocess.Popen(
            cmd,
            cwd=OMNI,
            env=dict(os.environ, OUTPUT_DIR=str(ckpt)),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        for line in p.stdout:
            log.write(line)
            log.flush()
            if any(k in line for k in ("[LoRA]", "rror", "Traceback", "tep")):
                print(line.rstrip()[-300:], flush=True)
    if p.wait() != 0:
        raise SystemExit(f"training failed, see {out / 'train.log'}")
    subprocess.run([sys.executable, str(HERE / "collect_checkpoints.py"), "--run", args.run], check=True)
    subprocess.run([sys.executable, str(HERE / "evaluate.py"), "--run", args.run], check=True)
    shutil.rmtree(ckpt)  # full checkpoints hold the whole encoder; the adapters are already saved


if __name__ == "__main__":
    main()
