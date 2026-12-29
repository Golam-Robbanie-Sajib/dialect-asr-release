"""Dialect codes, folder layout and config files. Every path hangs off one working folder."""

import json
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("DIALECT_ASR_WORK", REPO / "work")).resolve()

# The five dialects the paper's system covers.
DIALECTS = ["ctg", "syl", "hbj", "sdp", "bsl"]
# RegSpeech12 regions that no model in the paper's main system was trained on.
UNSEEN = ["rgp", "nkl", "nrl", "kgj", "cml", "tgl", "nsd"]
NAMES = {
    "ctg": "Chittagong",
    "syl": "Sylhet",
    "hbj": "Habiganj",
    "sdp": "Sandwip",
    "bsl": "Barishal",
    "rgp": "Rangpur",
    "nkl": "Noakhali",
    "nrl": "Narail",
    "kgj": "Kishoreganj",
    "cml": "Comilla",
    "tgl": "Tangail",
    "nsd": "Narsingdi",
}
# Clip counts of the paper's data (after filtering). The scoring scripts refuse to run on anything else.
EXPECTED = {
    "train": {"ctg": 1266, "syl": 2613, "hbj": 846, "sdp": 945, "bsl": 717},
    "dev": {"ctg": 140, "syl": 290, "hbj": 94, "sdp": 104, "bsl": 79},
    "test": {"ctg": 175, "syl": 762, "hbj": 113, "sdp": 130, "bsl": 101},
}

BACKBONE_300M = "omniASR_CTC_300M_v2"
BACKBONE_1B = "omniASR_CTC_1B_v2"
N_ADAPTED = {BACKBONE_300M: 96, BACKBONE_1B: 192}  # self-attention projections that get an adapter


def data_dir(name):
    """Folder that holds version=0/... and language_distribution_0.tsv for one prepared dataset."""
    return WORK / "data" / name / "omniasr_dataset"


def run_dir(name):
    return WORK / "runs" / name


def eval_dir(name):
    return WORK / "eval" / name


def load_runs():
    cfg = yaml.safe_load(open(REPO / "configs" / "runs.yaml", encoding="utf-8"))
    return {name: {**cfg["defaults"], **spec} for name, spec in cfg["runs"].items()}


def load_family(name):
    fams = yaml.safe_load(open(REPO / "configs" / "eval_families.yaml", encoding="utf-8"))
    if name not in fams:
        raise SystemExit(f"unknown family {name!r}; choose one of {sorted(fams)}")
    return fams[name]


def best_checkpoint(run):
    """The saved adapter with the lowest dev WER, ties by dev CER, unless configs/runs.yaml names a step for this run."""
    rows = [r for r in json.load(open(run_dir(run) / f"eval_{run}.json")) if r["set"] == "dev"]
    step = load_runs()[run].get("use_step")
    named = [r for r in rows if r["adapter"].endswith(f"_step_{step}.pt")]
    best = named[0] if named else min(rows, key=lambda r: (r["wer"], r["cer"]))
    return run_dir(run) / best["adapter"]


def lm_tools():
    kenlm = Path(os.environ.get("KENLM_BIN", WORK / "tools" / "kenlm" / "build" / "bin"))
    return kenlm / "lmplz", kenlm / "build_binary"
