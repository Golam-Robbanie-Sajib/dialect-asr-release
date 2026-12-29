"""Ben-10: five regions, 90/10 train/dev split, exported in the layout omnilingual-asr reads.

    python scripts/01_prepare_ben10.py                       # downloads bengaliAI/Ben-10 from Hugging Face
    python scripts/01_prepare_ben10.py --ben10 /path/to/copy

Writes work/data/ben10-<dialect> and the pooled work/data/ben10-pool5.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr.audio import SR, load16k, make_row, write_parquet, write_summary
from dialect_asr.config import DIALECTS, EXPECTED, WORK, data_dir
from dialect_asr.text import norm_bn

SEED, DEV_FRACTION = 42, 0.1
MIN_SECONDS = {"train": 2, "dev": 3}
DISTRICT = {
    "ctg": ["chittagong", "chattogram", "ctg"],
    "syl": ["sylhet"],
    "hbj": ["habiganj", "hobiganj"],
    "sdp": ["sandwip", "sondwip", "sandip"],
    "bsl": ["barishal", "barisal"],
}


def dialect_of(district):
    s = str(district).lower().strip()
    return next((d for d, names in DISTRICT.items() if any(n in s for n in names)), None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ben10", type=Path, help="local copy of bengaliAI/Ben-10 (downloaded when left out)")
    args = ap.parse_args()
    root = args.ben10
    if root is None:
        from huggingface_hub import snapshot_download

        root = WORK / "downloads" / "ben10"
        snapshot_download(
            repo_id="bengaliAI/Ben-10", repo_type="dataset", local_dir=str(root), allow_patterns=["train/**"]
        )
    table = pd.read_csv(sorted(root.glob("train/**/train.csv"))[0])
    table["dialect"] = table["district"].map(dialect_of)
    audio = {p.name: p for p in root.glob("train/**/*") if p.suffix.lower() in (".wav", ".flac", ".mp3")}

    pooled = {"dev": [], "train": []}
    for d in DIALECTS:
        sub = table[table["dialect"] == d].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        n_dev = max(1, int(len(sub) * DEV_FRACTION))
        summary = []
        for split, part in (("dev", sub.iloc[:n_dev]), ("train", sub.iloc[n_dev:])):
            rows, dropped = [], Counter()
            for _, r in part.iterrows():
                path = audio.get(str(r["file_name"]).strip())
                try:
                    w = load16k(path) if path else None
                except Exception as error:  # one broken file must not stop the export
                    print(f"cannot read {path}: {error}", flush=True)
                    w = None
                text = norm_bn(r["transcripts"])
                if w is None:
                    dropped["audio missing or unreadable"] += 1
                elif len(w) < MIN_SECONDS[split] * SR:
                    dropped["too short"] += 1
                elif not text:
                    dropped["empty transcript"] += 1
                else:
                    rows.append(make_row(text, w))
            write_parquet(rows, data_dir(f"ben10-{d}") / f"version=0/corpus=ben10/split={split}/language=ben_Beng")
            write_parquet(rows, data_dir("ben10-pool5") / f"version=0/corpus=ben10/split={split}/language=ben_Beng", d)
            seconds = sum(x["audio_size"] for x in rows) / SR
            summary.append(("ben10", split, len(rows), seconds))
            pooled[split].append((len(rows), seconds))
            note = "" if len(rows) == EXPECTED[split][d] else f"  WARNING: the paper has {EXPECTED[split][d]}"
            print(f"{d} {split}: {len(rows)} clips, {seconds / 3600:.2f} h, dropped {dict(dropped)}{note}", flush=True)
        write_summary(data_dir(f"ben10-{d}"), summary)
    write_summary(
        data_dir("ben10-pool5"),
        [("ben10", s, sum(n for n, _ in v), sum(sec for _, sec in v)) for s, v in pooled.items()],
    )


if __name__ == "__main__":
    main()
