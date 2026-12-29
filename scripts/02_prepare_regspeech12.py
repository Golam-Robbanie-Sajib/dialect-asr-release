"""RegSpeech12: held-out test sets, training clips for the data-matched models and the gate, and one new dialect.

    kaggle datasets download -d mdrezuwanhassan/regspeech12 -p DIR --unzip
    python scripts/02_prepare_regspeech12.py --regspeech12 DIR          # after 01_prepare_ben10.py

Writes under work/data:
  regspeech12-test5    test clips of the five dialects, minus clips that overlap with our Ben-10 data
  regspeech12-unseen7  test clips of the other seven regions
  regspeech12-train5   train clips of the five dialects, minus sentences that occur in a dev or test set
  regspeech12-kgj      the same for Kishoreganj (new-dialect experiment)
"""

import argparse
import bisect
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr.audio import (
    SR,
    envelope,
    iter_split,
    load16k,
    make_row,
    parquet_files,
    read_table,
    write_parquet,
    write_summary,
)
from dialect_asr.config import DIALECTS, EXPECTED, UNSEEN, data_dir
from dialect_asr.text import norm_bn

# The region is read from the file name. Sandwip comes first because it lies in Chittagong district.
REGION = {
    "sdp": ["sandwip", "sondwip", "sandip"],
    "ctg": ["chittagong", "chattogram"],
    "syl": ["sylhet"],
    "hbj": ["habiganj", "hobiganj"],
    "bsl": ["barishal", "barisal"],
    "rgp": ["rangpur"],
    "nkl": ["noakhali"],
    "nrl": ["narail"],
    "kgj": ["kishoreganj", "kishorganj"],
    "cml": ["comilla", "cumilla"],
    "tgl": ["tangail"],
    "nsd": ["narsingdi", "narshingdi", "narsindi"],
}


def region_of(*fields):
    s = " ".join(str(f).lower() for f in fields if f is not None)
    return next((k for k, names in REGION.items() if any(n in s for n in names)), None)


def read_metadata(root):
    """One row per clip: split, region, transcript, path. Reads train/valid/test tables in xlsx or csv form."""
    frames = []
    for m in sorted(list(root.glob("**/*.xlsx")) + list(root.glob("**/*.csv"))):
        df = pd.read_excel(m) if m.suffix == ".xlsx" else pd.read_csv(m)
        split = re.search(r"(train|valid|val|test)", m.name.lower())
        df["split_"] = {"val": "valid"}.get(split.group(1), split.group(1)) if split else None
        frames.append(df)
    table = pd.concat(frames, ignore_index=True)

    def column(*keys):
        return next((c for c in table.columns for k in keys if k in c.lower() and c != "split_"), None)

    c_file, c_text = column("file", "path", "audio", "name"), column("transcri", "text", "sentence")
    c_region = column("region", "district", "dialect")
    assert c_file and c_text, f"no file or transcript column in {list(table.columns)}"
    audio = {p.name: p for p in root.glob("**/*") if p.suffix.lower() in (".wav", ".flac", ".mp3")}
    table["path_"] = [str(audio.get(Path(str(x)).name, "")) for x in table[c_file]]
    table["region_"] = [
        region_of(r[c_region] if c_region else None, r[c_file], r["path_"]) for _, r in table.iterrows()
    ]
    table["text_"] = [norm_bn(t) for t in table[c_text]]
    return table[["split_", "region_", "text_", "path_"]]


def read_clip(row, count):
    if not row["path_"]:
        count["audio missing"] += 1
        return None
    try:
        w = load16k(row["path_"])
    except Exception as error:  # one broken file must not stop the export
        print(f"cannot read {row['path_']}: {error}", flush=True)
        count["unreadable"] += 1
        return None
    if len(w) < SR:
        count["under 1 s"] += 1
        return None
    return w


# ---------------------------------------------------------------- overlap with our Ben-10 train and dev clips
def shingles(text, n=4):
    w = text.split()
    return {" ".join(w[i : i + n]) for i in range(max(0, len(w) - n + 1))}


class Ben10Index:
    """Finds test clips that share a transcript, a recording or long word sequences with Ben-10."""

    def __init__(self):
        self.clips, self.texts, self.shingle = [], set(), defaultdict(set)
        for d in DIALECTS:
            for split in ("train", "dev"):
                for text, w in iter_split(data_dir(f"ben10-{d}"), split):
                    for g in shingles(text):
                        self.shingle[g].add(len(self.clips))
                    self.texts.add(text)
                    self.clips.append((d, len(w) / SR, envelope(w)))
        self.order = sorted(range(len(self.clips)), key=lambda i: self.clips[i][1])
        self.durations = [self.clips[i][1] for i in self.order]

    def reason(self, dialect, text, w):
        if text in self.texts:
            return "same transcript"
        if self.same_recording(dialect, w) >= 0.95:
            return "same recording"
        sh = shingles(text)
        hits = Counter(j for g in sh for j in self.shingle.get(g, ()))
        if hits and max(hits.values()) / len(sh) >= 0.5:
            return "half of the 4-word sequences"
        return None

    def same_recording(self, dialect, w):
        """Highest correlation of 50 Hz loudness envelopes among clips of (nearly) the same length."""
        env, dur, best = envelope(w), len(w) / SR, 0.0
        lo, hi = bisect.bisect_left(self.durations, dur - 0.08), bisect.bisect_right(self.durations, dur + 0.08)
        for j in self.order[lo:hi]:
            d, _, other = self.clips[j]
            n = min(len(env), len(other))
            if d != dialect or n < 25:
                continue
            a, b = env[:n] - env[:n].mean(), other[:n] - other[:n].mean()
            best = max(best, float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9)))
        return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regspeech12", type=Path, required=True, help="unzipped Kaggle download")
    table = read_metadata(ap.parse_args().regspeech12)
    report = {}

    def export(name, split_name, rows, summary):
        write_parquet(
            rows,
            data_dir(name) / f"version=0/corpus=regspeech12/split={split_name}/language=ben_Beng",
            per_file=100_000,
        )
        summary.append(("regspeech12", split_name, len(rows), sum(x["audio_size"] for x in rows) / SR))

    # --- test sets
    index = Ben10Index()
    for name, regions in (("regspeech12-test5", DIALECTS), ("regspeech12-unseen7", UNSEEN)):
        summary = []
        for d in regions:
            rows, count = [], Counter()
            for _, r in table[(table["split_"] == "test") & (table["region_"] == d)].iterrows():
                w = read_clip(r, count)
                if w is None:
                    continue
                if not r["text_"]:
                    count["empty transcript"] += 1
                    continue
                reason = index.reason(d, r["text_"], w) if d in DIALECTS else None
                if reason:
                    count[reason] += 1
                    continue
                rows.append(make_row(r["text_"], w))
            export(name, f"test_{d}", rows, summary)
            report[f"{name}/{d}"] = {"kept": len(rows), "dropped": dict(count)}
            want = EXPECTED["test"].get(d, len(rows))
            print(
                f"{name} {d}: {len(rows)} clips, dropped {dict(count)}"
                + ("" if len(rows) == want else f"  WARNING: the paper has {want}"),
                flush=True,
            )
        write_summary(data_dir(name), summary)

    # --- training clips: no sentence of a Ben-10 dev set or of any RegSpeech12 test region
    held = set(table[table["split_"] == "test"]["text_"])
    for d in DIALECTS:
        for f in parquet_files(data_dir(f"ben10-{d}"), "dev") + parquet_files(
            data_dir("regspeech12-test5"), f"test_{d}"
        ):
            held.update(norm_bn(t) for t in read_table(f, columns=["text"]).column("text").to_pylist())
    for name, regions in (("regspeech12-train5", DIALECTS), ("regspeech12-kgj", ["kgj"])):
        rng, summary = random.Random(42), []
        for d in regions:
            idx = list(table[(table["split_"] == "train") & (table["region_"] == d)].index)
            rng.shuffle(idx)
            rows, count = [], Counter()
            for i in idx:
                r = table.loc[i]
                if not r["text_"]:
                    count["empty transcript"] += 1
                elif r["text_"] in held:
                    count["sentence in a dev or test set"] += 1
                else:
                    w = read_clip(r, count)
                    if w is not None:
                        rows.append(make_row(r["text_"], w))
            export(name, f"train_{d}", rows, summary)
            report[f"{name}/{d}"] = {"available": len(idx), "kept": len(rows), "dropped": dict(count)}
            print(f"{name} {d}: {len(rows)} of {len(idx)} clips, dropped {dict(count)}", flush=True)
        write_summary(data_dir(name), summary)
    json.dump(report, open(data_dir("regspeech12-test5").parents[1] / "regspeech12_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
