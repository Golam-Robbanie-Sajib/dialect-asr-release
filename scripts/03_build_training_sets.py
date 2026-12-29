"""Training sets that mix the two corpora.

    python scripts/03_build_training_sets.py        # after 01 and 02

  matched-<dialect>, matched-pool5   Ben-10 train + RegSpeech12 train; dev stays the Ben-10 dev set
  add-kgj                            Kishoreganj from RegSpeech12 train, 90 % train and 10 % dev
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr.audio import SR, parquet_files, read_table, write_summary
from dialect_asr.config import DIALECTS, data_dir


def size(root, split):
    t = pa.concat_tables([read_table(f, columns=["audio_size"]) for f in parquet_files(root, split)])
    return t.num_rows, pc.sum(t.column("audio_size")).as_py() / SR


def matched(base, name, dialects):
    src, dst = data_dir(base), data_dir(name)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    train = Path(parquet_files(dst, "train")[0]).parent
    for d in dialects:
        for f in parquet_files(data_dir("regspeech12-train5"), f"train_{d}"):
            shutil.copy(f, train / f"part-rs12-{d}-{Path(f).name}")
    write_summary(dst, [("ben10", s, *size(dst, s)) for s in ("dev", "train")])
    print(name, {s: size(dst, s)[0] for s in ("train", "dev")}, flush=True)


def new_dialect(d="kgj"):
    dst = data_dir(f"add-{d}")
    if dst.exists():
        shutil.rmtree(dst)
    t = pa.concat_tables([read_table(f) for f in parquet_files(data_dir(f"regspeech12-{d}"), f"train_{d}")])
    order = np.random.RandomState(42).permutation(t.num_rows)
    n_dev = max(30, t.num_rows // 10)
    for split, idx in (("dev", order[:n_dev]), ("train", order[n_dev:])):
        folder = dst / f"version=0/corpus=regspeech12/split={split}/language=ben_Beng"
        folder.mkdir(parents=True, exist_ok=True)
        pq.write_table(t.take(pa.array(np.sort(idx))), folder / "part-00000.parquet", row_group_size=100)
    write_summary(dst, [("regspeech12", s, *size(dst, s)) for s in ("dev", "train")])
    print(f"add-{d}", {s: size(dst, s)[0] for s in ("train", "dev")}, flush=True)


if __name__ == "__main__":
    matched("ben10-pool5", "matched-pool5", DIALECTS)
    for dialect in DIALECTS:
        matched(f"ben10-{dialect}", f"matched-{dialect}", [dialect])
    new_dialect()
