"""Audio reading and the parquet layout that omnilingual-asr expects."""

import glob
import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

SR = 16000


def load16k(path):
    """Any audio file as mono 16 kHz float32."""
    import torch
    import torchaudio

    w, sr = sf.read(str(path), dtype="float32", always_2d=True)
    w = torch.from_numpy(w.T.copy()).mean(0, keepdim=True)
    if sr != SR:
        w = torchaudio.functional.resample(w, sr, SR)
    return w.squeeze(0).numpy()


def envelope(w, hop=320):
    """Log loudness of 20 ms steps (50 Hz), used to recognise two copies of one recording."""
    n = len(w) // hop
    if n == 0:
        return np.zeros(1, np.float32)
    return np.log(np.sqrt((w[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-10)).astype(np.float32)


def flac_bytes(w):
    buf = io.BytesIO()
    sf.write(buf, np.asarray(w, dtype=np.float32), SR, format="FLAC")
    return np.frombuffer(buf.getvalue(), dtype=np.int8)


def make_row(text, w):
    # audio_size must be the number of SAMPLES. fairseq2 filters clips on this column against min/max_audio_len;
    # writing the FLAC byte count here silently drops most of the training data.
    return {"text": text, "audio_bytes": flac_bytes(w), "audio_size": int(len(w))}


def write_parquet(rows, folder, prefix="part", per_file=500):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(rows), per_file):
        c = rows[i : i + per_file]
        pq.write_table(
            pa.table(
                {
                    "text": pa.array([x["text"] for x in c], pa.string()),
                    "audio_bytes": pa.array([x["audio_bytes"] for x in c], pa.list_(pa.int8())),
                    "audio_size": pa.array([x["audio_size"] for x in c], pa.int64()),
                }
            ),
            folder / f"{prefix}-{i // per_file:05d}.parquet",
            row_group_size=100,
        )


def write_summary(root, entries):
    """entries: (corpus, split, n_clips, seconds)"""
    with open(root / "language_distribution_0.tsv", "w", encoding="utf-8") as fh:
        fh.write("corpus\tsplit\tlanguage\tn\thours\n")
        for corpus, split, n, sec in entries:
            fh.write(f"{corpus}\t{split}\tben_Beng\t{n}\t{sec / 3600:.4f}\n")


def parquet_files(root, split):
    return sorted(glob.glob(f"{root}/version=0/**/split={split}/**/*.parquet", recursive=True))


def read_table(f, columns=None):
    """The columns stored in the file. pq.read_table would add version=, corpus=, ... from the folder names."""
    return pq.ParquetFile(f).read(columns=columns)


def iter_split(root, split):
    """(text, waveform) in file order, clips of at least one second."""
    for f in parquet_files(root, split):
        t = read_table(f)
        for txt, ab in zip(t.column("text").to_pylist(), t.column("audio_bytes").to_pylist()):
            w, sr = sf.read(io.BytesIO(np.array(ab, dtype=np.int8).tobytes()), dtype="float32")
            assert sr == SR
            if w.ndim > 1:
                w = w.mean(1)
            if len(w) >= SR:
                yield txt, w


def load_split(root, split, limit=None):
    """Clips sorted by length. Every scoring script uses this order, so cached outputs line up."""
    items = []
    for x in iter_split(root, split):
        if limit is not None and len(items) >= limit:
            break
        items.append(x)
    return sorted(items, key=lambda x: len(x[1]))


def load_fleurs(folder, split, norm):
    """FLEURS bn_in (standard Bangla), clips of 1 to 40 seconds, sorted by length."""
    import os
    import tarfile

    text = {}
    for line in open(f"{folder}/{split}.tsv", encoding="utf-8"):
        r = line.rstrip("\n").split("\t")
        if len(r) >= 3:
            text[r[1]] = norm(r[2])
    items = []
    with tarfile.open(f"{folder}/{split}.tar.gz") as tf:
        for m in tf:
            fn = os.path.basename(m.name)
            if not m.isfile() or not text.get(fn):
                continue
            w, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float32")
            if w.ndim > 1:
                w = w.mean(1)
            assert sr == SR
            if SR <= len(w) <= 40 * SR:
                items.append((text[fn], w))
    return sorted(items, key=lambda x: len(x[1]))
