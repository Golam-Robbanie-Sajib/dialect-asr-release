"""Character KenLM models."""

import os
import subprocess

from .config import lm_tools


def char_line(sentence, break_symbol):
    """'হন ই' -> 'হ ন # ই' (with the break symbol in place of #)."""
    toks = []
    for w in sentence.split():
        toks.extend(list(w))
        toks.append(break_symbol)
    return " ".join(toks[:-1])


def train_kenlm(text_file, order, stem):
    """Writes stem.arpa and stem.bin; returns the path of the binary model."""
    lmplz, build_binary = lm_tools()
    arpa, binary = f"{stem}.arpa", f"{stem}.bin"
    with open(text_file, "rb") as src, open(arpa, "wb") as dst:
        r = subprocess.run(
            [str(lmplz), "-o", str(order), "--discount_fallback", "--skip_symbols"],
            stdin=src,
            stdout=dst,
            stderr=subprocess.PIPE,
        )
    if os.path.getsize(arpa) < 200:
        raise RuntimeError(r.stderr.decode(errors="replace")[-800:])
    subprocess.run([str(build_binary), arpa, binary], check=True, capture_output=True)
    return binary
