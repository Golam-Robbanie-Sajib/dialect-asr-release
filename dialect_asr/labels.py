"""Output labels of the tokenizer, greedy decoding, and the label set used with the character LMs."""

import glob
import json
import os

import numpy as np

SPECIAL = {1: "\u0001", 2: "\u0002", 3: "\u0003"}  # placeholders for the special tokens, removed after decoding
WORD_START = "▁"


def tokenizer_file():
    """SentencePiece file of omniASR_tokenizer_written_v2 (downloaded by fairseq2 on first use)."""
    env = os.environ.get("OMNIASR_TOKENIZER")
    if env:
        return env
    hits = [
        f
        for f in glob.glob(os.path.expanduser("~/.cache/fairseq2/assets/**/*written_v2*"), recursive=True)
        if os.path.isfile(f)
    ]
    if not hits:
        from fairseq2.data.tokenizers import load_tokenizer

        load_tokenizer("omniASR_tokenizer_written_v2")
        return tokenizer_file()
    return sorted(hits)[0]


def read_pieces(path=None):
    path = path or tokenizer_file()
    if str(path).endswith(".json"):
        return json.load(open(path, encoding="utf-8"))
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor()
    sp.load(str(path))
    return [sp.id_to_piece(i) for i in range(sp.get_piece_size())]


class Labels:
    """Id 0 is the CTC blank, ids 1 to 3 are special tokens, id 4 is the space."""

    def __init__(self, pieces):
        self.pieces = pieces
        self.plain = [p.replace(WORD_START, " ") for p in pieces]
        for i in range(4):
            self.plain[i] = ""
        assert self.plain[4] == " ", repr(self.plain[4])
        # pyctcdecode in word-piece mode: every label starts with U+2581, the space becomes a visible word-break symbol,
        # so a KenLM over single characters sees exactly the units it was trained on.
        full = [SPECIAL.get(i, p) for i, p in enumerate(self.plain)]
        full[0] = ""
        self.break_symbol = next(c for c in ("␄", "¦", "‖", "□") if c not in set(full))
        full[4] = self.break_symbol
        self.decoder = ["" if s == "" else WORD_START + s for s in full]
        assert self.decoder.count("") == 1 and len(set(self.decoder)) == len(self.decoder)

    def greedy(self, ids, sub):
        """Best path: most likely label per frame, repeats merged, blanks removed."""
        return self.collapse(ids[sub.astype(np.float32).argmax(1)])

    def collapse(self, frames):
        keep = np.concatenate(([True], frames[1:] != frames[:-1]))
        return "".join(self.plain[i] for i in frames[keep] if self.plain[i]).strip()

    def from_decoder(self, s):
        for ph in SPECIAL.values():
            s = s.replace(ph, "")
        s = "".join(ch for ch in s if not ch.isspace())
        return s.replace(WORD_START, "").replace(self.break_symbol, " ").strip()


class ReducedVocab:
    """Only the labels that occur in the cached outputs; makes beam search fast without changing its result."""

    def __init__(self, labels, sparse_outputs):
        keep = set(range(5))
        for clips in sparse_outputs:
            for ids, _ in clips:
                keep.update(ids.tolist())
        self.keep = np.array(sorted(keep), dtype=np.int32)
        self.pos = np.full(len(labels.pieces), -1, dtype=np.int64)
        self.pos[self.keep] = np.arange(len(self.keep))
        self.decoder_labels = [labels.decoder[i] for i in self.keep]

    def dense(self, ids, sub):
        m = np.full((sub.shape[0], len(self.keep)), -100.0, dtype=np.float32)
        m[:, self.pos[ids]] = sub.astype(np.float32)
        return m
