"""CPU. Why WER is so much higher than CER: every word error sorted by its cause.

    python scripts/21_word_error_sources.py ben10_experts

  space       the words match once the spaces are removed ("করি না" and "করিনা")
  unicode     two encodings of the same word
  near_miss1  one character away;  near_miss2  two characters away
  other       further away
Also: how many reference words never occur in the LM text. Output: work/eval/word_error_sources_<family>.json
"""

import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr.config import DIALECTS, eval_dir

# precomposed letters and their two-character spellings; NFC leaves both forms in circulation
SAME = [("\u09df", "\u09af\u09bc"), ("\u09dc", "\u09a1\u09bc"), ("\u09dd", "\u09a2\u09bc"), ("\u09ce", "\u09a4\u09cd")]


def canonical(w):
    w = unicodedata.normalize("NFC", w).replace("\u200c", "").replace("\u200d", "")
    for a, b in SAME:
        w = w.replace(a, b)
    return w[:-1] if w.endswith("\u09cd") else w


def lm_words(folder):
    words = set()
    for d in DIALECTS:
        for line in open(folder / f"{d}_char.txt", encoding="utf-8"):
            toks = line.split()
            mark = next((c for c in ("␄", "¦", "‖", "□") if c in toks), None)
            words.update(w for w in ("".join(toks).split(mark) if mark else ["".join(toks)]) if w)
    return words


def blocks(r, h):
    """Runs of differing words, so that a split or merged word is one block."""
    out, cur = [], None
    for tag, i1, i2, j1, j2 in list(Levenshtein.opcodes(r, h)) + [("equal", len(r), len(r), len(h), len(h))]:
        if tag == "equal":
            if cur:
                out.append(cur)
                cur = None
        else:
            cur = [tag, i1, i2, j1, j2] if cur is None else ["replace", cur[1], i2, cur[3], j2]
    return [(t, r[i1:i2], h[j1:j2]) for t, i1, i2, j1, j2 in out]


def analyse(pairs, vocabulary):
    cause = Counter()
    ce = cn = se = sn = we = wn = oov = oov_errors = 0
    for ref, hyp in pairs:
        ref, hyp = ref.strip(), hyp.strip()
        r, h = ref.split(), hyp.split()
        ce, cn = ce + Levenshtein.distance(ref, hyp), cn + len(ref)
        a, b = ref.replace(" ", ""), hyp.replace(" ", "")
        se, sn = se + Levenshtein.distance(a, b), sn + len(a)
        we, wn = we + Levenshtein.distance(r, h), wn + len(r)
        oov += sum(w not in vocabulary for w in r)
        for tag, R, H in blocks(r, h):
            n, cr, ch = max(len(R), len(H)), [canonical(x) for x in R], [canonical(x) for x in H]
            if "".join(R) == "".join(H) and R != H:
                cause["space"] += n
            elif R and cr == ch:
                cause["unicode"] += n
            elif R and "".join(cr) == "".join(ch):
                cause["space"] += n
            elif tag == "replace" and len(R) == len(H):
                for x, y in zip(cr, ch):
                    cause[
                        {0: "unicode", 1: "near_miss1", 2: "near_miss2"}.get(Levenshtein.distance(x, y), "other")
                    ] += 1
            else:
                cause["other"] += n
            oov_errors += sum(w not in vocabulary for w in R)
    n_errors = sum(cause.values())
    total = max(n_errors, 1)
    forgiven = we - cause["space"] - cause["unicode"]
    return {
        "n_utts": len(pairs),
        "CER": round(100 * ce / cn, 2),
        "CER_space_free": round(100 * se / sn, 2),
        "WER": round(100 * we / wn, 2),
        "word_errors_bucketed": n_errors,
        "buckets_pct_of_word_errors": {k: round(100 * v / total, 1) for k, v in cause.items()},
        "WER_if_space_and_unicode_forgiven": round(100 * forgiven / wn, 2),
        "WER_if_also_near_miss1_fixed": round(100 * (forgiven - cause["near_miss1"]) / wn, 2),
        "ref_word_OOV_rate": round(100 * oov / wn, 2),
        "errors_on_OOV_ref_words_pct": round(100 * oov_errors / total, 1),
    }


def main():
    family = sys.argv[1] if len(sys.argv) > 1 else "ben10_experts"
    vocabulary, rows = lm_words(eval_dir(family) / "lm"), defaultdict(list)
    for line in open(eval_dir(family) / "test_hyps.jsonl", encoding="utf-8"):
        x = json.loads(line)
        rows[x["system"]].append(x)
    result = {}
    for system, part in rows.items():
        result[system] = {"all": analyse([(x["ref"], x["hyp"]) for x in part], vocabulary)}
        for d in sorted({x["dialect"] for x in part}):
            result[system][d] = analyse([(x["ref"], x["hyp"]) for x in part if x["dialect"] == d], vocabulary)
        a = result[system]["all"]
        print(f"{system[:60]:<60} WER {a['WER']:6.2f} {a['buckets_pct_of_word_errors']}")
    json.dump(result, open(eval_dir(f"word_error_sources_{family}.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
