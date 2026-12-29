"""CPU. What kind of character and word errors remain (Table 9).

    python scripts/20_error_analysis.py matched_300m matched_1b_cer      # families scored by script 11

Output: work/eval/error_analysis.json
"""

import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr.config import eval_dir

SYSTEMS = ("greedy", "+ pooled LM (L1)", "full system")
HASANTA = "\u09cd"
VOWEL_SIGNS = {chr(c) for c in range(0x09BE, 0x09CD)} | {"\u0981", "\u0982", "\u0983", "\u09d7"}
BINS = ((40, "<40"), (80, "40-80"), (120, "80-120"), (10**9, ">=120"))


def analyse(pairs):
    ops, words, subs = Counter(), Counter(), Counter()
    bins = defaultdict(lambda: [0, 0])
    n_chars = n_words = spacing_only = 0
    for r, h in pairs:
        r, h = unicodedata.normalize("NFC", r), unicodedata.normalize("NFC", h)
        edits = Levenshtein.editops(r, h)
        for op in edits:
            ops[op.tag] += 1
            ch = r[op.src_pos] if op.tag != "insert" else h[op.dest_pos]
            ops[
                (
                    "hasanta"
                    if ch == HASANTA
                    else "vowel_sign" if ch in VOWEL_SIGNS else "space" if ch == " " else "letter"
                )
            ] += 1
            if op.tag == "replace":
                subs[(r[op.src_pos], h[op.dest_pos])] += 1
        ops["reference_hasanta"] += r.count(HASANTA)
        n_chars += len(r)
        b = next(name for top, name in BINS if len(r) < top)
        bins[b][0] += len(edits)
        bins[b][1] += len(r)
        rw, hw = r.split(), h.split()
        n_words += len(rw)
        spacing_only += "".join(rw) == "".join(hw) and rw != hw
        for op in Levenshtein.editops(rw, hw):
            if op.tag == "replace":
                dist = Levenshtein.distance(rw[op.src_pos], hw[op.dest_pos])
                words["sub_1char" if dist == 1 else "sub_2char" if dist == 2 else "sub_other"] += 1
            else:
                words["del" if op.tag == "delete" else "ins"] += 1
    total, word_total = ops["replace"] + ops["delete"] + ops["insert"], sum(words.values())
    return {
        "n_utts": len(pairs),
        "ref_chars": n_chars,
        "ref_words": n_words,
        "cer": round(100 * total / n_chars, 2),
        "char_ops_share": {k: round(100 * ops[k] / max(total, 1), 1) for k in ("replace", "delete", "insert")},
        "hasanta_errors_per_ref_hasanta": round(100 * ops["hasanta"] / max(1, ops["reference_hasanta"]), 1),
        "char_error_share": {k: round(100 * ops[k] / max(total, 1), 1) for k in ("hasanta", "vowel_sign", "space")},
        "wer": round(100 * word_total / n_words, 2),
        "word_error_share": {
            k: round(100 * words[k] / max(word_total, 1), 1)
            for k in ("sub_1char", "sub_2char", "sub_other", "del", "ins")
        },
        "spacing_only_utts": spacing_only,
        "cer_by_ref_length": {b: round(100 * e / n, 2) for b, (e, n) in sorted(bins.items())},
        "chars_by_ref_length": {b: n for b, (_, n) in sorted(bins.items())},
        "top_substitutions": [[a, b, n] for (a, b), n in subs.most_common(15)],
    }


def main():
    result = {}
    for family in sys.argv[1:] or ["matched_300m", "matched_1b_cer"]:
        rows = defaultdict(list)
        for line in open(eval_dir(family) / "test_hyps.jsonl", encoding="utf-8"):
            x = json.loads(line)
            if any(k in x["system"] for k in SYSTEMS):
                rows[x["system"]].append(x)
        for system, part in rows.items():
            a = analyse([(x["ref"], x["hyp"]) for x in part])
            a["per_dialect_cer"] = {
                d: analyse([(x["ref"], x["hyp"]) for x in part if x["dialect"] == d])["cer"]
                for d in sorted({x["dialect"] for x in part})
            }
            result[f"{family}: {system}"] = a
            print(f"{family}: {system[:60]:60s} CER {a['cer']:6.2f} WER {a['wer']:6.2f}")
    json.dump(result, open(eval_dir("error_analysis.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
