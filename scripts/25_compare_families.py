"""CPU. Paired bootstrap between two systems that were scored in different families, e.g. the 1B and 300M shared adapters.

    python scripts/25_compare_families.py matched_1b_cer "pool5_15k greedy" matched_300m "pool5_15k greedy"
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialect_asr.config import DIALECTS, eval_dir
from dialect_asr.metrics import paired_bootstrap, utt_stats


def read(family, system):
    rows = [json.loads(line) for line in open(eval_dir(family) / "test_hyps.jsonl", encoding="utf-8")]
    out = {d: [(r["ref"], r["hyp"]) for r in rows if r["system"] == system and r["dialect"] == d] for d in DIALECTS}
    assert all(out.values()), f"{system!r} is not in {family}; it has {sorted({r['system'] for r in rows})}"
    return out


if len(sys.argv) != 5:
    raise SystemExit(__doc__)
a, b = read(*sys.argv[1:3]), read(*sys.argv[3:5])
pairs = []
for d in DIALECTS:
    assert [r for r, _ in a[d]] == [r for r, _ in b[d]], "the two files list different clips"
    pairs.append((utt_stats(*zip(*a[d])), utt_stats(*zip(*b[d]))))
for metric, e, n in (("cer", 0, 1), ("wer", 2, 3)):
    lo, hi, _ = paired_bootstrap(pairs, metric)
    diff = 100 * sum(x[e].sum() - y[e].sum() for x, y in pairs) / sum(x[n].sum() for x, _ in pairs)
    print(f"{metric.upper()} difference {diff:+.2f}, 95 % interval [{lo:+.2f}, {hi:+.2f}]")
