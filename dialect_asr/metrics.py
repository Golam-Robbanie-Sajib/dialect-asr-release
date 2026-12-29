"""Character and word error rates, and the paired bootstrap."""

import numpy as np
from rapidfuzz.distance import Levenshtein


def utt_stats(refs, hyps):
    """Per clip: character edits, reference characters, word edits, reference words."""
    ce = np.array([Levenshtein.distance(r.strip(), h.strip()) for r, h in zip(refs, hyps)], dtype=np.int64)
    cn = np.array([len(r.strip()) for r in refs], dtype=np.int64)
    we = np.array([Levenshtein.distance(r.split(), h.split()) for r, h in zip(refs, hyps)], dtype=np.int64)
    wn = np.array([len(r.split()) for r in refs], dtype=np.int64)
    return ce, cn, we, wn


def score(refs, hyps):
    """Corpus-level CER and WER in percent."""
    ce, cn, we, wn = utt_stats(refs, hyps)
    return 100 * ce.sum() / cn.sum(), 100 * we.sum() / wn.sum()


def paired_bootstrap(stats, metric="cer", n=2000, seed=0):
    """95 % interval of A minus B. `stats` is a list of (utt_stats of A, utt_stats of B), one entry per region;
    clips are resampled within each region. Also returns the share of resamples where A is not better."""
    e, m = (0, 1) if metric == "cer" else (2, 3)
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(n):
        ea = eb = total = 0
        for a, b in stats:
            idx = rng.randint(0, len(a[e]), len(a[e]))
            ea += a[e][idx].sum()
            eb += b[e][idx].sum()
            total += a[m][idx].sum()
        diffs.append(100 * (ea - eb) / total)
    diffs = np.array(diffs)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float((diffs >= 0).mean())
