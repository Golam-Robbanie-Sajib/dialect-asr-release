"""The file of cached model outputs that scripts 10, 12 and 13 write and the scoring scripts read."""

from .metrics import score


def store(cache, labels, name, key, clips):
    """Adds one model's outputs for key = (region, split) and prints its greedy scores."""
    cer, wer = score(cache["REFS"][key], [labels.greedy(*x) for x in clips])
    cache["SPARSE"][(name,) + key] = clips
    cache["GREEDY"]["|".join((name,) + key)] = cer, wer
    print(f"{name:>10} {key[0]}/{key[1]} greedy CER {cer:.2f} WER {wer:.2f}", flush=True)
