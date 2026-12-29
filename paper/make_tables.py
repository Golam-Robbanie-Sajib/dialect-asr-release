"""Print the paper's result tables (3 to 10) from the JSON files in results/. Needs only numpy.

    python paper/make_tables.py            # all tables
    python paper/make_tables.py 4 regions  # some of them; "regions" is an extra table, not in the paper

results/ holds the output of the original runs. To print the tables from your own runs, point --results at work/eval.
"""

import argparse
import json
from pathlib import Path

import numpy as np

D = ["ctg", "syl", "hbj", "sdp", "bsl"]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("tables", nargs="*", default=[])
ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
args = ap.parse_args()

ORACLE, GATE = "experts ORACLE greedy", "experts LEARNED greedy"
ORACLE_L2, GATE_L2 = "experts ORACLE + dialect LM (L2)", "experts LEARNED + dialect LM (L2) [full system]"
BASE, BEN, REF = (
    "base (zero-shot) greedy",
    "pool5_15k",
    "rs12full",
)  # in the matched families "pool5_15k" is their shared adapter
L1, L2 = " + pooled LM (L1)", " + routed dialect LM (LM-only routing)"


def load(name):
    return json.loads((args.results / name).read_text(encoding="utf-8"))


def run_eval(run):
    """Greedy scores of a run's checkpoints: results/training_runs here, work/runs/<run> after your own training."""
    own = args.results.parent / "runs" / run / f"eval_{run}.json"
    return json.loads(own.read_text()) if own.exists() else load(f"training_runs/eval_{run}.json")


def system(family, name, split="test"):
    return next(r for r in load(f"{family}/systems.json") if r["split"] == split and r["system"] == name)


def f(x, digits=2):
    return f"{x:.{digits}f}"


def pair(r, key="all"):
    return f"{f(r[key + '_cer'])} / {f(r[key + '_wer'])}"


def signed(x):
    return f"{x:+.2f}"


def show(title, header, rows):
    rows = [[str(c) for c in r] for r in [header] + rows]
    width = [max(len(r[i]) for r in rows) for i in range(len(header))]
    print(f"\n{title}")
    for k, r in enumerate(rows):
        print("  " + "  ".join(c.ljust(w) for c, w in zip(r, width)).rstrip())
        if k == 0:
            print("  " + "-" * (sum(width) + 2 * len(width) - 2))


def greedy(run, test):
    """CER of every saved checkpoint of a run on one test region, the last checkpoint first."""
    rows = run_eval(run)
    cer = {int(r["adapter"].split("_step_")[1][:-3]): r["cer"] for r in rows if r["set"] == f"test_{test}"}
    return [cer[step] for step in sorted(cer, reverse=True)]


def best(run, test):
    """CER of the checkpoint with the lowest dev WER, the one every later step uses."""
    rows = run_eval(run)
    adapter = min((r for r in rows if r["set"] == "dev"), key=lambda r: (r["wer"], r["cer"]))["adapter"]
    return next(r["cer"] for r in rows if r["set"] == f"test_{test}" and r["adapter"] == adapter)


def region_weights():
    """Share of the reference characters in each region, recovered from the systems for which the overall CER is known."""
    rows = [
        r
        for fam in ("ben10_experts", "matched_300m", "matched_1b_cer")
        for r in load(f"{fam}/systems.json")
        if r["split"] == "test"
    ]
    A, b = np.array([[r[f"{d}_cer"] for d in D] for r in rows]), np.array([r["all_cer"] for r in rows])
    return np.linalg.lstsq(A, b, rcond=None)[0]


def table3():
    e, s, r = "ben10_experts", "ben10_soft", "ben10_residual"
    rows = [
        ("Base, no adaptation", "greedy", e, BASE),
        ("Pooled adapter, 15k steps", "greedy", e, f"{BEN} greedy"),
        ("Pooled adapter, 15k steps", "L1", e, BEN + L1),
        ("Pooled adapter, 15k steps", "L2", s, BEN + L2),
        ("Independent experts, oracle routing", "L2", e, ORACLE_L2),
        ("Independent experts, same-corpus gate", "L2", e, GATE_L2),
        ("Independent experts, soft routing", "L1", s, "soft" + L1),
        ("Shared + residual, oracle routing", "L2", r, ORACLE_L2),
        ("Shared + residual, our gate", "L2", r, GATE_L2),
    ]
    show(
        "Table 3. Systems trained on Ben-10 only, 300M",
        ["System", "Decoding", "CER", "WER"],
        [[a, b, f(system(fam, n)["all_cer"]), f(system(fam, n)["all_wer"])] for a, b, fam, n in rows],
    )


def table4():
    def line(label, fam, name):
        r = system(fam, name)
        return [label] + [f(r[f"{d}_cer"]) for d in D + ["all"]]

    seed7 = {d: greedy(f"matched_residual_{d}_seed7", d) for d in D}
    seed7_all = float(sum(w * seed7[d][0] for w, d in zip(region_weights(), D)))
    seed42 = [f(best(f"matched_residual_{d}", d)) for d in D]
    pool_1b = [f(best("matched_pool_1b", d)) for d in D]
    residual_1b = [f(best(f"matched_residual_{d}_1b", d)) for d in D]
    show(
        "Table 4. Test CER per region, greedy",
        ["System", *D, "all"],
        [
            line("Shared adapter, Ben-10 (15k steps)", "ben10_residual", f"{BEN} greedy"),
            line("Shared + residual, Ben-10", "ben10_residual", ORACLE),
            line("Shared adapter, data-matched", "matched_300m", f"{BEN} greedy"),
            ["Shared + residual, data-matched, seed 42", *seed42, f(system("matched_300m", ORACLE)["all_cer"])],
            ["Shared + residual, data-matched, seed 7"]
            + [" / ".join(f(x) for x in dict.fromkeys(seed7[d])) for d in D]
            + [f(seed7_all)],
            [
                "1B shared adapter, data-matched (5k steps)",
                *pool_1b,
                f(system("matched_1b_cer", f"{BEN} greedy")["all_cer"]),
            ],
            ["1B shared + residual, data-matched", *residual_1b, f(system("matched_1b_cer", ORACLE)["all_cer"])],
        ],
    )


def table5():
    m = load("mixed_traffic/mixed_traffic.json")["results"]
    show(
        "Table 5. Dialect, standard and mixed speech, greedy, 300M",
        ["System", "dialect CER", "WER", "standard CER", "WER", "mixed CER", "WER"],
        [
            [label] + [f(m[k][p][q]) for p in ("dialect", "standard", "all") for q in ("cer", "wer")]
            for label, k in (
                ("Base, no adaptation", "base"),
                ("Shared adapter, data-matched", "pool5_15k"),
                ("Ours, variety gate", "ours_routed"),
                ("Ours, oracle routing", "ours_oracle"),
            )
        ],
    )


def table6():
    own, g, m = (
        load("ben10_experts/router.json"),
        load("ben10_residual/gate_comparison.json"),
        load("mixed_traffic/mixed_traffic.json"),
    )
    c = np.array(m["gate_confusion_rows_true"]["matrix"])
    recall = np.diag(c) / c.sum(1)
    pct = lambda x: f(100 * x, 1)
    rows = [
        ["Linear, layer 4", pct(own["dev"]["acc"]), pct(own["test"]["acc"]), pct(own["test"]["balanced"])],
        [
            "Linear, layer 16, mean + std",
            pct(g["acoustic_multi_dev"]["acc"]),
            pct(g["acoustic_multi_test"]["acc"]),
            pct(g["acoustic_multi_test"]["balanced"]),
        ],
    ]
    lm = {p: g[f"text_lm_only_{p}"] for p in ("dev", "test")}
    rows.append(
        [
            "Text, dialect-specific LM likelihood",
            pct(lm["dev"]["acc"]),
            pct(lm["test"]["acc"]),
            pct(lm["test"]["balanced"]),
        ]
    )
    rows.append(
        [
            "Six classes, layer 16, mean + std",
            "-",
            f"{pct(np.diag(c)[:5].sum() / c[:5].sum())}; {100 * recall[5]:.0f}",
            pct(recall[:5].mean()),
        ]
    )
    show("Table 6. Gate accuracy (%)", ["Gate", "dev", "test", "test, balanced"], rows)


def table7():
    before = [system("ben10_residual", f"{BEN} greedy")[f"{d}_cer"] for d in D]
    kgj = next(r for r in load("ben10_residual/unseen_results.json")["systems"] if r["system"] == f"{BEN} greedy")[
        "kgj_cer"
    ]
    after = [best("continue_kgj", d) for d in D]
    show(
        "Table 7. Adding Kishoreganj",
        ["System", "kgj", *D],
        [
            ["Before (shared adapter)", f(kgj), *map(f, before)],
            ["New residual (ours)", f(best("add_kgj", "kgj"))] + ["unchanged"] * 5,
            ["Shared adapter trained further", f(best("continue_kgj", "kgj"))]
            + [f"{f(a)} ({signed(a - b)})" for a, b in zip(after, before)],
        ],
    )


def table8():
    s = load("speaker_overlap/results.json")
    families = {
        "300M, Ben-10": "ben10_residual",
        "300M, data-matched": "matched_300m",
        "1B, data-matched": "matched_1b_cer",
    }
    rows = []
    for label, decoding, shared, ours in (
        ("300M, Ben-10", "greedy", f"{BEN} greedy", GATE),
        ("300M, data-matched", "greedy", f"{BEN} greedy", GATE),
        ("300M, data-matched", "with LM", BEN + L1, GATE_L2),
        ("1B, data-matched", "greedy", f"{BEN} greedy", GATE),
        ("1B, data-matched", "with LM", BEN + L1, GATE_L2),
    ):
        a, b = f"{families[label]} | {ours}", f"{families[label]} | {shared}"
        cells = []
        for scope in ("all", "unseen_fpr0.01"):
            diff, lo, hi, _ = s["bootstrap"][f"{a}  MINUS  {b} [{scope}]"]
            cells += [
                f(s["rescored"][b][scope][0]),
                f(s["rescored"][a][scope][0]),
                f"{signed(diff)} [{signed(lo)}, {signed(hi)}]",
            ]
        rows.append([label, decoding, *cells])
    show(
        "Table 8. All test clips and the clips without a likely training speaker",
        ["Encoder, training data", "Decoding", "shared", "ours", "difference", "shared*", "ours*", "difference*"],
        rows,
    )


def table9():
    e = load("error_analysis.json")
    rows = []
    for label, key in (
        ("Base, no adaptation, greedy", f"matched_300m: {BASE}"),
        ("Shared adapter, greedy", f"matched_300m: {BEN} greedy"),
        ("Shared + residual, greedy", f"matched_300m: {GATE}"),
        ("Shared + residual, dialect-specific LM", f"matched_300m: {GATE_L2}"),
        ("1B shared + residual, greedy", f"matched_1b_cer: {GATE}"),
        ("1B shared + residual, dialect-specific LM", f"matched_1b_cer: {GATE_L2}"),
    ):
        r = e[key]
        o, w = r["char_ops_share"], r["word_error_share"]
        rows.append(
            [
                label,
                f(r["cer"]),
                f(r["hasanta_errors_per_ref_hasanta"], 1),
                " / ".join(f(o[k], 1) for k in ("replace", "delete", "insert")),
                f(r["char_error_share"]["vowel_sign"], 1),
                f(r["wer"]),
                f"{f(w['del'], 1)} / {f(w['ins'], 1)}",
            ]
        )
    show(
        "Table 9. Error analysis",
        ["System", "CER", "hasanta errors", "sub / del / ins", "vowel signs", "WER", "word del / ins"],
        rows,
    )


def table10():
    rows = []

    def add(label, encoder, shared, ours):
        rows.append(
            [
                label,
                encoder,
                " / ".join(map(f, shared)),
                " / ".join(map(f, ours)),
                signed(round(ours[0], 2) - round(shared[0], 2)),
            ]
        )

    for label, a, b in (
        ("Dialect speech, greedy", f"{BEN} greedy", GATE),
        ("Dialect speech, with LM", BEN + L1, GATE_L2),
    ):
        for encoder, fam in (("300M", "matched_300m"), ("1B", "matched_1b_cer")):
            add(label, encoder, *[[system(fam, n)["all_cer"], system(fam, n)["all_wer"]] for n in (a, b)])
    m = load("mixed_traffic/mixed_traffic.json")["results"]
    for label, p in (("Standard Bangla, greedy", "standard"), ("Mixed dialect and standard speech, greedy", "all")):
        add(label, "300M", *[[m[k][p]["cer"], m[k][p]["wer"]] for k in ("pool5_15k", "ours_routed")])
    twelve = {r["seen_system"]: r for r in load("matched_1b_cer/all12_results.json")["rows"]}
    add("All twelve regions, with LM", "1B", *[twelve[n]["all12_cer_wer"] for n in (BEN + L1, GATE_L2)])
    unseen = {r["system"]: r for r in load("matched_1b_cer/unseen_results.json")["systems"]}
    add(
        "Unseen regions, greedy (CER only)",
        "1B",
        [unseen[f"{BEN} greedy"]["all_cer"]],
        [unseen["routed_ss greedy"]["all_cer"]],
    )
    show(
        "Table 10. Complete system against the shared adapter",
        ["Condition", "Encoder", "Shared adapter", "Ours", "Difference"],
        rows,
    )


def table_regions():
    """CER and WER of every system on every region. Not printed in the paper."""
    rows = [
        ("Ben-10 shared adapter (15k steps), greedy", "ben10_residual", f"{BEN} greedy"),
        ("Ben-10 shared adapter + routed dialect LMs", "ben10_residual", BEN + L2),
        ("Ben-10 shared + residual, gate, greedy", "ben10_residual", GATE),
        ("Ben-10 shared + residual, gate + dialect LMs", "ben10_residual", GATE_L2),
        ("Data-matched shared adapter, greedy", "matched_300m", f"{BEN} greedy"),
        ("Data-matched shared adapter + pooled LM", "matched_300m", BEN + L1),
        ("Data-matched shared + residual, gate, greedy", "matched_300m", GATE),
        ("Data-matched shared + residual, gate + dialect LMs", "matched_300m", GATE_L2),
        ("1B shared adapter, greedy", "matched_1b_cer", f"{BEN} greedy"),
        ("1B shared adapter + pooled LM", "matched_1b_cer", BEN + L1),
        ("1B shared adapter + pooled LM (WER-tuned)", "matched_1b_wer", BEN + L1),
        ("1B shared + residual, oracle, greedy", "matched_1b_cer", ORACLE),
        ("1B shared + residual, gate, greedy", "matched_1b_cer", GATE),
        ("1B shared + residual, gate + dialect LMs", "matched_1b_cer", GATE_L2),
        ("1B shared + residual, gate + dialect LMs (WER-tuned)", "matched_1b_wer", GATE_L2),
        ("Public reference model, greedy", "matched_1b_cer", f"{REF} greedy"),
        ("Public reference model + pooled LM (300M pass)", "matched_300m", REF + L1),
        ("Public reference model + pooled LM (1B pass)", "matched_1b_cer", REF + L1),
        ("Public reference model + pooled LM (WER-tuned)", "matched_1b_wer", REF + L1),
    ]
    show(
        "Extra table (not in the paper). CER / WER per region",
        ["System", *D, "all"],
        [[label] + [pair(system(fam, n), d) for d in D + ["all"]] for label, fam, n in rows],
    )


TABLES = {
    "3": table3,
    "4": table4,
    "5": table5,
    "6": table6,
    "7": table7,
    "8": table8,
    "9": table9,
    "10": table10,
    "regions": table_regions,
}
for name in args.tables or TABLES:
    TABLES[name]()
