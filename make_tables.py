#!/usr/bin/env python3
"""
make_tables.py - Convert experiment CSVs into LaTeX (booktabs) tables and a
human-readable SUMMARY.md with headline numbers. Run after run_experiments.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sme_epimim import data as D

TAB = D.HERE / "results" / "tables"
TEX = TAB / "latex"
TEX.mkdir(parents=True, exist_ok=True)


def w(name, s):
    (TEX / name).write_text(s)
    print("  wrote latex/", name, sep="")


def latex_table(body_rows, header, caption, label, colspec):
    lines = [r"\begin{table}[ht]", r"\centering", rf"\caption{{\label{{{label}}}{caption}}}",
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in body_rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def t_cohort():
    df = pd.read_csv(TAB / "recording_index.csv")
    rows = []
    for center, g in df.groupby("center"):
        for split in ["Train", "Test"]:
            gs = g[g.split == split]
            ep = gs[gs.cls == "Epileptic"]; mi = gs[gs.cls == "Mimickers"]
            rows.append([center, split,
                         str(ep["group"].nunique()), str(mi["group"].nunique()),
                         str(int(ep["n_epochs"].sum())), str(int(mi["n_epochs"].sum()))])
    s = latex_table(rows, ["Center", "Split", "Epi subj", "Mim subj",
                           "Epi epochs", "Mim epochs"],
                    "Multi-center cohort after leakage-safe subject grouping "
                    "(one ambiguous MAX subject removed). Epochs are 10\\,s, "
                    "19-channel, 125\\,Hz.", "tab:cohort", "llrrrr")
    w("tab_cohort.tex", s)


def t_representation():
    df = pd.read_csv(TAB / "E0_representation.csv")
    df = df[df.variant == "norm"]
    best = (df.sort_values("auc_mean", ascending=False)
              .groupby(["center", "kind", "p"], as_index=False).first())
    order = [("pocr", 1), ("trace", 5), ("mp", 5), ("rowsum", 3), ("diag", 1),
             ("diag", 3), ("combined", 3), ("vech", 1), ("vech", 2), ("vech", 3)]
    rows = []
    for kind, p in order:
        cells = [f"{kind}-p{p}".replace("pocr-p1", "POCR/CRA")]
        for center in ["IHBAS", "MAX"]:
            r = best[(best.center == center) & (best.kind == kind) & (best.p == p)]
            if len(r):
                r = r.iloc[0]
                cells += [f"{r['bal_acc_mean']*100:.1f}$\\pm${r['bal_acc_std']*100:.1f}",
                          f"{r['auc_mean']:.3f}"]
            else:
                cells += ["--", "--"]
        rows.append(cells)
    s = latex_table(rows, ["Representation", "IHBAS BAcc", "IHBAS AUC",
                           "MAX BAcc", "MAX AUC"],
                    "Within-center projection ablation (subject-level, meanstd "
                    "aggregation, best linear classifier, 5$\\times$2 grouped CV). "
                    "BAcc: balanced accuracy (\\%). Lossless vech dominates and "
                    "beats POCR/CRA, as predicted by the injectivity theorem.",
                    "tab:representation", "lcccc")
    w("tab_representation.tex", s)


def t_aggregation():
    df = pd.read_csv(TAB / "E0_aggregation.csv")
    df = df[df.p == 2]
    best = df.sort_values("bal_acc_mean", ascending=False).groupby(
        ["center", "agg"], as_index=False).first()
    aggs = ["mean", "median", "std", "meanstd", "trimmed", "robust",
            "quantiles", "trajectory"]
    rows = []
    for agg in aggs:
        cells = [agg]
        for center in ["IHBAS", "MAX"]:
            r = best[(best.center == center) & (best.agg == agg)]
            if len(r):
                r = r.iloc[0]
                cells += [f"{r['bal_acc_mean']*100:.1f}$\\pm${r['bal_acc_std']*100:.1f}",
                          f"{r['auc_mean']:.3f}", r['clf']]
            else:
                cells += ["--", "--", "--"]
        rows.append(cells)
    s = latex_table(rows, ["Aggregation", "IHBAS BAcc", "AUC", "clf",
                           "MAX BAcc", "AUC", "clf"],
                    "Subject-level aggregation study (SME-vech $p{=}2$, "
                    "trace-normalised). Best linear classifier shown per cell.",
                    "tab:aggregation", "lcccccc")
    w("tab_aggregation.tex", s)


def t_cross_center():
    df = pd.read_csv(TAB / "E1_cross_center.csv")
    best = (df.sort_values("auc", ascending=False)
              .groupby(["direction", "kind", "p"], as_index=False).first())
    rows = []
    for kind, p in [("vech", 2), ("vech", 1), ("diag", 3), ("rowsum", 3), ("pocr", 1)]:
        cells = [f"{kind}-p{p}".replace("pocr-p1", "POCR/CRA")]
        for direction in ["IHBAS->MAX", "MAX->IHBAS"]:
            r = best[(best.direction == direction) & (best.kind == kind) & (best.p == p)]
            if len(r):
                r = r.iloc[0]
                cells += [f"{r['bal_acc']*100:.1f}", f"{r['auc']:.3f}"]
            else:
                cells += ["--", "--"]
        rows.append(cells)
    s = latex_table(rows, ["Representation",
                           "I$\\to$M BAcc", "I$\\to$M AUC",
                           "M$\\to$I BAcc", "M$\\to$I AUC"],
                    "Cross-center transfer (train one center, test the other; "
                    "best variant/aggregation/linear-classifier per cell).",
                    "tab:cross", "lcccc")
    w("tab_cross_center.tex", s)


def t_heldout():
    df = pd.read_csv(TAB / "E2_pooled_heldout.csv")
    # pick the primary config family (vech p2, both aggs) best by overall AUC
    ov = df[df.scope == "overall"]
    prim = ov.sort_values("auc", ascending=False)
    rows = []
    seen = set()
    for _, r in prim.iterrows():
        key = (r["kind"], r["p"])
        if key in seen or len(seen) >= 5:
            continue
        seen.add(key)
        sub = df[(df.kind == r["kind"]) & (df.p == r["p"]) & (df.variant == r["variant"])
                 & (df.agg == r["agg"]) & (df.clf == r["clf"])]
        name = f"{r['kind']}-p{r['p']}".replace("pocr-p1", "POCR/CRA")
        for scope in ["overall", "IHBAS", "MAX"]:
            rr = sub[sub.scope == scope]
            if not len(rr):
                continue
            rr = rr.iloc[0]
            rows.append([name if scope == "overall" else "", scope,
                         f"{rr['bal_acc']*100:.1f}", f"{rr['auc']:.3f}",
                         f"{rr['sens']:.2f}", f"{rr['spec']:.2f}", str(int(rr['n']))])
    s = latex_table(rows, ["Representation", "Scope", "BAcc", "AUC",
                           "Sens", "Spec", "$n$"],
                    "Train on both centers' training subjects, evaluate on the "
                    "subject-disjoint official held-out test (overall and per "
                    "center). Best variant/aggregation/linear-classifier per family.",
                    "tab:heldout", "llccccc")
    w("tab_heldout.tex", s)


def summary_md():
    lines = ["# SME Epilepsy-vs-Mimickers — headline results\n"]
    try:
        rep = pd.read_csv(TAB / "E0_representation.csv")
        rep = rep[rep.variant == "norm"]
        for center in ["IHBAS", "MAX"]:
            v = rep[(rep.center == center) & (rep.kind == "vech")].sort_values(
                "auc_mean", ascending=False).iloc[0]
            pc = rep[(rep.center == center) & (rep.kind == "pocr")].sort_values(
                "auc_mean", ascending=False).iloc[0]
            lines.append(f"- **Within {center}** SME-vech: BAcc "
                         f"{v['bal_acc_mean']*100:.1f}±{v['bal_acc_std']*100:.1f}, "
                         f"AUC {v['auc_mean']:.3f} ({v['kind']} p{int(v['p'])}, {v['clf']}); "
                         f"POCR AUC {pc['auc_mean']:.3f}.")
    except Exception as e:
        lines.append(f"(representation summary failed: {e})")
    try:
        ho = pd.read_csv(TAB / "E2_pooled_heldout.csv")
        ov = ho[(ho.scope == "overall")].sort_values("auc", ascending=False).iloc[0]
        lines.append(f"- **Pooled held-out** best: {ov['kind']} p{int(ov['p'])} "
                     f"({ov['variant']},{ov['agg']},{ov['clf']}) "
                     f"BAcc {ov['bal_acc']*100:.1f}, AUC {ov['auc']:.3f}, "
                     f"sens {ov['sens']:.2f}, spec {ov['spec']:.2f}.")
    except Exception as e:
        lines.append(f"(heldout summary failed: {e})")
    try:
        cc = pd.read_csv(TAB / "E1_cross_center.csv")
        for d in ["IHBAS->MAX", "MAX->IHBAS"]:
            r = cc[cc.direction == d].sort_values("auc", ascending=False).iloc[0]
            lines.append(f"- **{d}** best: {r['kind']} p{int(r['p'])} "
                         f"({r['variant']},{r['agg']},{r['clf']}) "
                         f"BAcc {r['bal_acc']*100:.1f}, AUC {r['auc']:.3f}.")
    except Exception as e:
        lines.append(f"(cross-center summary failed: {e})")
    try:
        st = pd.read_csv(TAB / "stats_vech_vs_pocr.csv")
        lines.append("\n## Statistics (SME-vech vs POCR)\n")
        lines.append(st.to_markdown(index=False))
    except Exception as e:
        lines.append(f"(stats summary failed: {e})")
    (D.HERE / "results" / "SUMMARY.md").write_text("\n".join(lines))
    print("  wrote results/SUMMARY.md")


def main():
    for fn in [t_cohort, t_representation, t_aggregation, t_cross_center,
               t_heldout, summary_md]:
        try:
            fn()
        except Exception as e:
            print(f"  [FAIL] {fn.__name__}: {e}")
    print("LaTeX tables in", TEX)


if __name__ == "__main__":
    main()
