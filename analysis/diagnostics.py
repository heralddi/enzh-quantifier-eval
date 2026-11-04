"""Diagnostics for the forced-choice scores.

Reads results/scores.csv and data/items.jsonl and writes
results/diagnostics.md and results/scoring_sensitivity.png: exact binomial
tests and Wilson intervals per cell, accuracy by forced reading, accuracy
under three length normalisations, the role of continuation length in
tokens, a paired English-Mandarin comparison, and the character-length
matching of the continuations.

Usage:
    python -m analysis.diagnostics --scores results/scores.csv \
        --items data/items.jsonl --outdir results
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from analysis.stats import binom_test, choose, sign_test, wilson_interval

PHENOMENA = ["scalar_implicature", "scope", "numeral", "distributivity"]
LANGUAGES = ["en", "zh"]
# Each score is log probability / n_tokens ** alpha.
SCORINGS = [("sum", 0.0), ("mean per token", 1.0), ("SLLN-LP", 0.5)]
ALPHAS = [i / 20 for i in range(21)]
FIGURE_MODEL = "Qwen/Qwen2.5-0.5B"


def load(scores_path, items_path):
    scores = pd.read_csv(scores_path)
    with open(items_path, encoding="utf-8") as f:
        items = pd.DataFrame([json.loads(line) for line in f if line.strip()])
    df = scores.merge(
        items[["item_id", "reading"]],
        on="item_id",
        how="left",
        validate="many_to_one",
    )
    if df["reading"].isna().any():
        raise SystemExit(f"{scores_path} has item_ids missing from {items_path}")
    forced_a = df["forced"] == "A"
    df["n_forced"] = np.where(forced_a, df["n_tokens_A"], df["n_tokens_B"])
    df["n_other"] = np.where(forced_a, df["n_tokens_B"], df["n_tokens_A"])
    return df, items


def congruent_at(df, alpha):
    """1 where the length-normalised score picks the forced continuation."""
    choices = [
        choose(lp_a, n_a, lp_b, n_b, alpha)
        for lp_a, n_a, lp_b, n_b in zip(
            df["logprob_A"], df["n_tokens_A"], df["logprob_B"], df["n_tokens_B"],
            strict=True,
        )
    ]
    return pd.Series(
        (np.array(choices) == df["forced"].to_numpy()).astype(int), index=df.index
    )


def cells(d):
    """(phenomenon, language, rows) for every cell present, in table order."""
    for ph in PHENOMENA:
        for lang in LANGUAGES:
            sub = d[(d["phenomenon"] == ph) & (d["language"] == lang)]
            if len(sub):
                yield ph, lang, sub


def pct(k, n):
    return f"{100 * k / n:.1f}" if n else "-"


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return lines + [""]


def accuracy_section(df, scores_name):
    lines = [
        "## Accuracy by cell",
        "",
        f"Summed log probability, the scoring recorded in `{scores_name}`.",
        "",
    ]
    for model, d in df.groupby("model", sort=False):
        rows = []
        groups = [(ph, lang, sub) for ph, lang, sub in cells(d)]
        groups.append(("overall", "", d))
        for ph, lang, sub in groups:
            k, n = int(sub["congruent"].sum()), len(sub)
            lo, hi = wilson_interval(k, n)
            rows.append(
                [ph, lang, n, k, pct(k, n),
                 f"{100 * lo:.1f} to {100 * hi:.1f}", fmt_p(binom_test(k, n))]
            )
        lines += [f"### {model}", ""]
        lines += table(
            ["phenomenon", "language", "n", "congruent", "accuracy (%)",
             "Wilson 95% interval (%)", "p"],
            rows,
        )
    return lines


def reading_section(df, cong):
    lines = [
        "## Accuracy by forced reading",
        "",
        "Number of congruent choices among the n items of each reading type.",
        "",
    ]
    for model, d in df.groupby("model", sort=False):
        rows = []
        for ph, lang, sub in cells(d):
            for reading in sub["reading"].unique():
                idx = sub.index[sub["reading"] == reading]
                rows.append(
                    [ph, lang, reading, len(idx)]
                    + [int(cong[alpha][idx].sum()) for _, alpha in SCORINGS]
                )
        lines += [f"### {model}", ""]
        lines += table(
            ["phenomenon", "language", "reading", "n"]
            + [name for name, _ in SCORINGS],
            rows,
        )
    return lines


def sensitivity_section(df, cong, figure_name):
    lines = [
        "## Scoring sensitivity",
        "",
        "Accuracy (%) when each continuation is scored by its log probability",
        "divided by n_tokens^alpha: alpha = 0 is the summed score, alpha = 1 the",
        "mean per-token score (`--normalise`), alpha = 0.5 SLLN-LP. p is the",
        "exact binomial test of the same choices against 0.5.",
        "",
    ]
    header = ["phenomenon", "language", "n"]
    for name, _ in SCORINGS:
        header += [name, "p"]
    for model, d in df.groupby("model", sort=False):
        groups = [(ph, lang, sub.index) for ph, lang, sub in cells(d)]
        if d["language"].nunique() > 1:
            groups += [
                (ph, "both", d.index[d["phenomenon"] == ph])
                for ph in PHENOMENA
                if (d["phenomenon"] == ph).any()
            ]
        groups.append(("overall", "", d.index))
        rows = []
        for ph, lang, idx in groups:
            row = [ph, lang, len(idx)]
            for _, alpha in SCORINGS:
                k = int(cong[alpha][idx].sum())
                row += [pct(k, len(idx)), fmt_p(binom_test(k, len(idx)))]
            rows.append(row)
        lines += [f"### {model}", ""]
        lines += table(header, rows)
    if figure_name:
        lines += [
            f"Accuracy of {FIGURE_MODEL} for alpha from 0 to 1 in steps of 0.05:",
            "",
            f"![Accuracy as a function of alpha]({figure_name})",
            "",
        ]
    return lines


def length_section(df):
    lines = [
        "## Continuation length in tokens",
        "",
        "Items grouped by whether the forced continuation has fewer, as many or",
        "more tokens than the other one. The pick-shorter rule always chooses the",
        "continuation with fewer tokens and counts ties as half.",
        "",
    ]
    for model, d in df.groupby("model", sort=False):
        sign = np.sign(d["n_forced"] - d["n_other"])
        rows = []
        for label, s in [("fewer", -1), ("equal", 0), ("more", 1)]:
            sub = d["congruent"][sign == s]
            rows.append([label, len(sub), int(sub.sum()), pct(sub.sum(), len(sub))])
        chosen_a = d["choice"] == "A"
        n_chosen = np.where(chosen_a, d["n_tokens_A"], d["n_tokens_B"])
        n_rejected = np.where(chosen_a, d["n_tokens_B"], d["n_tokens_A"])
        untied = int((n_chosen != n_rejected).sum())
        chose_shorter = int((n_chosen < n_rejected).sum())
        credit = pd.Series(
            np.where(sign < 0, 1.0, np.where(sign == 0, 0.5, 0.0)), index=d.index
        )
        lines += [f"### {model}", ""]
        lines += table(
            ["forced continuation has", "n", "congruent", "accuracy (%)"], rows
        )
        lines += [
            (f"The continuations differ in token count in {untied} of {len(d)} "
             f"items. In {chose_shorter} of them ({pct(chose_shorter, untied)}%) "
             "the model chose the one with fewer tokens. The pick-shorter rule "
             f"scores {100 * credit.mean():.1f}%."),
            "",
        ]
        rows = []
        for ph, lang, sub in cells(d):
            s = sign[sub.index]
            rows.append(
                [ph, lang, int((s < 0).sum()), int((s == 0).sum()),
                 int((s > 0).sum()), pct(sub["congruent"].sum(), len(sub)),
                 f"{100 * credit[sub.index].mean():.1f}"]
            )
        lines += table(
            ["phenomenon", "language", "forced fewer", "equal", "forced more",
             "accuracy (%)", "pick-shorter rule (%)"],
            rows,
        )
        lines += scope_lines(d)
    return lines


def scope_lines(d):
    """Token length of the shared-witness continuation in the scope items.

    The congruent continuation says that the witness is shared under the
    inverse reading and that the witnesses differ under the surface reading.
    """
    rows = []
    for lang in LANGUAGES:
        s = d[(d["phenomenon"] == "scope") & (d["language"] == lang)]
        if s.empty:
            continue
        inverse = (s["reading"] == "inverse").to_numpy()
        n_same = np.where(inverse, s["n_forced"], s["n_other"])
        n_diff = np.where(inverse, s["n_other"], s["n_forced"])
        chose_diff = np.where(inverse, 1 - s["congruent"], s["congruent"])
        rows.append(
            [lang, len(s), int((n_same > n_diff).sum()),
             int((n_same == n_diff).sum()), int((n_same < n_diff).sum()),
             f"{int(chose_diff[~inverse].sum())}/{int((~inverse).sum())}",
             f"{int(chose_diff[inverse].sum())}/{int(inverse.sum())}"]
        )
    if not rows:
        return []
    return [
        "Scope items: token length of the continuation that says the witness is",
        "shared, and how often the model chose the continuation that says the",
        "witnesses differ.",
        "",
    ] + table(
        ["language", "items", "shared longer", "equal", "shared shorter",
         "chose 'differ', surface-forced", "chose 'differ', inverse-forced"],
        rows,
    )


def paired_section(df, cong):
    lines = [
        "## English versus Mandarin",
        "",
        "Pairs share a scenario, so the comparison is paired by `pair_id`. EN only",
        "counts pairs where only the English item is congruent, ZH only the",
        "reverse; p is the exact two-sided sign test on these discordant pairs.",
        "",
    ]
    for model, d in df.groupby("model", sort=False):
        if set(d["language"]) != set(LANGUAGES):
            continue
        tables = {}
        for name, alpha in SCORINGS:
            wide = (
                d.assign(c=cong[alpha][d.index])
                .pivot(index=["pair_id", "phenomenon"], columns="language", values="c")
                .reset_index()
            )
            groups = [
                (ph, wide[wide["phenomenon"] == ph])
                for ph in PHENOMENA
                if (wide["phenomenon"] == ph).any()
            ]
            groups.append(("pooled", wide))
            tables[name] = [
                (ph, len(g), int(((g.en == 1) & (g.zh == 1)).sum()),
                 int(((g.en == 1) & (g.zh == 0)).sum()),
                 int(((g.en == 0) & (g.zh == 1)).sum()),
                 int(((g.en == 0) & (g.zh == 0)).sum()))
                for ph, g in groups
            ]
        rows = [
            [ph, n, both, en, zh, neither, fmt_p(sign_test(en, zh))]
            for ph, n, both, en, zh, neither in tables["sum"]
        ]
        lines += [f"### {model}", "", "Summed log probability:", ""]
        lines += table(
            ["phenomenon", "pairs", "both", "EN only", "ZH only", "neither", "p"],
            rows,
        )
        rows = []
        for i, (ph, n, *_rest) in enumerate(tables["sum"]):
            row = [ph, n]
            for name, _ in SCORINGS:
                en, zh = tables[name][i][3], tables[name][i][4]
                row.append(f"{en} vs {zh}, p = {fmt_p(sign_test(en, zh))}")
            rows.append(row)
        lines += ["EN only versus ZH only under each scoring:", ""]
        lines += table(["phenomenon", "pairs"] + [n for n, _ in SCORINGS], rows)
    return lines


def character_section(items, items_name):
    diff = (items["cont_A"].str.len() - items["cont_B"].str.len()).abs()
    rows = [
        [lang, int((items["language"] == lang).sum()),
         f"{diff[items['language'] == lang].mean():.1f}",
         int(diff[items["language"] == lang].max())]
        for lang in LANGUAGES
    ]
    rows.append(["all", len(items), f"{diff.mean():.1f}", int(diff.max())])
    return [
        "## Continuation length in characters",
        "",
        "Absolute difference in characters between the two continuations of an",
        f"item, from `{items_name}`.",
        "",
    ] + table(["language", "items", "mean", "max"], rows)


def sensitivity_figure(df, cong, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df[df["model"] == FIGURE_MODEL]
    colours = {"en": "tab:blue", "zh": "tab:orange"}
    names = {"en": "English", "zh": "Mandarin"}
    overall = [100 * cong[a][d.index].mean() for a in ALPHAS]

    fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=True, sharey=True)
    for ax, ph in zip(axes.flat, PHENOMENA, strict=True):
        ax.axhline(50, color="grey", lw=1, ls="--", label="chance")
        ax.plot(ALPHAS, overall, color="dimgrey", lw=1.5,
                label=f"overall, {len(d)} items")
        for lang in LANGUAGES:
            idx = d.index[(d["phenomenon"] == ph) & (d["language"] == lang)]
            acc = [100 * cong[a][idx].mean() for a in ALPHAS]
            ax.plot(ALPHAS, acc, color=colours[lang], lw=2, marker="o", ms=4,
                    label=f"{names[lang]}, {len(idx)} items")
        ax.set_title(ph, fontsize=11)
        ax.set_ylim(25, 100)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["0\nsum", "0.25", "0.5\nSLLN-LP", "0.75", "1\nmean"])
        ax.grid(axis="y", color="0.9", lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy (%)")
    for ax in axes[1, :]:
        ax.set_xlabel("alpha in log probability / n_tokens^alpha")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.95))
    fig.suptitle(f"Accuracy under length-normalised scoring ({FIGURE_MODEL})",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def display_path(path):
    """Path as shown in the report. Absolute paths are cut to the file name."""
    return os.path.basename(path) if os.path.isabs(path) else path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", default="results/scores.csv")
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    df, items = load(args.scores, args.items)
    cong = {alpha: congruent_at(df, alpha) for alpha in ALPHAS}
    if not (cong[0.0] == df["congruent"]).all():
        raise SystemExit(f"{args.scores} was not scored by summed log probability")

    os.makedirs(args.outdir, exist_ok=True)
    figure_name = None
    if (df["model"] == FIGURE_MODEL).any():
        figure_name = "scoring_sensitivity.png"
        sensitivity_figure(df, cong, os.path.join(args.outdir, figure_name))

    scores_name, items_name = display_path(args.scores), display_path(args.items)
    lines = [
        "# Scoring diagnostics",
        "",
        f"Computed from `{scores_name}` and `{items_name}` by",
        "`analysis/diagnostics.py`. Accuracy is the percentage of items where the",
        "model chose the congruent continuation, chance is 50 percent, and p is an",
        "exact two-sided binomial test against 0.5, not corrected for multiple",
        "comparisons.",
        "",
    ]
    lines += accuracy_section(df, scores_name)
    lines += reading_section(df, cong)
    lines += sensitivity_section(df, cong, figure_name)
    lines += length_section(df)
    lines += paired_section(df, cong)
    lines += character_section(items, items_name)
    out_path = os.path.join(args.outdir, "diagnostics.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip("\n") + "\n")
    print(f"wrote {out_path}")
    if figure_name:
        print(f"wrote {os.path.join(args.outdir, figure_name)}")


if __name__ == "__main__":
    main()
