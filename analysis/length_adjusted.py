"""Bayesian hierarchical model of the surprisal difference between the two
continuations, adjusted for their length in tokens.

For every scored item, delta = logprob(congruent) - logprob(incongruent) in
nats, positive when the congruent continuation is less surprising, and
dn = n_tokens(congruent) - n_tokens(incongruent). The model is

    delta_i ~ StudentT(nu, mu[cell_i] + beta * dn_i + u[pair_i], sigma)
    u[pair] ~ Normal(0, tau)

with cell = phenomenon x language and priors mu ~ Normal(0, 5),
beta ~ Normal(0, 5), tau ~ HalfNormal(3), sigma ~ HalfNormal(5),
nu ~ Gamma(2, 0.1). u is sampled as tau * z with z ~ Normal(0, 1). mu[cell]
is the surprisal advantage of the congruent continuation at equal token
length, and beta the change in delta per extra token of the congruent
continuation. Two derived quantities are reported with them: the average
of mu over cells, and, when both languages were scored, the average over
phenomena of mu[zh] - mu[en].

Each model in the scores file is fitted separately. When every pair has a
single scored item (an English-only model), u is not identified apart from
the residual, so the model is fitted without it.

Usage:
    python -m analysis.length_adjusted --scores results/scores.csv --outdir results
"""

import argparse
import os

import numpy as np
import pandas as pd

PHENOMENA = ["scalar_implicature", "scope", "numeral", "distributivity"]
LANGUAGES = ["en", "zh"]
SEED = 20260703
PARAMETERS = ["mu", "mu_average", "mu_zh_minus_en", "beta", "tau", "sigma", "nu"]


def surprisal_difference(d):
    """delta and dn as defined in the module docstring, as numpy arrays."""
    forced_a = (d["forced"] == "A").to_numpy()
    lp_a, lp_b = d["logprob_A"].to_numpy(), d["logprob_B"].to_numpy()
    n_a, n_b = d["n_tokens_A"].to_numpy(), d["n_tokens_B"].to_numpy()
    delta = np.where(forced_a, lp_a - lp_b, lp_b - lp_a)
    dn = np.where(forced_a, n_a - n_b, n_b - n_a)
    return delta, dn.astype(float)


def cell_levels(d):
    present = set(zip(d["phenomenon"], d["language"], strict=True))
    return [(ph, lang) for ph in PHENOMENA for lang in LANGUAGES
            if (ph, lang) in present]


def fit(d, draws=2000, tune=1000, chains=4, seed=SEED):
    import pymc as pm

    delta, dn = surprisal_difference(d)
    cells = cell_levels(d)
    cell_idx = np.array(
        [cells.index(c) for c in zip(d["phenomenon"], d["language"], strict=True)]
    )
    pair_levels, pair_idx = np.unique(d["pair_id"], return_inverse=True)
    coords = {"cell": [f"{ph}:{lang}" for ph, lang in cells], "pair": pair_levels}
    with pm.Model(coords=coords):
        mu = pm.Normal("mu", 0.0, 5.0, dims="cell")
        beta = pm.Normal("beta", 0.0, 5.0)
        sigma = pm.HalfNormal("sigma", 5.0)
        nu = pm.Gamma("nu", alpha=2.0, beta=0.1)
        loc = mu[cell_idx] + beta * dn
        if len(pair_levels) < len(d):
            tau = pm.HalfNormal("tau", 3.0)
            z = pm.Normal("z", 0.0, 1.0, dims="pair")
            loc = loc + tau * z[pair_idx]
        pm.Deterministic("mu_average", mu.mean())
        if all((ph, lang) in cells for ph in PHENOMENA for lang in LANGUAGES):
            zh = [cells.index((ph, "zh")) for ph in PHENOMENA]
            en = [cells.index((ph, "en")) for ph in PHENOMENA]
            pm.Deterministic("mu_zh_minus_en", (mu[zh] - mu[en]).mean())
        pm.StudentT("delta", nu=nu, mu=loc, sigma=sigma, observed=delta)
        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=chains,
            target_accept=0.9,
            random_seed=seed,
            progressbar=False,
        )
    return idata, cells


def summarise(idata, cells, model_name):
    import arviz as az

    post = idata.posterior
    names = [p for p in PARAMETERS if p in post]
    rhat = az.rhat(idata, var_names=names)
    ess = az.ess(idata, var_names=names, method="bulk")
    entries = [("mu", ph, lang, {"cell": i}) for i, (ph, lang) in enumerate(cells)]
    entries += [(name, "", "", {}) for name in names if name != "mu"]
    rows = []
    for name, ph, lang, sel in entries:
        x = np.asarray(post[name].isel(sel)).ravel()
        q = np.percentile(x, [5.5, 94.5, 2.5, 97.5])
        rows.append({
            "model": model_name,
            "parameter": name,
            "phenomenon": ph,
            "language": lang,
            "mean": round(float(x.mean()), 3),
            "sd": round(float(x.std(ddof=1)), 3),
            "eti89_lb": round(float(q[0]), 3),
            "eti89_ub": round(float(q[1]), 3),
            "eti95_lb": round(float(q[2]), 3),
            "eti95_ub": round(float(q[3]), 3),
            "r_hat": round(float(rhat[name].isel(sel)), 3),
            "ess_bulk": round(float(ess[name].isel(sel))),
        })
    return pd.DataFrame(rows)


def forest_plot(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = ["tab:blue", "tab:orange", "tab:green"]
    models = list(dict.fromkeys(summary["model"]))
    if len(models) > len(colours):
        raise SystemExit(f"the forest plot shows at most {len(colours)} models")
    rows = [(f"{ph}, {lang}", "mu", ph, lang)
            for ph in PHENOMENA for lang in LANGUAGES]
    rows += [
        ("average over cells", "mu_average", "", ""),
        ("Mandarin minus English", "mu_zh_minus_en", "", ""),
        ("beta, per extra token", "beta", "", ""),
    ]
    rows = [r for r in rows if not summary[
        (summary["parameter"] == r[1]) & (summary["phenomenon"] == r[2])
        & (summary["language"] == r[3])].empty]
    # Rows run downwards, with a gap between the cells and the summary rows.
    n_cells = sum(r[1] == "mu" for r in rows)
    ypos = [-(i + 0.6 * (i >= n_cells)) for i in range(len(rows))]
    offsets = np.linspace(0.18, -0.18, len(models)) if len(models) > 1 else [0.0]

    fig, ax = plt.subplots(figsize=(8, 6.5))
    for m, colour, off in zip(models, colours[: len(models)], offsets, strict=True):
        label = m
        for (_, param, ph, lang), y in zip(rows, ypos, strict=True):
            r = summary[(summary["model"] == m) & (summary["parameter"] == param)
                        & (summary["phenomenon"] == ph)
                        & (summary["language"] == lang)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.hlines(y + off, r["eti95_lb"], r["eti95_ub"], color=colour, lw=1)
            ax.hlines(y + off, r["eti89_lb"], r["eti89_ub"], color=colour, lw=3)
            ax.plot(r["mean"], y + off, "o", color=colour, ms=6,
                    markeredgecolor="white", markeredgewidth=1, label=label)
            label = None
    ax.axvline(0, color="grey", lw=1, ls="--")
    ax.grid(axis="x", color="0.9", lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("nats; positive values favour the congruent continuation")
    fig.legend(loc="upper center", ncol=len(models), frameon=False,
               bbox_to_anchor=(0.5, 0.94))
    fig.suptitle("Length-adjusted surprisal difference: posterior mean, "
                 "89% (thick) and 95% (thin) intervals", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", default="results/scores.csv")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--tune", type=int, default=1000)
    ap.add_argument("--chains", type=int, default=4)
    args = ap.parse_args()

    df = pd.read_csv(args.scores)
    tables = []
    for model_name, d in df.groupby("model", sort=False):
        d = d.reset_index(drop=True)
        print(f"fitting {model_name}: {len(d)} items, {d['pair_id'].nunique()} pairs")
        idata, cells = fit(d, args.draws, args.tune, args.chains)
        summ = summarise(idata, cells, model_name)
        print(summ.drop(columns=["model"]).to_string(index=False))
        print(f"divergent transitions: {int(idata.sample_stats['diverging'].sum())}")
        tables.append(summ)
    summary = pd.concat(tables, ignore_index=True)

    os.makedirs(args.outdir, exist_ok=True)
    csv_path = os.path.join(args.outdir, "length_adjusted_summary.csv")
    summary.to_csv(csv_path, index=False)
    print(f"wrote {csv_path}")
    png_path = os.path.join(args.outdir, "length_adjusted_forest.png")
    forest_plot(summary, png_path)
    print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
