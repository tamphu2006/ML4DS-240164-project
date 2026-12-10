"""Descriptive statistics, threshold robustness, summary figure and LaTeX tables.
Usage: python extra_analysis.py <data_dir> <results_dir>   (results_dir holds test_results.csv)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import markov_tests as m

data_dir, res_dir = Path(sys.argv[1]), Path(sys.argv[2])
HZ = ["daily", "weekly", "monthly"]
MIN_PAST = {"daily": 250, "weekly": 52, "monthly": 12}

desc, rob = [], []
for name, (f, col) in m.FILES.items():
    p = m.load_prices(data_dir / f, col)
    for hz in HZ:
        R = m.returns(p, hz)
        x = R.values
        desc.append(dict(market=name, horizon=hz, T=len(x), start=R.index[0].date(), end=R.index[-1].date(),
                         mean=x.mean(), sd=x.std(ddof=1), skew=stats.skew(x), exkurt=stats.kurtosis(x),
                         ac1=pd.Series(x).autocorr(1), zero_share=(x == 0).mean()))
        past = R.expanding().mean().shift(1)
        variants = {
            "mean": (x, x > x.mean()),
            "zero": (x, x > 0),
            "median": (x, x > np.median(x)),
            "past mean": (x[MIN_PAST[hz]:], (R > past).values[MIN_PAST[hz]:]),
        }
        if (x == 0).mean() > 0.02:
            nz = x[x != 0]
            variants["mean, no zeros"] = (nz, nz > nz.mean())
        for v, (_, I) in variants.items():
            _, _, res = m.tests(I.astype(int))
            c2 = m.counts(I.astype(int), 2)
            rob.append(dict(market=name, horizon=hz, threshold=v,
                            lam00=c2[0, 0] / c2[0].sum(), lam11=c2[3, 0] / c2[3].sum(),
                            p_H1=stats.chi2.sf(*res["O2_H1"]), p_H2=stats.chi2.sf(*res["O2_H2"])))

desc = pd.DataFrame(desc); rob = pd.DataFrame(rob)
desc.to_csv(res_dir / "descriptives.csv", index=False)
rob.to_csv(res_dir / "robustness_thresholds.csv", index=False)

# ---------- summary figure: lambda_11 - lambda_00 (order 2) ----------
t = pd.read_csv(res_dir / "test_results.csv")
h1 = t[(t.order == 2) & (t.test == "H1")].copy()
h1["diff"] = h1.lambda_high_run - h1.lambda_low_run
order = list(m.FILES)
mat = h1.pivot(index="market", columns="horizon", values="diff").loc[order, HZ]
qm = h1.pivot(index="market", columns="horizon", values="q_BH").loc[order, HZ]
cmap = LinearSegmentedColormap.from_list("div", ["#1b64be", "#efefef", "#c9302c"])
fig, ax = plt.subplots(figsize=(5.2, 3.6))
lim = 0.30
ax.imshow(mat.values, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        q = qm.values[i, j]
        star = "**" if q < 0.05 else ("*" if q < 0.10 else "")
        ax.text(j, i, f"{mat.values[i, j]:+.2f}{star}", ha="center", va="center", fontsize=9, color="#1a1a1a")
ax.set_xticks(range(3)); ax.set_xticklabels([h.capitalize() for h in HZ], fontsize=9)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=9)
ax.set_xticks(np.arange(-.5, 3), minor=True); ax.set_yticks(np.arange(-.5, len(order)), minor=True)
ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="both", length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title(r"$\hat\lambda_{11}-\hat\lambda_{00}$ (second-order chain)", fontsize=10)
fig.text(0.5, 0.01, "Red: mean reversion, blue: momentum.  ** BH q < 0.05,  * q < 0.10", ha="center", fontsize=7.5, color="#555")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(res_dir / "fig_lambda_diff.pdf"); fig.savefig(res_dir / "fig_lambda_diff.png", dpi=200)
print(desc.round(3).to_string()); print(rob.round(3).to_string())
