"""Build LaTeX tables from the CSV outputs.  Usage: python make_tables.py <results_dir>"""
import sys
from pathlib import Path
import pandas as pd

d = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
t = pd.read_csv(d / "test_results.csv")
lam = pd.read_csv(d / "transition_probabilities.csv", dtype={"history": str})
desc = pd.read_csv(d / "descriptives.csv")
rob = pd.read_csv(d / "robustness_thresholds.csv")
ORDER = ["S&P 500", "VN-Index", "CSI 300", "Gold US", "Gold CN", "Gold VN"]
HZ = ["daily", "weekly", "monthly"]
tex = lambda s: s.replace("&", r"\&")


def stars(q):
    return r"^{**}" if q < 0.05 else (r"^{*}" if q < 0.10 else "")


def pfmt(p, q=None):
    s = "<0.001" if p < 0.001 else f"{p:.3f}"
    return f"${s}{stars(q) if q is not None else ''}$"


def get(mk, hz, order, test):
    return t[(t.market == mk) & (t.horizon == hz) & (t.order == order) & (t.test == test)].iloc[0]


def L(mk, hz, order, h):
    return lam[(lam.market == mk) & (lam.horizon == hz) & (lam.order == order) & (lam.history == h)].iloc[0]


out = {}

# Table: descriptives
rows = []
for mk in ORDER:
    for i, hz in enumerate(HZ):
        r = desc[(desc.market == mk) & (desc.horizon == hz)].iloc[0]
        rows.append(f"{tex(mk) if i == 0 else ''} & {hz.capitalize()} & {r['T']:,} & {r['mean']:.3f} & {r['sd']:.3f} & "
                    f"{r['skew']:.2f} & {r.exkurt:.2f} & {r.ac1:.3f} & {100 * r.zero_share:.1f} \\\\")
    rows.append(r"\addlinespace")
out["descriptives"] = "\n".join(rows[:-1])

# Table: order-2 results
rows = []
for mk in ORDER:
    for i, hz in enumerate(HZ):
        h1, h2 = get(mk, hz, 2, "H1"), get(mk, hz, 2, "H2")
        ls = [L(mk, hz, 2, h) for h in ["00", "01", "10", "11"]]
        rows.append(f"{tex(mk) if i == 0 else ''} & {hz.capitalize()} & "
                    + " & ".join(f"{x.lambda_hat:.3f}" for x in ls)
                    + f" & {pfmt(h1.p_value, h1.q_BH)} & {pfmt(h2.p_value, h2.q_BH)} & {pfmt(h2.p_perm)}"
                    + f" & {ls[0].mean_next_return:+.2f} & {ls[3].mean_next_return:+.2f} \\\\")
    rows.append(r"\addlinespace")
out["order2"] = "\n".join(rows[:-1])

# Table: order-3 results
rows = []
for mk in ORDER:
    for i, hz in enumerate(HZ):
        a, b, c = get(mk, hz, 3, "H1"), get(mk, hz, 3, "H2"), get(mk, hz, 3, "H3")
        rows.append(f"{tex(mk) if i == 0 else ''} & {hz.capitalize()} & {a.lambda_low_run:.3f} & {a.lambda_high_run:.3f} & "
                    f"{pfmt(a.p_value, a.q_BH)} & {pfmt(b.p_value, b.q_BH)} & {pfmt(b.p_perm)} & {pfmt(c.p_value, c.q_BH)} & {pfmt(c.p_boot)} & {int(a.min_cell)} \\\\")
    rows.append(r"\addlinespace")
out["order3"] = "\n".join(rows[:-1])

# Table: third-order history counts, monthly (appendix)
H8 = ["000", "001", "010", "011", "100", "101", "110", "111"]
rows = []
for mk in ORDER:
    cells = []
    for h in H8:
        x = L(mk, "monthly", 3, h)
        cells.append(f"{int(x.N_low)}/{int(x.M_high)}")
    rows.append(f"{tex(mk)} & " + " & ".join(cells) + r" \\")
out["counts3m"] = "\n".join(rows)

# Table: robustness
TH = ["mean", "zero", "median", "past mean"]
rows = []
for mk in ORDER:
    for i, hz in enumerate(HZ):
        cells = []
        for th in TH:
            r = rob[(rob.market == mk) & (rob.horizon == hz) & (rob.threshold == th)].iloc[0]
            cells.append(f"${r.lam11 - r.lam00:+.2f}$ ({'<0.001' if r.p_H1 < 0.001 else f'{r.p_H1:.3f}'})")
        rows.append(f"{tex(mk) if i == 0 else ''} & {hz.capitalize()} & " + " & ".join(cells) + r" \\")
    rows.append(r"\addlinespace")
out["robust"] = "\n".join(rows[:-1])

# Verdict grid
def verdict(mk, hz):
    h1, h2 = get(mk, hz, 2, "H1"), get(mk, hz, 2, "H2")
    dirn = "Mean reversion" if h1.lambda_high_run > h1.lambda_low_run else "Momentum"
    if h1.q_BH < 0.05:
        return r"\textbf{" + dirn + "}"
    if h2.q_BH < 0.05:
        return r"\textbf{Dependence}"
    if min(h1.q_BH, h2.q_BH) < 0.10:
        return "Weak " + dirn.lower()
    return "Not rejected"
out["verdict"] = "\n".join(f"{tex(mk)} & " + " & ".join(verdict(mk, hz) for hz in HZ) + r" \\" for mk in ORDER)

for k, v in out.items():
    (d / f"tab_{k}.tex").write_text(v + "\n")
    print(f"--- {k}\n{v}\n")
