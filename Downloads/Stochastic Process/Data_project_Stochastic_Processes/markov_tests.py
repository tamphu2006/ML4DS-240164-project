"""
Markov-chain test of the random walk (McQueen & Thorley, 1991), extended to orders 2 and 3.

Usage:  python markov_tests.py [data_dir] [out_dir]   (defaults: . and out)

For each series x horizon (daily / weekly / monthly):
  I_t = 1 if R_t > mean(R) (High), 0 otherwise (Low)
  lambda_h = P(I_t = 0 | history h)  estimated as N_h / (N_h + M_h)

Tests (all likelihood-ratio G^2, chi-square reference):
  Order 2:  H1  lambda_00 = lambda_11                          df = 1
            H2  lambda_00 = lambda_01 = lambda_10 = lambda_11  df = 3
  Order 3:  H1  lambda_000 = lambda_111                        df = 1
            H2  all 8 lambda_ijk equal                         df = 7
            H3  lambda_0jk = lambda_1jk for all j,k            df = 4
                (3rd lag adds nothing once the last 2 are known)
H2 also gets a permutation p-value (shuffle the 0/1 sequence).
H3 gets a parametric-bootstrap p-value (simulate the fitted second-order chain).
All p-values are also adjusted for multiple testing (Benjamini-Hochberg).
"""
import sys, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

FILES = {
    "S&P 500":  ("sp500.csv",   "close"),
    "VN-Index": ("vni.csv",     "close"),
    "CSI 300":  ("csi300.csv",  "close"),
    "Gold US":  ("gold_us.csv", "close"),
    "Gold CN":  ("gold_cn.csv", "close"),
    "Gold VN":  ("gold_vn.csv", "mid"),
}
N_PERM = 10_000
rng = np.random.default_rng(314)
rng_boot = np.random.default_rng(2026)


def load_prices(path, col):
    d = pd.read_csv(path, parse_dates=["date"])
    d = d.dropna(subset=[col]).drop_duplicates("date").sort_values("date")
    return d.set_index("date")[col]


def returns(p, horizon):
    if horizon == "weekly":
        p = p.resample("W-FRI").last().dropna()
    elif horizon == "monthly":
        p = p.resample("ME").last().dropna()
    return (100 * np.log(p).diff()).dropna()


def history_codes(I, k):
    """Integer code of (I_{t-k},...,I_{t-1}) for t = k..T-1; oldest lag is the highest bit."""
    T = len(I)
    code = np.zeros(T - k, dtype=int)
    for lag in range(k, 0, -1):
        code = code * 2 + I[k - lag:T - lag]
    return code, I[k:]


def counts(I, k):
    """2^k x 2 table: column 0 = N_h (next is Low), column 1 = M_h (next is High)."""
    code, nxt = history_codes(I, k)
    return np.stack([np.bincount(code[nxt == 0], minlength=2**k),
                     np.bincount(code[nxt == 1], minlength=2**k)], axis=1)


def loglik(tab):
    """Binomial log-likelihood of a table, each row with its own MLE."""
    n = tab.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ll = np.where(tab > 0, tab * np.log(tab / n), 0.0)
    return ll.sum()


def lrt_equal_rows(tab):
    """G^2 for 'all rows of tab share one probability'."""
    g = 2 * (loglik(tab) - loglik(tab.sum(0, keepdims=True)))
    return g, tab.shape[0] - 1


def tests(I):
    out = {}
    c2, c3 = counts(I, 2), counts(I, 3)
    # Order 2
    out["O2_H1"] = lrt_equal_rows(c2[[0, 3]])          # rows 00 and 11
    out["O2_H2"] = lrt_equal_rows(c2)
    # Order 3
    out["O3_H1"] = lrt_equal_rows(c3[[0, 7]])          # rows 000 and 111
    out["O3_H2"] = lrt_equal_rows(c3)
    # H3: within each (j,k), rows 0jk and 1jk equal -> sum of 4 independent 2-row tests
    g3 = sum(lrt_equal_rows(c3[[jk, 4 + jk]])[0] for jk in range(4))
    out["O3_H3"] = (g3, 4)
    return c2, c3, out


def perm_pvalue(I, k, g_obs):
    gs = np.empty(N_PERM)
    for b in range(N_PERM):
        gs[b] = lrt_equal_rows(counts(rng.permutation(I), k))[0]
    return (1 + (gs >= g_obs).sum()) / (N_PERM + 1)


N_BOOT = 2_000


def h3_boot_pvalue(I, g_obs):
    """Parametric bootstrap p-value for H3.
    Shuffling is not a valid null for H3 (its null allows second-order dependence), so we
    simulate N_BOOT chains from the fitted second-order chain, starting from the observed
    first two states, and recompute G^2 for H3 on each."""
    T = len(I)
    c2 = counts(I, 2)
    lam2 = c2[:, 0] / np.maximum(c2.sum(1), 1)
    X = np.empty((N_BOOT, T), dtype=int)
    X[:, :2] = I[:2]
    for t in range(2, T):
        code = 2 * X[:, t - 2] + X[:, t - 1]
        X[:, t] = (rng_boot.random(N_BOOT) >= lam2[code]).astype(int)   # 0 (low) with prob lambda
    code3 = 4 * X[:, :-3] + 2 * X[:, 1:-2] + X[:, 2:-1]
    nxt = X[:, 3:]
    idx = (np.arange(N_BOOT)[:, None] * 16 + code3 * 2 + nxt).ravel()
    tab = np.bincount(idx, minlength=N_BOOT * 16).reshape(N_BOOT, 8, 2).astype(float)

    def ll(t):
        n = t.sum(-1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(t > 0, t * np.log(t / n), 0.0).sum(axis=(-1, -2))
    g = np.zeros(N_BOOT)
    for jk in range(4):
        pair = tab[:, [jk, 4 + jk], :]
        g += 2 * (ll(pair) - ll(pair.sum(1, keepdims=True)))
    return (1 + (g >= g_obs).sum()) / (N_BOOT + 1)


def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1)
    return out


def main(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    test_rows, lam_rows = [], []
    for name, (f, col) in FILES.items():
        p = load_prices(data_dir / f, col)
        for hz in ["daily", "weekly", "monthly"]:
            R = returns(p, hz)
            I = (R.values > R.mean()).astype(int)
            c2, c3, res = tests(I)
            for k, c in [(2, c2), (3, c3)]:
                histories = ["".join(map(str, h)) for h in itertools.product([0, 1], repeat=k)]
                code, _ = history_codes(I, k)
                Rnext = R.values[k:]
                for h, row in zip(range(2**k), c):
                    n = row.sum()
                    lam = row[0] / n if n else np.nan
                    lam_rows.append(dict(market=name, horizon=hz, order=k, history=histories[h],
                                         N_low=row[0], M_high=row[1], n=n, lambda_hat=lam,
                                         se=np.sqrt(lam * (1 - lam) / n) if n else np.nan,
                                         mean_next_return=Rnext[code == h].mean() if n else np.nan))
            for t, (g, df) in res.items():
                order, hyp = int(t[1]), t[3:]
                r = dict(market=name, horizon=hz, T=len(R), start=R.index[0].date(), end=R.index[-1].date(),
                         order=order, test=hyp, G2=g, df=df, p_value=stats.chi2.sf(g, df),
                         min_cell=(c2 if order == 2 else c3).sum(1).min())
                if hyp == "H1":
                    c = c2 if order == 2 else c3
                    lo, hi = c[0, 0] / c[0].sum(), c[-1, 0] / c[-1].sum()
                    r["lambda_low_run"], r["lambda_high_run"] = lo, hi
                    r["direction"] = "mean reversion" if hi > lo else "momentum"
                if hyp == "H2":
                    r["p_perm"] = perm_pvalue(I, order, g)
                if hyp == "H3":
                    r["p_boot"] = h3_boot_pvalue(I, g)
                test_rows.append(r)
            print(f"done {name} {hz}", flush=True)
    tests_df = pd.DataFrame(test_rows)
    tests_df["q_BH"] = bh(tests_df.p_value)
    tests_df.to_csv(out_dir / "test_results.csv", index=False)
    pd.DataFrame(lam_rows).to_csv(out_dir / "transition_probabilities.csv", index=False)


if __name__ == "__main__":
    args = sys.argv[1:] + [".", "out"][len(sys.argv[1:]):]
    main(args[0], args[1])
