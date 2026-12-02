"""
Calibration model for favourite buying (PLAN.md step 9), refitted every day. backtest.py imports it.

Model. For a favourite side priced at its mid, with d days to the scheduled close,

    logit(q_hat) = (b_category + b_days * d) * logit(mid)

with no intercept and one slope per Kalshi category (never a pooled slope). A slope above 1 means favourites in that
category win more often than their price says.

Daily refit. At each decision (00:00 New York) the model is fitted on the universe rows with a mid of 85c to 97c and a
side ask or bid in 85-97c, observed in the previous TRAIN_DAYS days and settled before the decision, each row with equal
weight. A category is fitted, and gets predictions that day, only with at least MIN_CATEGORY_EVENTS distinct events in
its window. The fit is ridge-penalised maximum likelihood (Newton steps): each slope is pulled toward 1 (price is right)
and b_days toward 0, with penalty RIDGE on every coefficient; the b_days column is scaled by 1/10 for conditioning.

Uncertainty. Sigma = (X'WX + RIDGE * I)^-1 at the fitted coefficients. Each prediction's design row g is also the
gradient of eta in the coefficients, so se = sqrt(g' Sigma g) and the lower bound is q_lo = sigmoid(eta - ENTRY_Z * se).
Sigma treats rows as independent; rows of one market across days are correlated, so se is too small.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from scipy.special import expit, logit

from config import TRAIN_DAYS, MIN_CATEGORY_EVENTS, RIDGE, ENTRY_Z, CATEGORY_COLORS

DAY = 86_400


def design(x, days, cat, cats, n_categories):
    """Columns: logit(mid) in its own category's column (fitted categories `cats` only), then days * logit(mid) / 10."""
    column = np.full(n_categories, -1); column[cats] = np.arange(len(cats))
    X = np.zeros((len(x), len(cats) + 1))
    X[np.arange(len(x)), column[cat]] = x
    X[:, -1] = days * x / 10
    return X


def fit_logit(X, y):
    """Ridge-penalised maximum likelihood by Newton steps: slopes pulled toward 1, the (scaled) b_days column toward 0."""
    target = np.r_[np.ones(X.shape[1] - 1), 0.0]
    beta = target.copy()
    for _ in range(100):
        p = expit(X @ beta)
        hessian = X.T @ (X * (p * (1 - p))[:, None]) + RIDGE * np.eye(X.shape[1])
        step = np.linalg.solve(hessian, X.T @ (y - p) - RIDGE * (beta - target))
        beta += step
        if np.abs(step).max() < 1e-10: return beta
    raise RuntimeError("logit did not converge")


def daily_fits(universe, categories, decisions):
    """Refit at every decision and predict that day's universe rows.

    Returns (fits, predicted, train_ts): one row of coefficients and standard errors per fit, the day's rows of fitted
    categories with q_hat, se and q_lo, and the observation times of the training pool (for the validation checks)."""
    index = {c: i for i, c in enumerate(categories)}
    pool = universe.filter("train_ok")
    T = {"ts": pool["ts"].to_numpy(), "settle": pool["settle_ts"].fill_null(np.iinfo(np.int64).max).to_numpy(),
         "x": logit(pool["mid"].to_numpy()), "days": pool["days_to_close"].to_numpy(), "won": pool["won"].to_numpy(),
         "cat": pool["category"].replace_strict(index, return_dtype=pl.Int64).to_numpy(), "event": pool["event_ticker"].to_numpy()}
    today_rows = {k[0]: d for k, d in universe.filter(pl.col("ts") >= decisions[0]).partition_by("ts", as_dict=True).items()}
    fits, predicted = [], []
    for d in decisions:
        lo, hi = np.searchsorted(T["ts"], d - TRAIN_DAYS * DAY), np.searchsorted(T["ts"], d)
        rows = np.arange(lo, hi)[T["settle"][lo:hi] < d]                  # observed in the window and settled before d
        events = pd.Series(T["event"][rows]).groupby(T["cat"][rows]).nunique()
        cats = [c for c, n in events.items() if n >= MIN_CATEGORY_EVENTS]
        if not cats or d not in today_rows: continue
        rows = rows[np.isin(T["cat"][rows], cats)]
        X = design(T["x"][rows], T["days"][rows], T["cat"][rows], cats, len(categories))
        beta = fit_logit(X, T["won"][rows])
        p = expit(X @ beta)                                                # Sigma: inverse Hessian of the penalised fit,
        sigma = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]) + RIDGE * np.eye(X.shape[1]))   # same (scaled) parametrisation
        slopes = dict(zip([categories[c] for c in cats], beta[:-1]))
        se_beta = np.sqrt(np.diag(sigma))                                # coefficient standard errors (rows treated as independent)
        fits.append({"ts": d, **slopes, "b_days": beta[-1] / 10, **{f"se {c}": v for c, v in zip(slopes, se_beta[:-1])},
                     "se b_days": se_beta[-1] / 10, "rows": len(rows), "categories": len(cats),
                     "max_obs_ts": T["ts"][rows].max(), "max_settle_ts": T["settle"][rows].max()})
        today = today_rows[d].filter(pl.col("category").is_in(list(slopes)))
        slope = today["category"].replace_strict(slopes, return_dtype=pl.Float64).to_numpy()
        g = design(logit(today["mid"].to_numpy()), today["days_to_close"].to_numpy(),
                   today["category"].replace_strict(index, return_dtype=pl.Int64).to_numpy(), cats, len(categories))
        eta = g @ beta                                                     # g is also the gradient of eta in beta
        assert np.allclose(eta, (slope + beta[-1] / 10 * today["days_to_close"].to_numpy()) * logit(today["mid"].to_numpy()))
        se = np.sqrt(np.einsum("ij,jk,ik->i", g, sigma, g))
        predicted.append(today.with_columns(pl.Series("q_hat", expit(eta)), pl.Series("se", se),
                                            pl.Series("q_lo", expit(eta - ENTRY_Z * se))))
    return pl.DataFrame(fits, infer_schema_length=None), pl.concat(predicted), T["ts"]


def coefficient_stability(fits, categories, tz, save):
    """Daily category slopes and b_days with 95% bands (categories fitted on at least 10% of days), and a summary table."""
    f = fits.to_pandas().assign(day=lambda x: pd.to_datetime(x["ts"], unit="s", utc=True).dt.tz_convert(tz).dt.tz_localize(None))
    cats = [c for c in categories if c in f.columns and f[c].notna().mean() >= 0.10]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 10), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.35})
    for c in cats:                                                     # alphabetical, as in every category plot
        colour = CATEGORY_COLORS[c]
        top.plot(f["day"], f[c], color=colour, lw=1.3, label=c)
        top.fill_between(f["day"], f[c] - 1.96 * f[f"se {c}"], f[c] + 1.96 * f[f"se {c}"], color=colour, alpha=0.10, lw=0)
    top.axhline(1, color="k", lw=0.9, ls="--", label="1 = price is right")
    top.set(title="Category slope b_category (1 = price is right)", ylabel="slope")
    top.legend(fontsize=9, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.04))
    bottom.plot(f["day"], f["b_days"], color="#3069b2", lw=1.3)
    bottom.fill_between(f["day"], f["b_days"] - 1.96 * f["se b_days"], f["b_days"] + 1.96 * f["se b_days"], color="#3069b2", alpha=0.15, lw=0)
    bottom.axhline(0, color="k", lw=0.9, ls="--")
    bottom.set(title="b_days (change in slope per day to close)", ylabel="b_days")
    for ax in (top, bottom): ax.grid(axis="y", color="0.9", lw=0.8); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Daily refits, Jul 2022 to Apr 2025: coefficients with 95% bands", fontsize=13)
    save(fig, "coefficient_stability")

    rows = []
    for c in cats + ["b_days"]:
        x, se, ref = f[c].dropna(), f[f"se {c}"].dropna(), 0.0 if c == "b_days" else 1.0
        above = np.sign(x - ref).to_numpy()
        rows.append({"coefficient": c, "days fitted": len(x), "median": x.median(), "5th pct": x.quantile(0.05),
                     "95th pct": x.quantile(0.95), "share of days CI excludes reference": ((x - ref).abs() > 1.96 * se).mean(),
                     "share of days above reference": (above > 0).mean(), "sign flips vs reference": int((above[1:] != above[:-1]).sum())})
    return pd.DataFrame(rows).set_index("coefficient")
