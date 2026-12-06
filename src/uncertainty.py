"""Uncertainty quantification (Session 4, Labs 3 and 5).

- bootstrap of matched utilisation by technology (epistemic, sampling);
- Monte Carlo over utilisation, calibration factor, emission factors and the
  financial proxies, run separately for every physical scenario and carbon price
  (scenario uncertainty is never averaged into a probability);
- one-at-a-time sensitivity (which input drives the range);
- back-test of linear vs log-linear trend bands on the official series.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from src import config

TECHS = config.TECHNOLOGIES


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def bootstrap_utilisation(obs: pd.DataFrame, n: int, seed: int = config.SEED) -> np.ndarray:
    """(n x 4) bootstrap draws of pooled utilisation per technology.

    Plants (not plant-years) are resampled, since years of one plant are not
    independent. A technology with fewer than 5 plants borrows the pooled draw.
    """
    rng = np.random.default_rng(seed)
    per_plant = obs.groupby(["plant_id", "technology"], as_index=False)[
        ["production_ttpa", "capacity_ttpa"]
    ].sum()

    def draw(df: pd.DataFrame) -> np.ndarray:
        prod, cap = df["production_ttpa"].to_numpy(), df["capacity_ttpa"].to_numpy()
        idx = rng.integers(0, len(df), size=(n, len(df)))
        return prod[idx].sum(1) / cap[idx].sum(1)

    pooled = draw(per_plant)
    out = np.empty((n, len(TECHS)))
    for j, tech in enumerate(TECHS):
        sub = per_plant[per_plant["technology"] == tech]
        out[:, j] = draw(sub) if len(sub) >= 5 else pooled
    return out


def company_capacity_matrix(
    panel_year: pd.DataFrame, ownership: pd.DataFrame, bf_retire: float = 0.0
) -> tuple[pd.DataFrame, np.ndarray]:
    """Equity-weighted capacity (ttpa) per company x technology for one year."""
    merged = panel_year.merge(ownership, on="plant_id", how="left")
    merged["company"] = merged["company"].fillna("Unknown owner")
    merged["share"] = merged["share"].fillna(1.0)
    merged["cap"] = merged["capacity_ttpa"] * merged["share"]
    merged.loc[merged["technology"].eq("BF-BOF"), "cap"] *= 1 - bf_retire
    mat = merged.pivot_table(index="company", columns="technology", values="cap", aggfunc="sum")
    mat = mat.reindex(columns=TECHS).fillna(0.0)
    return mat, mat.to_numpy()


@dataclass
class Draws:
    """All random inputs of one simulation (n draws each)."""

    util: np.ndarray          # n x 4, matched utilisation
    k: np.ndarray             # n, calibration factor (coverage + year-to-year noise)
    ef_mult: np.ndarray       # n x 4, multiplier on emission factors
    steel_price: np.ndarray   # n, USD / t
    margin: np.ndarray        # n, EBITDA margin
    pass_through: np.ndarray  # n
    attribution: np.ndarray | None = None  # n x C, company attribution error (lognormal)


def draw_inputs(util_boot: np.ndarray, k_hist: pd.Series, n: int, seed: int = config.SEED,
                n_companies: int = 0, attribution_sigma: float = 0.0) -> Draws:
    """Random inputs. attribution_sigma is the sd of log(reported / modelled)
    company output in the validation set: it adds the epistemic error of
    ownership attribution to company results only (not to the sector total)."""
    rng = np.random.default_rng(seed + 1)
    util = util_boot[rng.integers(0, len(util_boot), n)]
    # k varies across calibration years (aleatoric, market cycle): Normal(mean, sd)
    k = rng.normal(k_hist.mean(), k_hist.std(ddof=1), n)
    ef = np.column_stack([rng.triangular(lo, 1.0, hi, n) for lo, hi in
                          (config.EF_MULT_RANGES[t] for t in TECHS)])
    tri = lambda p: rng.triangular(p[0], p[1], p[2], n)  # noqa: E731
    attribution = rng.lognormal(0.0, attribution_sigma, (n, n_companies)) if n_companies else None
    return Draws(util, k, ef, tri(config.STEEL_PRICE_USD_T), tri(config.EBITDA_MARGIN),
                 tri(config.PASS_THROUGH), attribution)


def fix_at_median(draws: Draws, field: str) -> Draws:
    """Copy of draws with one input replaced by its median (sensitivity)."""
    values = {f: getattr(draws, f) for f in draws.__dataclass_fields__}
    arr = values[field]
    if arr is None:
        return draws
    values[field] = np.broadcast_to(np.median(arr, axis=0), arr.shape).copy()
    return Draws(**values)


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------
def simulate(cap_matrix: np.ndarray, draws: Draws, carbon_price: float, util_mult: float = 1.0) -> dict:
    """Propagate the draws through the model for one year and one scenario.

    Returns arrays with one value per draw:
    sector production (Mt), emissions (MtCO2), net carbon cost (USD bn), and
    per-company emissions, net cost and Climate VaR (n x companies).
    """
    u = np.clip(draws.util * draws.k[:, None] * util_mult, 0, 1.0)            # n x 4
    ef = np.array([config.EMISSION_FACTORS[t] for t in TECHS]) * draws.ef_mult  # n x 4
    prod_c = u @ cap_matrix.T / 1000                                          # n x C, Mt
    em_c = (u * ef) @ cap_matrix.T / 1000                                     # n x C, MtCO2
    keep = (1 - draws.pass_through)[:, None]
    net_cost_c = em_c * carbon_price * keep / 1000                                  # USD bn
    ebitda_c = prod_c * (draws.steel_price * draws.margin)[:, None] / 1000         # USD bn
    sector_cost, sector_ebitda = net_cost_c.sum(1), ebitda_c.sum(1)
    # Attribution error scales a company's output (production and emissions
    # together), so it moves its cost but not its VaR ratio.
    att = draws.attribution
    if att is None or att.shape[1] != cap_matrix.shape[0]:
        att = 1.0  # scenario panels have another company set; only sector totals are used there
    with np.errstate(divide="ignore", invalid="ignore"):
        var_c = np.where(ebitda_c > 0, net_cost_c / ebitda_c * 100, np.nan)
    return {
        "production_mt": prod_c.sum(1),
        "emissions_mt": em_c.sum(1),
        "net_cost_bn": sector_cost,
        "sector_var_pct": sector_cost / sector_ebitda * 100,
        "company_emissions_mt": em_c * att,
        "company_net_cost_bn": net_cost_c * att,
        "company_var_pct": var_c,
    }


def summarise(values: np.ndarray, level: float = 0.90) -> dict:
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    q = np.nanpercentile(values, [lo, 25, 50, 75, hi])
    return {"p05": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p95": q[4],
            "rel_half_width": (q[4] - q[0]) / (2 * q[2]) if q[2] else np.nan}


def sensitivity(cap_matrix: np.ndarray, draws: Draws, carbon_price: float, key: str) -> pd.DataFrame:
    """One-at-a-time: fix each input at its median, report the remaining width."""
    base = summarise(simulate(cap_matrix, draws, carbon_price)[key])
    rows = [{"input fixed": "none (all vary)", **base}]
    labels = {"util": "Utilisation (bootstrap)", "k": "Calibration factor (year-to-year)",
              "ef_mult": "Emission factors", "steel_price": "Steel price",
              "margin": "EBITDA margin", "pass_through": "Cost pass-through",
              "attribution": "Company attribution"}
    for field, label in labels.items():
        res = summarise(simulate(cap_matrix, fix_at_median(draws, field), carbon_price)[key])
        rows.append({"input fixed": label, **res})
    out = pd.DataFrame(rows)
    out["width_reduction_pct"] = (1 - out["rel_half_width"] / base["rel_half_width"]) * 100
    return out


# --------------------------------------------------------------------------
# Back-test (Lab 5, Part B)
# --------------------------------------------------------------------------
def fit_predict(train: pd.DataFrame, horizon_years, model: str, level: float = 0.90) -> pd.DataFrame:
    """OLS trend with Student-t prediction interval (Session 4, appendix A).

    model='linear': value ~ year; model='loglinear': log(value) ~ year, the
    interval is computed on the log scale and exponentiated.
    """
    years = train["year"].to_numpy(float)
    y = train["value"].to_numpy(float)
    if model == "loglinear":
        y = np.log(y)
    centre = years.mean()
    X = np.column_stack([np.ones_like(years), years - centre])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    dof = len(y) - 2
    s2 = ((y - X @ beta) ** 2).sum() / dof
    t_new = np.asarray(horizon_years, float)
    Xn = np.column_stack([np.ones_like(t_new), t_new - centre])
    mean = Xn @ beta
    lev = np.einsum("ij,jk,ik->i", Xn, xtx_inv, Xn)
    half = stats.t.ppf((1 + level) / 2, dof) * np.sqrt(s2 * (1 + lev))
    lo, hi = mean - half, mean + half
    if model == "loglinear":
        mean, lo, hi = np.exp(mean), np.exp(lo), np.exp(hi)
    return pd.DataFrame({"year": t_new.astype(int), "mean": mean, "lo": lo, "hi": hi})


def backtest(series: pd.DataFrame, holdout: int = 5, level: float = 0.90) -> pd.DataFrame:
    """Hold out the last `holdout` years and score both trend models."""
    train, test = series.iloc[:-holdout], series.iloc[-holdout:]
    frames = []
    for model in ["linear", "loglinear"]:
        pred = fit_predict(train, test["year"], model, level)
        pred = pred.merge(test, on="year").assign(model=model)
        pred["inside"] = pred["value"].between(pred["lo"], pred["hi"])
        frames.append(pred)
    return pd.concat(frames, ignore_index=True)


def rolling_backtest(series: pd.DataFrame, min_train: int = 8, horizons=(1, 2, 3),
                     level: float = 0.90) -> pd.DataFrame:
    """Rolling-origin back-test: coverage by model and horizon."""
    rows = []
    for end in range(min_train, len(series)):
        train = series.iloc[:end]
        for h in horizons:
            if end + h - 1 >= len(series):
                continue
            actual = series.iloc[end + h - 1]
            for model in ["linear", "loglinear"]:
                p = fit_predict(train, [actual["year"]], model, level).iloc[0]
                rows.append({"model": model, "horizon": h,
                             "inside": p["lo"] <= actual["value"] <= p["hi"]})
    return pd.DataFrame(rows).groupby(["model", "horizon"])["inside"].agg(["mean", "count"])


def binomial_tail(n: int, misses: int, miss_rate: float) -> float:
    """P(X >= misses) for X ~ Bin(n, miss_rate) (Eight Stations, station 4)."""
    return float(stats.binom.sf(misses - 1, n, miss_rate))


IPCC_SCALE = [
    (0.99, "virtually certain"), (0.90, "very likely"), (0.66, "likely"),
    (0.33, "about as likely as not"), (0.10, "unlikely"), (0.01, "very unlikely"),
    (0.0, "exceptionally unlikely"),
]


def ipcc_word(p: float) -> str:
    """Calibrated IPCC likelihood term for a probability (Session 4)."""
    for threshold, word in IPCC_SCALE:
        if p >= threshold:
            return word
    return "exceptionally unlikely"
