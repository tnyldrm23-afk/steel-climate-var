"""Bottom-up model: capacity -> production -> emissions -> carbon cost -> Climate VaR.

Pipeline (Projects Resources, "Methodology" steps 1-7):
1. active capacity per plant and year (data_processing.capacity_panel);
2. utilisation by technology from plants that report production ("matched"
   plants, Lab 3 B2), rescaled each year so that total production equals the
   official worldsteel figure (fixes the coverage gap found in Lab 3 B1);
3. emissions = production x technology emission factor;
4. company totals with ownership shares from the GIST 'Parent' field;
5. carbon cost = emissions x carbon price; Climate VaR = net carbon cost / EBITDA.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from src import config


# --------------------------------------------------------------------------
# 2. Utilisation
# --------------------------------------------------------------------------
def plant_year_capacity(panel: pd.DataFrame) -> pd.DataFrame:
    """Capacity per (plant, year) and the plant's dominant technology."""
    by_plant = panel.groupby(["plant_id", "year", "technology"], as_index=False)["capacity_ttpa"].sum()
    dominant = (
        by_plant.sort_values("capacity_ttpa", ascending=False)
        .drop_duplicates(["plant_id", "year"])[["plant_id", "year", "technology"]]
    )
    total = by_plant.groupby(["plant_id", "year"], as_index=False)["capacity_ttpa"].sum()
    return total.merge(dominant, on=["plant_id", "year"])


def matched_observations(panel: pd.DataFrame, production: pd.DataFrame) -> pd.DataFrame:
    """Plant-years with both reported production and capacity > 0 (Lab 3 B2).

    Utilisation above 1.2 is treated as a data error (production reported for
    a larger perimeter than the capacity rows) and dropped.
    """
    cap = plant_year_capacity(panel)
    obs = production.merge(cap, on=["plant_id", "year"], how="inner")
    obs = obs[obs["capacity_ttpa"] > 0].copy()
    obs["utilisation"] = obs["production_ttpa"] / obs["capacity_ttpa"]
    return obs[obs["utilisation"].between(0.05, 1.2)].reset_index(drop=True)


def matched_utilisation(obs: pd.DataFrame) -> pd.Series:
    """Pooled utilisation by technology: sum(production) / sum(capacity)."""
    grouped = obs.groupby("technology")[["production_ttpa", "capacity_ttpa"]].sum()
    util = grouped["production_ttpa"] / grouped["capacity_ttpa"]
    pooled = obs["production_ttpa"].sum() / obs["capacity_ttpa"].sum()
    return util.reindex(config.TECHNOLOGIES).fillna(pooled)


def calibration_factors(panel: pd.DataFrame, util: pd.Series, worldsteel_mt: dict) -> pd.Series:
    """Yearly scale k_t so that sum(capacity x u_tech) x k_t = worldsteel total.

    k_t absorbs what plant-level data cannot see: plants below the 500 ttpa
    GIST threshold and the selection bias of plants that report production.
    """
    implied = (
        panel.assign(prod=panel["capacity_ttpa"] * panel["technology"].map(util))
        .groupby("year")["prod"].sum() / 1000
    )
    years = [y for y in implied.index if y in worldsteel_mt]
    return pd.Series({y: worldsteel_mt[y] / implied[y] for y in years}, name="k")


# --------------------------------------------------------------------------
# 3. Production and emissions
# --------------------------------------------------------------------------
def plant_emissions(
    panel: pd.DataFrame,
    util: pd.Series,
    k_by_year: pd.Series,
    k_future: float,
    emission_factors: dict = config.EMISSION_FACTORS,
) -> pd.DataFrame:
    """Production (ttpa) and emissions (tCO2) per capacity row and year."""
    out = panel.copy()
    k = out["year"].map(k_by_year).fillna(k_future)
    out["utilisation"] = (out["technology"].map(util) * k).clip(upper=1.0)
    out["production_ttpa"] = out["capacity_ttpa"] * out["utilisation"]
    out["ef_tco2_t"] = out["technology"].map(emission_factors)
    out["emissions_tco2"] = out["production_ttpa"] * 1000 * out["ef_tco2_t"]
    return out


# --------------------------------------------------------------------------
# 4. Companies
# --------------------------------------------------------------------------
def company_totals(plant_em: pd.DataFrame, ownership: pd.DataFrame) -> pd.DataFrame:
    """Equity-share attribution of production and emissions to parent companies."""
    merged = plant_em.merge(ownership, on="plant_id", how="left")
    merged["company"] = merged["company"].fillna("Unknown owner")
    merged["share"] = merged["share"].fillna(1.0)
    for col in ["production_ttpa", "emissions_tco2", "capacity_ttpa"]:
        merged[col] = merged[col] * merged["share"]
    bf = merged["technology"].eq("BF-BOF")
    merged["bf_capacity_ttpa"] = merged["capacity_ttpa"].where(bf, 0.0)
    totals = merged.groupby(["company", "year"], as_index=False)[
        ["production_ttpa", "emissions_tco2", "capacity_ttpa", "bf_capacity_ttpa"]
    ].sum()
    totals["intensity_tco2_t"] = totals["emissions_tco2"] / (totals["production_ttpa"] * 1000)
    totals["bf_share"] = totals["bf_capacity_ttpa"] / totals["capacity_ttpa"]
    return totals




def match_worldsteel(companies: pd.DataFrame, reference: dict, year: int) -> pd.DataFrame:
    """Modelled vs reported production for the worldsteel top-20 companies."""
    latest = companies[companies["year"] == year]
    rows = []
    for ws_name, reported in reference.items():
        hit = latest[latest["company"].eq(ws_name)]
        modelled = hit["production_ttpa"].sum() / 1000 if len(hit) else np.nan
        rows.append(
            {"worldsteel_name": ws_name, "gist_names": "; ".join(hit["company"].head(3)),
             "reported_mt": reported, "modelled_mt": modelled}
        )
    return pd.DataFrame(rows)


def calibration_regression(matched: pd.DataFrame) -> dict:
    """Methodology step 6: regress reported on modelled output (log-log).

    Leave-one-out predictions give an honest out-of-sample error with n = 20.
    A slope near 1 and intercept near 0 mean no systematic size bias.
    """
    data = matched.dropna(subset=["modelled_mt"])
    data = data[data["modelled_mt"] > 0]
    x = np.log(data[["modelled_mt"]].to_numpy())
    y = np.log(data["reported_mt"].to_numpy())
    model = LinearRegression().fit(x, y)
    pred = cross_val_predict(LinearRegression(), x, y, cv=LeaveOneOut())
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {
        "n": len(data),
        "slope": float(model.coef_[0]),
        "intercept": float(model.intercept_),
        "r2_in_sample": float(model.score(x, y)),
        "r2_loo": float(1 - ss_res / ss_tot),
        "median_abs_pct_error": float(np.median(np.abs(np.exp(pred) / np.exp(y) - 1))),
    }


# --------------------------------------------------------------------------
# 5. Carbon cost and Climate VaR
# --------------------------------------------------------------------------
def climate_var(
    companies: pd.DataFrame,
    carbon_price: float,
    steel_price: float = config.STEEL_PRICE_USD_T[1],
    ebitda_margin: float = config.EBITDA_MARGIN[1],
    pass_through: float = config.PASS_THROUGH[1],
) -> pd.DataFrame:
    """Carbon cost exposure and Climate VaR (central values).

    revenue  = production x steel price (Projects Resources Q3 proxy)
    EBITDA   = revenue x margin
    net cost = emissions x carbon price x (1 - pass-through)
    Climate VaR (%) = net cost / EBITDA x 100. Above 100 %, the carbon bill
    exceeds today's operating profit: a stranded-asset signal.
    """
    out = companies.copy()
    out["revenue_usd"] = out["production_ttpa"] * 1000 * steel_price
    out["ebitda_usd"] = out["revenue_usd"] * ebitda_margin
    out["carbon_cost_usd"] = out["emissions_tco2"] * carbon_price
    out["net_carbon_cost_usd"] = out["carbon_cost_usd"] * (1 - pass_through)
    out["carbon_cost_per_t_usd"] = out["carbon_cost_usd"] / (out["production_ttpa"] * 1000)
    out["climate_var_pct"] = out["net_carbon_cost_usd"] / out["ebitda_usd"] * 100
    out["cost_pct_revenue"] = out["net_carbon_cost_usd"] / out["revenue_usd"] * 100
    return out


def breakeven_carbon_price(
    steel_price: float = config.STEEL_PRICE_USD_T[1],
    ebitda_margin: float = config.EBITDA_MARGIN[1],
    pass_through: float = config.PASS_THROUGH[1],
) -> pd.Series:
    """Carbon price (USD/t) at which net carbon cost wipes out EBITDA, per route."""
    margin_per_t = steel_price * ebitda_margin
    return pd.Series(
        {t: margin_per_t / (ef * (1 - pass_through)) for t, ef in config.EMISSION_FACTORS.items()},
        name="breakeven_usd_per_tco2",
    )
