"""Single entry point: reproduces every table, figure and number of the paper.

    python main.py            # full run, 5,000 Monte Carlo draws
    python main.py --quick    # 500 draws, for a fast check
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from src import config
from src import data_processing as dp
from src import model
from src import uncertainty as uq
from src import visualization as viz


def build_base(gist, worldsteel):
    rows = dp.build_capacity_rows(gist)
    panel = dp.capacity_panel(rows, include_construction=True, include_announced=False)
    production = dp.production_observations(gist)
    obs = model.matched_observations(panel, production)
    util = model.matched_utilisation(obs)
    k = model.calibration_factors(panel, util, worldsteel["world_crude_steel_mt"])
    ownership = dp.ownership_table(gist)
    return rows, panel, production, obs, util, k, ownership


def retire_ramp(year: int) -> float:
    """Scenario shocks phase in linearly: 0 in 2025, full effect in 2030."""
    return min(max((year - config.BASE_YEAR) / (config.TARGET_YEAR - config.BASE_YEAR), 0), 1)


def scenario_panel(rows, scen: dict, year: int) -> tuple[pd.DataFrame, float]:
    """Capacity panel for one year of a physical scenario and its BF retirement share."""
    panel = dp.capacity_panel(rows, years=[year], include_announced=scen["include_announced"])
    return panel, scen["bf_retire"] * retire_ramp(year)


def main(n_sim: int) -> dict:
    t0 = time.time()
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    results: dict = {"n_simulations": n_sim}

    # ---- 1. Data ---------------------------------------------------------
    gist, worldsteel = dp.load_gist(), dp.load_worldsteel()
    rows, panel, production, obs, util, k, ownership = build_base(gist, worldsteel)
    results["data"] = {
        "plants": int(gist["Plant data"].shape[0]),
        "capacity_rows": int(len(rows)),
        "matched_plant_years": int(len(obs)),
        "matched_plants": int(obs["plant_id"].nunique()),
        "capacity_2025_mt": float(panel.query("year == 2025")["capacity_ttpa"].sum() / 1000),
        "capacity_2030_mt": float(panel.query("year == 2030")["capacity_ttpa"].sum() / 1000),
        "reported_coverage_2024": float(
            production.query("year == 2024")["production_ttpa"].sum() / 1000
            / worldsteel["world_crude_steel_mt"][2024]),
        "bf_share_capacity_2025": float(
            panel.query("year == 2025 and technology == 'BF-BOF'")["capacity_ttpa"].sum()
            / panel.query("year == 2025")["capacity_ttpa"].sum()),
    }
    results["utilisation_matched"] = util.round(4).to_dict()
    results["calibration_k"] = {int(y): round(v, 4) for y, v in k.items()}
    k_future = float(k.mean())

    # ---- 2. Deterministic pipeline (central values) ---------------------
    plant_em = model.plant_emissions(panel, util, k, k_future)
    sector = plant_em.groupby("year")[["production_ttpa", "emissions_tco2"]].sum()
    sector["production_mt"] = sector["production_ttpa"] / 1000
    sector["emissions_mt"] = sector["emissions_tco2"] / 1e6
    sector["intensity"] = sector["emissions_mt"] / sector["production_mt"]
    sector[["production_mt", "emissions_mt", "intensity"]].to_csv(config.TABLE_DIR / "sector_baseline.csv")
    results["sector_baseline"] = sector[["production_mt", "emissions_mt", "intensity"]].round(3).to_dict("index")
    ws_int = worldsteel["co2_intensity_tco2_per_t_2024"]["global_average"]
    results["validation_intensity_2024"] = {"model": float(sector.loc[2024, "intensity"]), "worldsteel": ws_int}

    companies = model.company_totals(plant_em, ownership)
    matched = model.match_worldsteel(companies, worldsteel["top_companies_2025_mt"], 2025)
    reg = model.calibration_regression(matched)
    matched.to_csv(config.TABLE_DIR / "validation_companies_2025.csv", index=False)
    results["company_validation"] = reg

    # ---- 3. Monte Carlo inputs -------------------------------------------
    util_boot = uq.bootstrap_utilisation(obs, n_sim)
    p2030 = panel[panel["year"] == config.TARGET_YEAR]
    cap_df, cap_mat = uq.company_capacity_matrix(p2030, ownership)
    valid = matched.dropna(subset=["modelled_mt"])
    attribution_sigma = float(np.log(valid["reported_mt"] / valid["modelled_mt"]).std(ddof=1))
    results["company_validation"]["attribution_sigma_log"] = attribution_sigma
    draws = uq.draw_inputs(util_boot, k, n_sim, n_companies=len(cap_df), attribution_sigma=attribution_sigma)
    results["utilisation_bootstrap_90"] = {
        t: [float(np.percentile(util_boot[:, j], 5)), float(np.percentile(util_boot[:, j], 95))]
        for j, t in enumerate(config.TECHNOLOGIES)}

    # ---- 4. 2030 exposure, S0 Baseline, three carbon prices --------------
    names = cap_df.index.to_numpy()
    central_2030 = companies[companies["year"] == config.TARGET_YEAR]
    central_2030 = central_2030[~central_2030["company"].isin(config.NON_COMPANIES)]
    top = central_2030.nlargest(config.TOP_N_COMPANIES, "production_ttpa")["company"].tolist()
    idx = [int(np.where(names == c)[0][0]) for c in top]

    exposure = central_2030.set_index("company").loc[top, ["production_ttpa", "emissions_tco2",
                                                           "intensity_tco2_t", "bf_share"]]
    exposure = pd.DataFrame({
        "company": top,
        "production_mt": exposure["production_ttpa"].to_numpy() / 1000,
        "emissions_mt": exposure["emissions_tco2"].to_numpy() / 1e6,
        "intensity": exposure["intensity_tco2_t"].to_numpy(),
        "bf_share": exposure["bf_share"].to_numpy(),
    })
    sector_cost, sims = {}, {}
    for label, price in config.CARBON_PRICES.items():
        tag = f"${price:.0f}"
        sim = uq.simulate(cap_mat, draws, price)
        sims[tag] = sim
        central = model.climate_var(central_2030.set_index("company").loc[top].reset_index(), price)
        exposure[f"net_cost_bn_{tag}"] = central["net_carbon_cost_usd"].to_numpy() / 1e9
        exposure[f"var_central_{tag}"] = central["climate_var_pct"].to_numpy()
        v = sim["company_var_pct"][:, idx]
        exposure[f"var_median_{tag}"] = np.nanmedian(v, 0)
        exposure[f"var_p05_{tag}"] = np.nanpercentile(v, 5, 0)
        exposure[f"var_p95_{tag}"] = np.nanpercentile(v, 95, 0)
        exposure[f"p_var_gt_100_{tag}"] = (v > 100).mean(0)
        sector_cost[tag] = uq.summarise(sim["net_cost_bn"])
        sector_cost[tag]["scenario"] = label
    exposure.to_csv(config.TABLE_DIR / "company_exposure_2030.csv", index=False)
    results["sector_net_cost_2030_bn"] = sector_cost
    results["sector_emissions_2030_S0"] = uq.summarise(sims["$100"]["emissions_mt"])
    results["sector_var_pct_2030"] = {t: uq.summarise(s["sector_var_pct"]) for t, s in sims.items()}

    # Ranking robustness: is the #1 exposure really above #2? (Lab 3 Q10)
    cost = sims["$100"]["company_net_cost_bn"][:, idx]
    order = np.argsort(-np.median(cost, 0))
    results["ranking"] = {
        "first": top[order[0]], "second": top[order[1]],
        "p_first_gt_second": float((cost[:, order[0]] > cost[:, order[1]]).mean()),
    }
    results["companies_var_gt_100_at_100"] = int((exposure["var_median_$100"] > 100).sum())
    results["companies_var_gt_100_at_50"] = int((exposure["var_median_$50"] > 100).sum())
    results["companies_var_gt_100_at_150"] = int((exposure["var_median_$150"] > 100).sum())

    # ---- 5. Sensitivity ----------------------------------------------------
    sens_em = uq.sensitivity(cap_mat, draws, 100.0, "emissions_mt")
    sens_cost = uq.sensitivity(cap_mat, draws, 100.0, "net_cost_bn")
    sens_var = uq.sensitivity(cap_mat, draws, 100.0, "sector_var_pct")
    sens_var.to_csv(config.TABLE_DIR / "sensitivity_sector_var_2030.csv", index=False)
    results["sensitivity_sector_var"] = sens_var.set_index("input fixed")[["median", "rel_half_width", "width_reduction_pct"]].round(4).to_dict("index")
    sens_em.to_csv(config.TABLE_DIR / "sensitivity_emissions_2030.csv", index=False)
    sens_cost.to_csv(config.TABLE_DIR / "sensitivity_net_cost_2030.csv", index=False)
    results["sensitivity_emissions"] = sens_em.set_index("input fixed")[["rel_half_width", "width_reduction_pct"]].round(4).to_dict("index")
    results["sensitivity_net_cost"] = sens_cost.set_index("input fixed")[["rel_half_width", "width_reduction_pct"]].round(4).to_dict("index")

    # ---- 6. Physical scenarios, 2026-2030 fan ----------------------------
    fan_rows, scen_2030 = [], {}
    base_2025 = float(sector.loc[config.BASE_YEAR, "emissions_mt"])
    for scen_name, scen in config.PHYSICAL_SCENARIOS.items():
        for year in range(config.BASE_YEAR, config.TARGET_YEAR + 1):
            pan_y, retire = scenario_panel(rows, scen, year)
            _, mat_y = uq.company_capacity_matrix(pan_y, ownership, bf_retire=retire)
            util_mult = 1 - (1 - scen["util_mult"]) * retire_ramp(year)
            sim = uq.simulate(mat_y, draws, 100.0, util_mult=util_mult)
            fan_rows.append({"scenario": scen_name, "year": year, **uq.summarise(sim["emissions_mt"])})
            if year == config.TARGET_YEAR:
                p_up = float((sim["emissions_mt"] > base_2025).mean())
                scen_2030[scen_name] = {
                    "emissions": uq.summarise(sim["emissions_mt"]),
                    "net_cost_100": uq.summarise(sim["net_cost_bn"]),
                    "p_above_2025": p_up, "ipcc": uq.ipcc_word(p_up),
                }
    fan = pd.DataFrame(fan_rows)
    fan.to_csv(config.TABLE_DIR / "fan_emissions.csv", index=False)
    results["scenarios_2030"] = scen_2030
    meds = [v["emissions"]["median"] for v in scen_2030.values()]
    s0 = scen_2030["S0 Baseline"]["emissions"]
    results["scenario_gap_vs_width"] = {"largest_gap_mt": max(meds) - min(meds),
                                        "s0_interval_width_mt": s0["p95"] - s0["p05"]}

    # ---- 7. Back-test on the official series (Lab 5, Part B) -------------
    hist_int = float(sector.loc[2020:2025, "emissions_mt"].sum() / sector.loc[2020:2025, "production_mt"].sum())
    series = pd.DataFrame({"year": list(worldsteel["world_crude_steel_mt"]),
                           "value": [v * hist_int for v in worldsteel["world_crude_steel_mt"].values()]})
    series.to_csv(config.TABLE_DIR / "history_emissions_series.csv", index=False)
    bt = uq.backtest(series, holdout=5)
    bt.to_csv(config.TABLE_DIR / "backtest.csv", index=False)
    rolling = uq.rolling_backtest(series)
    rolling.to_csv(config.TABLE_DIR / "backtest_rolling.csv")
    results["backtest"] = {
        m: {"inside": int(g["inside"].sum()), "of": int(len(g)),
            "p_this_many_misses_if_calibrated": uq.binomial_tail(len(g), int((~g["inside"]).sum()), 0.10)
            if (~g["inside"]).sum() > 0 else 1.0}
        for m, g in bt.groupby("model")}
    results["backtest_rolling"] = {f"{m}_h{h}": round(float(r["mean"]), 3) for (m, h), r in rolling.iterrows()}
    results["history_intensity"] = hist_int

    # ---- 8. Break-even carbon price ---------------------------------------
    be = model.breakeven_carbon_price()
    results["breakeven_usd_per_tco2"] = be.round(1).to_dict()

    # ---- 9. Figures and dashboard ------------------------------------------
    viz.capacity_mix(panel)
    viz.validation_scatter(matched, reg)
    viz.top_exposure(exposure)
    viz.var_bubble(exposure)
    viz.fan_chart(sector.loc[2020:2025, "emissions_mt"], fan)
    viz.backtest_plot(series, bt)
    viz.tornado(sens_var, "What drives the range of sector Climate VaR (2030, $100)?", "fig_sensitivity.png")
    viz.tornado(sens_em, "What drives the range of 2030 sector emissions?", "fig_sensitivity_emissions.png")
    viz.breakeven_plot(be)
    viz.dashboard(exposure, sector_cost, config.OUTPUT_DIR / "dashboard.html")

    (config.OUTPUT_DIR / "results.json").write_text(json.dumps(results, indent=2, default=float))
    print(f"Done in {time.time() - t0:.0f}s. Outputs in {config.OUTPUT_DIR}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="500 draws instead of 5,000")
    args = parser.parse_args()
    main(500 if args.quick else config.N_SIMULATIONS)
