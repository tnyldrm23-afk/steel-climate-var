"""Figures for the paper and slides, and a self-contained HTML dashboard."""

from __future__ import annotations

import json

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402

TECH_COLORS = {"BF-BOF": "#3b3b3b", "DRI-EAF": "#c0703a", "Scrap-EAF": "#3a8fb7", "Other": "#a0a0a0"}
SCEN_COLORS = {"S0 Baseline": "#1f4e79", "S1 Accelerated BF retirement": "#2e8b57", "S2 Demand slump": "#c0703a"}
PRICE_COLORS = ["#9ecae1", "#4292c6", "#08306b"]

plt.rcParams.update({
    "figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
})


def _save(fig, name: str):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def capacity_mix(panel: pd.DataFrame):
    data = panel.pivot_table(index="year", columns="technology", values="capacity_ttpa", aggfunc="sum") / 1000
    data = data.reindex(columns=config.TECHNOLOGIES).fillna(0)
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.stackplot(data.index, data.T.values, labels=data.columns,
                 colors=[TECH_COLORS[t] for t in data.columns], alpha=0.9)
    ax.set_ylabel("Active crude steel capacity (Mt/yr)")
    ax.set_title("Capacity by route, operating + under construction (GIST Sep 2026)")
    ax.legend(loc="lower left", ncol=4, fontsize=7)
    ax.set_xlim(data.index.min(), data.index.max())
    return _save(fig, "fig_capacity_mix.png")


def validation_scatter(matched: pd.DataFrame, reg: dict):
    d = matched.dropna(subset=["modelled_mt"])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.scatter(d["modelled_mt"], d["reported_mt"], color="#1f4e79", s=22)
    for _, r in d.iterrows():
        ax.annotate(r["worldsteel_name"].split()[0], (r["modelled_mt"], r["reported_mt"]),
                    fontsize=6, xytext=(3, 2), textcoords="offset points")
    lim = [10, 140]
    ax.plot(lim, lim, "--", color="grey", lw=1, label="1:1")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Modelled 2025 production (Mt, equity share)")
    ax.set_ylabel("Reported 2025 production (Mt, worldsteel)")
    ax.set_title(f"Company validation: LOO $R^2$ = {reg['r2_loo']:.2f}, "
                 f"median error {reg['median_abs_pct_error']:.0%}")
    ax.legend()
    return _save(fig, "fig_validation.png")


def top_exposure(exposure: pd.DataFrame, n: int = 15):
    top = exposure.nlargest(n, "net_cost_bn_$100")[::-1]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ypos = np.arange(len(top))
    for i, (label, col) in enumerate(zip(["$50", "$100", "$150"],
                                         ["net_cost_bn_$50", "net_cost_bn_$100", "net_cost_bn_$150"])):
        ax.barh(ypos + (i - 1) * 0.27, top[col], height=0.27, color=PRICE_COLORS[i], label=f"{label}/tCO$_2$")
    ax.set_yticks(ypos, top["company"], fontsize=7)
    ax.set_xlabel("Net carbon cost 2030 (USD bn/yr, after 25% pass-through)")
    ax.set_title("Top-15 exposures by carbon price scenario (S0 Baseline)")
    ax.legend(loc="lower right")
    return _save(fig, "fig_top_exposure.png")


def var_bubble(exposure: pd.DataFrame):
    d = exposure.copy()
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    err = np.vstack([d["var_median_$100"] - d["var_p05_$100"], d["var_p95_$100"] - d["var_median_$100"]])
    ax.errorbar(d["production_mt"], d["var_median_$100"], yerr=err, fmt="none", ecolor="#bbbbbb", lw=0.8, zorder=1)
    sc = ax.scatter(d["production_mt"], d["var_median_$100"], s=d["emissions_mt"] * 1.5, c=d["bf_share"],
                    cmap="RdYlGn_r", vmin=0, vmax=1, edgecolor="k", linewidth=0.4, zorder=2)
    label = set(d.nlargest(7, "production_mt")["company"]) | set(d.nsmallest(2, "bf_share")["company"])
    for _, r in d[d["company"].isin(label)].iterrows():
        ax.annotate(r["company"].replace(" Corporation", "").replace(" Group", "").replace(" Limited", ""),
                    (r["production_mt"], r["var_median_$100"]), fontsize=6.5,
                    xytext=(4, -9), textcoords="offset points")
    ax.axhline(100, color="#b22222", ls="--", lw=1)
    ax.text(ax.get_xlim()[1] * 0.98, 104, "carbon bill = EBITDA", ha="right", fontsize=7, color="#b22222")
    ax.set_xscale("log")
    ax.set_xticks([15, 20, 30, 50, 100], ["15", "20", "30", "50", "100"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Firm size: 2030 production (Mt, log scale)")
    ax.set_ylabel("Climate VaR at USD 100/tCO$_2$ (% of EBITDA)")
    ax.set_title("Climate VaR vs firm size (median, 90% interval; size = emissions)")
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label("BF-BOF share of capacity")
    return _save(fig, "fig_var_bubble.png")


def fan_chart(history: pd.Series, fan: pd.DataFrame, name="fig_uncertainty.png"):
    """History + 50% and 90% bands per physical scenario (Lab 5, F1)."""
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(history.index, history.values, color="k", lw=1.5, label="Central estimate (calibrated to worldsteel)")
    for scen, g in fan.groupby("scenario"):
        g = g.sort_values("year")
        c = SCEN_COLORS.get(scen, "grey")
        ax.fill_between(g["year"], g["p05"], g["p95"], color=c, alpha=0.13)
        ax.fill_between(g["year"], g["p25"], g["p75"], color=c, alpha=0.28)
        ax.plot(g["year"], g["median"], color=c, lw=1.4, label=f"{scen} (median, 50/90%)")
    ax.set_ylabel("Global steel CO$_2$ emissions (MtCO$_2$/yr)")
    ax.set_xlabel("Year")
    ax.set_title("Steel sector emissions: history and 2026-2030 projections")
    ax.legend(fontsize=7, loc="lower left")
    return _save(fig, name)


def backtest_plot(series: pd.DataFrame, bt: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(series["year"], series["value"], "o-", color="k", ms=3, lw=1, label="Observed")
    for model, c in [("linear", "#c0703a"), ("loglinear", "#1f4e79")]:
        g = bt[bt["model"] == model]
        ax.fill_between(g["year"], g["lo"], g["hi"], color=c, alpha=0.2)
        hits = int(g["inside"].sum())
        ax.plot(g["year"], g["mean"], "--", color=c, label=f"{model}: {hits}/{len(g)} inside 90% PI")
    ax.axvline(bt["year"].min() - 0.5, color="grey", lw=0.8)
    ax.set_ylabel("MtCO$_2$/yr")
    ax.set_title("Back-test: fit 2010-2020, predict held-out 2021-2025")
    ax.legend(fontsize=7)
    return _save(fig, "fig_backtest.png")


def tornado(sens: pd.DataFrame, title: str, name: str):
    d = sens[sens["input fixed"] != "none (all vary)"].sort_values("width_reduction_pct")
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    ax.barh(d["input fixed"], d["width_reduction_pct"], color="#1f4e79")
    ax.set_xlabel("Reduction of the 90% interval width when fixed at median (%)")
    ax.set_title(title)
    return _save(fig, name)


def breakeven_plot(breakeven: pd.Series):
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.barh(breakeven.index, breakeven.values, color=[TECH_COLORS[t] for t in breakeven.index])
    for p, c in zip(config.CARBON_PRICES.values(), PRICE_COLORS):
        ax.axvline(p, color=c, ls="--", lw=1.2)
        ax.text(p, len(breakeven) - 0.4, f"${p:.0f}", color=c, fontsize=7, ha="center")
    ax.set_xlabel("Carbon price that wipes out EBITDA (USD/tCO$_2$)")
    ax.set_title("Break-even carbon price by route (central assumptions)")
    return _save(fig, "fig_breakeven.png")


def dashboard(exposure: pd.DataFrame, summary: dict, path):
    """Static HTML dashboard: a scenario selector over the exposure table."""
    cols = ["company", "production_mt", "emissions_mt", "intensity", "bf_share"]
    records = exposure.to_dict(orient="records")
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Steel Climate VaR</title>
<style>
:root{{--bg:#fafaf7;--fg:#1d1d1b;--mute:#6b6b66;--line:#ddd;--accent:#1f4e79;--bad:#b22222}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151515;--fg:#eee;--mute:#aaa;--line:#333;--accent:#7fb3e0;--bad:#ff6b6b}}}}
body{{margin:0;padding:16px;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg)}}
main{{max-width:1000px;margin:auto}} h1{{font-size:20px;margin:0 0 4px}} p{{color:var(--mute);margin:0 0 12px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:8px;margin:12px 0}}
.kpi{{border:1px solid var(--line);border-radius:8px;padding:10px}} .kpi b{{display:block;font-size:20px}}
select{{font:inherit;padding:4px}} .wrap{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right}} th:first-child,td:first-child{{text-align:left}}
td.bad{{color:var(--bad);font-weight:600}}
</style></head><body><main>
<h1>Steel transition risk: Climate VaR by company, 2030</h1>
<p>Bottom-up model on GEM Global Iron and Steel Tracker (Sep 2026), calibrated to worldsteel. Medians and 90% intervals from {config.N_SIMULATIONS:,} Monte Carlo draws, S0 Baseline capacity.</p>
<label>Carbon price scenario: <select id="s">
<option value="$50">Current policies, $50/tCO2</option><option value="$100" selected>Delayed transition, $100/tCO2</option><option value="$150">Net Zero 2050, $150/tCO2</option></select></label>
<div class="kpis" id="k"></div>
<div class="wrap"><table><thead><tr><th>Company</th><th>Prod. (Mt)</th><th>Emissions (Mt)</th><th>tCO2/t</th><th>BF share</th>
<th>Net carbon cost (USD bn)</th><th>Climate VaR median</th><th>90% interval</th></tr></thead><tbody id="t"></tbody></table></div>
<p style="margin-top:12px">Climate VaR = carbon cost after pass-through / EBITDA proxy. Above 100%: the carbon bill exceeds today's operating profit.</p>
</main><script>
const D={json.dumps(records, default=float)}, S={json.dumps(summary, default=float)};
const f=(x,d=1)=>Number(x).toLocaleString(undefined,{{maximumFractionDigits:d,minimumFractionDigits:d}});
function draw(){{const p=document.getElementById('s').value, s=S[p];
document.getElementById('k').innerHTML=`<div class="kpi">Sector net carbon cost<b>${{f(s.median,0)}} bn USD</b>90%: ${{f(s.p05,0)}}-${{f(s.p95,0)}}</div>
<div class="kpi">Companies with VaR &gt; 100%<b>${{D.filter(r=>r['var_median_'+p]>100).length}} / ${{D.length}}</b>top-{len(records)} groups</div>`;
document.getElementById('t').innerHTML=[...D].sort((a,b)=>b['net_cost_bn_'+p]-a['net_cost_bn_'+p]).map(r=>`<tr><td>${{r.company}}</td><td>${{f(r.production_mt)}}</td><td>${{f(r.emissions_mt)}}</td><td>${{f(r.intensity,2)}}</td><td>${{f(r.bf_share*100,0)}}%</td><td>${{f(r['net_cost_bn_'+p])}}</td><td class="${{r['var_median_'+p]>100?'bad':''}}">${{f(r['var_median_'+p],0)}}%</td><td>${{f(r['var_p05_'+p],0)}}-${{f(r['var_p95_'+p],0)}}%</td></tr>`).join('');}}
document.getElementById('s').onchange=draw; draw();
</script></body></html>"""
    path.write_text(html)
    return path
