"""Build labs/lab5.ipynb: the course Lab 5 template filled with our project.

Run:  python tools/build_lab5.py && jupyter nbconvert --to notebook --execute --inplace labs/lab5.ipynb
"""

import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
ANSWERS = json.loads((ROOT / "tools" / "lab5_answers.json").read_text()) if (ROOT / "tools" / "lab5_answers.json").exists() else {}


def md(text):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text):
    return nbf.v4.new_code_cell(text.strip("\n"))


def answer(key):
    return md(f"**Your answer ({key}):**\n\n" + ANSWERS.get(key, "_(computed below; see results)_"))


cells = [
    md("""
# Lab 5: Put Uncertainty Into Your Project

---

## What this lab is

The last lab is about **your** project. You take the one number your project is built around and turn it into something a decision maker can trust: a range, a back-test, a scenario comparison and a figure for your paper. Everything you produce here can go straight into the Overleaf paper and the slides due on **6 December**.

* **Part A. Your key quantity.** Load it as a tidy table.
* **Part B. Back-test.** Hide the last years, project them with two models, count how often the truth falls inside the 90% band.
* **Part C. A range by simulation.** Pick the two most uncertain inputs of your pipeline, simulate, and find which matters most.
* **Part D. Scenarios.** At least two, compared with the interval width.
* **Part E. [OPTIONAL] One LLM-extracted variable**, evaluated as in Lab 5.
* **Part F. Communicate.** One fan chart and one paragraph for the paper.

## Conventions

* Same as before: **[QUAL]** 2-4 sentences, **[QUANT]** a number plus one sentence.
* If your project data are not ready, set `USE_DEMO = True`: the notebook runs on a demo series (synthetic steel-sector emissions) so you can build the code now and switch later. **Graded answers must use your project data.**
* Run **Kernel -> Restart & Run All** before submitting.
"""),
    md("""
## Submission

Work in your **project group**. Push this notebook to your **project repository** in a folder `labs/`, and send the repo URL by email as before (1 email per group).

1. Full name: Tan YILDIRIM  Student ID: B00822334
2. Full name: Can OKTAY  Student ID: B00818187
3. Full name: Deha TANACI  Student ID: B00822530

**Project role (consultant / data scientist / risk analyst):** Climate risk analyst
**Key quantity (one sentence, with unit):** Global steel-sector CO2 emissions (MtCO2/yr), the base of the sector's carbon bill and of each company's Climate VaR (net carbon cost / EBITDA, %) under carbon prices of 50, 100 and 150 USD/tCO2 in 2030.
**Repo URL:** see `README.md` of this repository
"""),
    md("## Setup (given)"),
    code("""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path.cwd().parent if Path.cwd().name == "labs" else Path.cwd()
sys.path.insert(0, str(ROOT))
from src import config, data_processing as dp, model, uncertainty as uq

pd.set_option("display.float_format", "{:,.2f}".format)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25})
SEED = 42
rng = np.random.default_rng(SEED)

USE_DEMO = False   # project data are loaded below


def demo_series():
    # Synthetic sector emissions (MtCO2), 2005-2024: growth that slows down, plus noise.
    years = np.arange(2005, 2025)
    t = years - 2005
    trend = 900 + 70 * t - 1.9 * t**2
    noise = np.random.default_rng(7).normal(0, 35, len(t))
    return pd.DataFrame({"year": years, "value": trend + noise})
"""),
    md("""
---
# PART A. Your key quantity

**Goal.** Create `series`: a DataFrame with columns `year` (int) and `value` (float), **one row per year**, sorted, for the single quantity your project is built around (e.g. sector emissions, a company's carbon cost, a portfolio's financed emissions, a capacity at risk). Also set `UNIT` (string) and `NAME` (string).

> **Hint.** If your project quantity is a panel (company x year), aggregate it for this lab (`groupby("year").value.sum()`). Keep at least **10 years** if you can.
"""),
    code("""
# Project pipeline (same code as main.py): GIST Sep 2026 capacity -> matched utilisation
# -> calibration to worldsteel -> emissions by route.
gist, ws = dp.load_gist(), dp.load_worldsteel()
rows = dp.build_capacity_rows(gist)
panel = dp.capacity_panel(rows)
obs = model.matched_observations(panel, dp.production_observations(gist))
util = model.matched_utilisation(obs)
k = model.calibration_factors(panel, util, ws["world_crude_steel_mt"])
plant_em = model.plant_emissions(panel, util, k, k.mean())
sector = plant_em.groupby("year")[["production_ttpa", "emissions_tco2"]].sum()
intensity = (sector.loc[2020:2025, "emissions_tco2"].sum() / 1e6) / (sector.loc[2020:2025, "production_ttpa"].sum() / 1e3)

if USE_DEMO:
    series, NAME, UNIT = demo_series(), "Demo sector emissions", "MtCO2"
else:
    # 16 years: official worldsteel crude steel output x the average CO2 intensity of our
    # bottom-up model over 2020-2025 (the plant data only start in 2019).
    prod = pd.Series(ws["world_crude_steel_mt"])
    series = pd.DataFrame({"year": prod.index.astype(int), "value": prod.values * intensity})
    NAME, UNIT = "Global steel-sector CO2 emissions", "MtCO2/yr"
print(f"Model intensity 2020-2025: {intensity:.3f} tCO2/t (worldsteel 2024 average: 1.92)")
series.tail()
"""),
    md("""
### Q1 [QUAL] What is it, and where can it go wrong?

In 3-4 sentences: what does your quantity measure, which **decision** in your value proposal depends on it, and list its main sources of uncertainty labelled **A** (aleatoric), **E** (epistemic) or **S** (scenario), as in Lab 3 Q4.
"""),
    answer("Q1"),
    md("""
---
# PART B. Back-test before you trust a band

Session 4 showed a 95% band whose real coverage fell to 6%. Here you test your own.

## B1. Two models, one hold-out

**Goal.** Write `fit_predict(train, horizon, model, level=0.90)` that fits on `train` (columns `year`, `value`) and returns a DataFrame for the next `horizon` years with `year`, `mean`, `lo`, `hi` (a **prediction interval**). Implement:

* `model="linear"`: OLS on `value ~ year`, Student-t prediction interval (formula from session 4, appendix A);
* `model="loglinear"`: OLS on `log(value) ~ year`, interval computed on the log scale then exponentiated (only if all values > 0).

Then hold out the **last 5 years**, fit both models on the rest, and create `backtest` with the predictions and the actual values.

> **Hint.** Centre the year (`t = year - year.mean()`) for numerical stability. Leverage: `x0' (X'X)^-1 x0`.
"""),
    code("""
def fit_predict(train, horizon, model="linear", level=0.90):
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
    new_years = np.arange(years.max() + 1, years.max() + 1 + horizon)
    Xn = np.column_stack([np.ones_like(new_years), new_years - centre])
    mean = Xn @ beta
    lev = np.einsum("ij,jk,ik->i", Xn, xtx_inv, Xn)            # x0'(X'X)^-1 x0
    half = stats.t.ppf((1 + level) / 2, dof) * np.sqrt(s2 * (1 + lev))
    lo, hi = mean - half, mean + half
    if model == "loglinear":
        mean, lo, hi = np.exp(mean), np.exp(lo), np.exp(hi)
    return pd.DataFrame({"year": new_years.astype(int), "mean": mean, "lo": lo, "hi": hi})


H = 5
train, test = series.iloc[:-H], series.iloc[-H:]
backtest = pd.concat(
    [fit_predict(train, H, m).assign(model=m).merge(test, on="year") for m in ["linear", "loglinear"]],
    ignore_index=True,
)
backtest["inside"] = backtest["value"].between(backtest["lo"], backtest["hi"])
backtest
"""),
    md("""
### Q2 [QUANT + QUAL] Did your band hold?

(a) For each model, how many of the 5 held-out years fall inside the 90% band? (b) With 5 years, how many misses would make you doubt a 90% band? Use the binomial from session 6, station 3 (compute P(X >= k) for X ~ Bin(5, 0.1)). (c) Which model do you keep, and what does the gap between them tell you?
"""),
    code("""
print(backtest.groupby("model")["inside"].agg(["sum", "count"]))
for k_miss in range(1, 4):
    print(f"P(X >= {k_miss}) for X ~ Bin(5, 0.1) = {stats.binom.sf(k_miss - 1, 5, 0.1):.3f}")

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(series["year"], series["value"], "o-", color="k", ms=3, label="observed")
for m, c in [("linear", "tab:orange"), ("loglinear", "tab:blue")]:
    g = backtest[backtest.model == m]
    ax.fill_between(g["year"], g["lo"], g["hi"], color=c, alpha=0.2)
    ax.plot(g["year"], g["mean"], "--", color=c, label=f"{m}: {g.inside.sum()}/5 inside")
ax.set_ylabel(UNIT); ax.legend(); plt.show()
"""),
    answer("Q2"),
    md("""
## B2. [OPTIONAL] Rolling back-test

Repeat B1 with a **rolling origin**: for every cutoff year from the 10th year onwards, fit on the past and predict 1 to 3 years ahead. Report the coverage by horizon (1, 2, 3 years) for each model. This gives many more test points than a single hold-out.
"""),
    code("""
rows_rb = []
for end in range(10, len(series)):
    tr = series.iloc[:end]
    for m in ["linear", "loglinear"]:
        pred = fit_predict(tr, 3, m)
        for h, p in enumerate(pred.itertuples(), start=1):
            actual = series.loc[series.year == p.year, "value"]
            if len(actual):
                rows_rb.append({"model": m, "horizon": h, "inside": p.lo <= actual.iloc[0] <= p.hi})
rolling = pd.DataFrame(rows_rb).groupby(["model", "horizon"])["inside"].agg(["mean", "count"])
rolling
"""),
    md("""
---
# PART C. A range by simulation

Your key quantity is computed from inputs (e.g. capacity x utilisation x emission factor, or emissions x carbon price x pass-through). Pick the **two inputs you are least sure about**.

**Goal.** Fill in `compute_quantity(input1, input2)` with your project formula (vectorised with NumPy), choose a distribution for each input with a **written justification**, and run `n = 5,000` draws for your target year. Report the median and 90% interval. Then run a **one-at-a-time sensitivity**: fix each input at its median in turn and report the relative half-width.

> **Demo.** 2030 emissions = production (Mt) x emission factor (tCO2/t). Production ~ Normal(800, 40); factor ~ Triangular(1.5, 1.85, 2.3).
"""),
    code("""
N = 5_000
TARGET = 2030
techs = config.TECHNOLOGIES
cap_2030 = (panel[panel.year == TARGET].groupby("technology")["capacity_ttpa"].sum()
            .reindex(techs).fillna(0).to_numpy() / 1000)           # Mt per route
ef_central = np.array([config.EMISSION_FACTORS[t] for t in techs])
k_mean = k.mean()

# Input 1, utilisation per route: plant bootstrap of matched plants (Lab 3, B3), times the
# calibration factor to worldsteel. Justification: it is an estimate from a sample of
# 386 reporting plants (epistemic), resampling plants keeps the within-plant correlation.
util_draws = uq.bootstrap_utilisation(obs, N, seed=SEED) * k_mean           # N x 4

# Input 2, emission factor multiplier per route: triangular(low, 1, high) around the
# worldsteel 2024 averages. Justification: the factor of a given plant depends on its
# charge (scrap / DRI / pig iron) and grid mix, which GIST does not report (epistemic);
# the EAF range is wider and right-skewed because a coal-heavy grid can double it.
ef_mult = np.column_stack([rng.triangular(lo, 1, hi, N) for lo, hi in
                           (config.EF_MULT_RANGES[t] for t in techs)])


def compute_quantity(util, ef_mult):
    # emissions (MtCO2) = sum over routes of capacity (Mt) x utilisation x factor (tCO2/t)
    return (np.clip(util, 0, 1) * cap_2030 * ef_central * ef_mult).sum(axis=1)


def summary(x):
    lo, med, hi = np.percentile(x, [5, 50, 95])
    return pd.Series({"median": med, "p05": lo, "p95": hi, "rel_half_width": (hi - lo) / (2 * med)})


base = compute_quantity(util_draws, ef_mult)
sens = pd.DataFrame({
    "all inputs vary": summary(base),
    "utilisation fixed": summary(compute_quantity(np.median(util_draws, 0)[None, :].repeat(N, 0), ef_mult)),
    "emission factor fixed": summary(compute_quantity(util_draws, np.median(ef_mult, 0)[None, :].repeat(N, 0))),
}).T
sens
"""),
    md("""
### Q3 [QUANT + QUAL] Which input drives the range?

(a) Median and 90% interval for your target year. (b) Which input, once fixed, shrinks the interval most? Is it **aleatoric** or **epistemic**? (c) If you had one more week, what data would you collect to shrink it, and which part of the range would remain whatever you do?
"""),
    answer("Q3"),
    md("""
---
# PART D. Scenarios

**Goal.** Define at least **two scenarios** relevant to your role (e.g. an NGFS-style orderly vs delayed transition, a carbon price of 50 vs 150 USD/t, 30% of blast furnaces retired). Implement each as a change to the inputs of Part C, rerun the simulation, and create a table `scen` with the median and 90% interval per scenario.
"""),
    code("""
bf = techs.index("BF-BOF")
cap_announced = (dp.capacity_panel(rows, years=[TARGET], include_announced=True)
                 .groupby("technology")["capacity_ttpa"].sum().reindex(techs).fillna(0).to_numpy() / 1000)


def run_scenario(bf_retire=0.0, util_mult=1.0, include_announced=False):
    global cap_2030
    saved = cap_2030
    cap_2030 = (cap_announced if include_announced else saved).copy()
    cap_2030[bf] *= 1 - bf_retire
    out = compute_quantity(util_draws * util_mult, ef_mult)
    cap_2030 = saved
    return out


scen_draws = {name: run_scenario(**p) for name, p in config.PHYSICAL_SCENARIOS.items()}
scen = pd.DataFrame({name: summary(x) for name, x in scen_draws.items()}).T

# Financial layer for the risk-analyst role: sector net carbon bill (USD bn) at 3 prices, S0.
pass_through = rng.triangular(*config.PASS_THROUGH, N)
bill = pd.DataFrame({f"${p:.0f}/t": summary(scen_draws["S0 Baseline"] * p * (1 - pass_through) / 1000)
                     for p in config.CARBON_PRICES.values()}).T
display(scen)
display(bill)
gap = scen["median"].max() - scen["median"].min()
width = scen.loc["S0 Baseline", "p95"] - scen.loc["S0 Baseline", "p05"]
print(f"Largest gap between scenario medians: {gap:,.0f} MtCO2; width of S0 90% interval: {width:,.0f} MtCO2")
"""),
    md("""
### Q4 [QUANT + QUAL] Scenario gap vs interval width

Compare the largest **gap between scenario medians** with the **width** of the interval within one scenario. Which is bigger? What does that mean for how you present your result (one fan chart, or one band per scenario)?
"""),
    answer("Q4"),
    md("""
---
# PART E. [OPTIONAL] One LLM-extracted variable

If your project uses a variable you could only get from text (targets, ownership shares, plant start dates…):

1. Extract it with an LLM for your companies, using the schema and parser pattern of Lab 5.
2. Label **at least 10** cases by hand (your gold sample).
3. Report accuracy with a **Beta(1,1) 90% interval** and the list of errors by type.

### Q5 [QUANT + QUAL] (optional)

Accuracy with interval, main error type, and one sentence on how the errors could bias your key quantity.
"""),
    code("# Not done: no LLM-extracted variable in this project (ownership comes from the GIST 'Parent' field)."),
    md("""
---
# PART F. Communicate

## F1. The figure for your paper

**Goal.** One fan chart: history as a line, then for your target years the median and the **50% and 90%** bands, one colour per scenario (at least the baseline). Label the axes with units, state the scenario in the legend, and save it as `fig_uncertainty.png` for Overleaf.

> **Hint.** Use the Part C/D draws for the target year and widen the bands from today's value to that year, or simulate the path year by year. Do not use a trend that failed the back-test in Part B. `plt.fill_between(...)`.
"""),
    code("""
# Year-by-year simulation of the full pipeline (bottom-up capacity, not a trend: both
# trends failed the back-test). Produced by main.py; reloaded here.
fan = pd.read_csv(ROOT / "outputs" / "tables" / "fan_emissions.csv")
hist = (sector["emissions_tco2"] / 1e6).loc[2020:2025]
colors = {"S0 Baseline": "#1f4e79", "S1 Accelerated BF retirement": "#2e8b57", "S2 Demand slump": "#c0703a"}
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(series["year"], series["value"], color="grey", lw=1, label="worldsteel output x model intensity")
ax.plot(hist.index, hist.values, color="k", lw=1.8, label="Bottom-up central estimate")
for name, g in fan.groupby("scenario"):
    c = colors[name]
    ax.fill_between(g.year, g.p05, g.p95, color=c, alpha=0.13)
    ax.fill_between(g.year, g.p25, g.p75, color=c, alpha=0.3)
    ax.plot(g.year, g["median"], color=c, label=f"{name}: median, 50% and 90%")
ax.set_xlabel("Year"); ax.set_ylabel("Global steel CO$_2$ emissions (MtCO$_2$/yr)")
ax.set_title("Steel-sector emissions to 2030 by scenario")
ax.legend(fontsize=7, loc="lower left")
fig.savefig("fig_uncertainty.png", bbox_inches="tight", dpi=200)
plt.show()
"""),
    md("""
## F2. The paragraph for your paper

### Q6 [QUAL] About 120 words

Write the **uncertainty and limitations** paragraph of your Overleaf paper. Include: the scenario and horizon, the median and 90% interval, the back-test result (how many held-out years fell inside), the input that drives the range, the largest **scenario** gap, and one limitation of your method. Use one calibrated word from the IPCC scale.

### Q7 [QUAL] One sentence for your slides

Finish this sentence for your role's value proposal: *"Because the range is this wide, the decision that changes is …"*
"""),
    answer("Q6"),
    answer("Q7"),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
out = ROOT / "labs" / "lab5.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("written", out)
