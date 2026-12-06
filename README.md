# Pricing the Blast Furnace: Climate VaR for the Global Steel Industry

ESSEC, *Research and Emerging Topics in Data Science: Climate Risks* (Fall 2026), final project.
**Role:** Climate Risk Analyst. **Sector:** iron and steel.

**Group:** Tan YILDIRIM (B00822334), Can OKTAY (B00818187), Deha TANACI (B00822530)

## Question

For the 20 largest steel groups, what share of EBITDA would a carbon price of USD 50, 100 or 150 per tCO2 absorb in 2030, and how sure can we be?

## Method in one paragraph

We use plant-level capacity from the GEM Global Iron and Steel Tracker and build a 2020–2030 panel. Production is capacity × utilisation, with utilisation matched on 386 plants that report output and calibrated each year to worldsteel totals. Emissions are production × route emission factor (BF-BOF, DRI-EAF, scrap-EAF). Plants are aggregated to companies by equity share. The Climate VaR of a company is net carbon cost / EBITDA, where net carbon cost is emissions × carbon price × (1 − pass-through) and EBITDA is production × steel price × margin. A 5,000-draw Monte Carlo covers four kinds of uncertainty:

- bootstrap utilisation;
- calibration noise;
- emission-factor uncertainty;
- financial inputs and company attribution error.

It is run separately for three physical scenarios and three carbon prices. Validation has three parts:

- sector intensity compared with worldsteel;
- leave-one-out R² on company output;
- a back-test of trend models.

## Key results (2030, baseline pipeline)

| | USD 50/t | USD 100/t | USD 150/t |
|---|---|---|---|
| Sector net carbon bill, USD bn (90% interval) | 144 (100–187) | 287 (199–374) | 431 (299–561) |
| Sector Climate VaR, % of EBITDA | 103% | 205% | 308% |
| Top-20 groups with median CVaR > 100% | 18 | 19 | 20 |

- 2030 emissions: 3.99 GtCO2 (90% interval 3.57–4.47).
- Break-even carbon price: BF-BOF USD 39/t, scrap-EAF USD 132/t.
- Nucor (all-EAF) is the only top-20 group with CVaR below 100%.

## Repository layout

```
main.py                  single entry point: runs the full analysis
src/
  config.py              paths, scenarios, emission factors, distributions
  data_processing.py     GIST loading, technology mapping, pandera schemas, ownership
  model.py               utilisation, calibration, emissions, company totals, Climate VaR
  uncertainty.py         bootstrap, Monte Carlo, sensitivity, back-test, IPCC wording
  visualization.py       figures and the HTML dashboard
data/
  gist_plant_level_sep2026.xlsx, gist_steel_units_sep2026.xlsx   GEM GIST (Sept 2026 V1)
  reference/worldsteel_reference.json                          worldsteel figures used for calibration/validation
labs/lab5.ipynb          Lab 5 (uncertainty) applied to this project
tools/build_lab5.py      rebuilds the Lab 5 notebook (answers in tools/lab5_answers.json)
paper/main.tex, main.pdf scientific paper (Overleaf-ready, 4 pages)
slides/slides.tex, .pdf  business presentation (9 slides, Beamer)
outputs/                 generated: results.json, tables/*.csv, figures/*.png, dashboard.html
```

## How to run

You need Python 3.10 or newer.

1. Install the dependencies:

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

2. Run the full analysis with 5,000 draws (about 10 seconds):

```bash
python main.py
```

3. Or run a quicker version with 500 draws:

```bash
python main.py --quick
```

The run writes these outputs:

- `outputs/results.json`: all headline numbers;
- `outputs/tables/*.csv`: including `company_exposure_2030.csv`, the exposure table by company and scenario;
- `outputs/figures/*.png`;
- `outputs/dashboard.html`: an interactive exposure dashboard with a carbon-price selector. Open it in a browser.

To rebuild and execute the Lab 5 notebook:

```bash
python tools/build_lab5.py && cd labs && jupyter nbconvert --to notebook --execute --inplace lab5.ipynb
```

To compile the paper and the slides (or upload the `.tex` files and `outputs/figures/` to Overleaf):

```bash
cd paper && pdflatex main.tex && cd ../slides && pdflatex slides.tex
```

## Data sources and licences

- **Global Iron and Steel Tracker**, Global Energy Monitor, September 2026 (V1) release. Licensed CC BY 4.0. The files were obtained from the public PyPSA data archive (`data.pypsa.org/workflows/eur/gem_gspt/september-2026-v1/`).
- **World Steel in Figures 2026**, World Steel Association. Covers world production 2010–2025, 2024 CO2 intensity by route and the top steel producers of 2025.

## Main limitations

- Emission factors are route averages, not measured plant data.
- EBITDA is a proxy.
- One carbon price is applied worldwide, with no free allocation.
- The tracker misses about 10% of capacity; the calibration factor absorbs this gap.
- Ownership attribution has a 26% log error.

See section 6 of the paper for details.
