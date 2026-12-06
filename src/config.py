"""Project-wide constants, paths and assumptions.

Every number that is an assumption (not data) lives here, with its source or
justification, so the paper and the code stay in sync.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

GIST_FILE = DATA_DIR / "gist_plant_level_sep2026.xlsx"
WORLDSTEEL_FILE = DATA_DIR / "reference" / "worldsteel_reference.json"

SEED = 42
N_SIMULATIONS = 5_000

YEARS = list(range(2020, 2031))
BASE_YEAR = 2025          # last year with an official worldsteel total
TARGET_YEAR = 2030
CALIBRATION_YEARS = list(range(2020, 2026))

# --- Technology classes and CO2 intensities (tCO2 / t crude steel) ----------
# Central values: worldsteel "World Steel in Figures 2026", 2024 activity data.
# "other" (induction furnaces, unspecified) uses the global average.
TECHNOLOGIES = ["BF-BOF", "DRI-EAF", "Scrap-EAF", "Other"]
EMISSION_FACTORS = {
    "BF-BOF": 2.34,
    "DRI-EAF": 1.47,
    "Scrap-EAF": 0.69,
    "Other": 1.92,
}
# Multiplicative uncertainty on each factor: triangular(low, 1, high).
# Wider for EAF routes because their intensity depends on the grid mix
# (scope 2) and on the scrap / DRI / pig-iron charge (cf. Lab 3, B4).
EF_MULT_RANGES = {
    "BF-BOF": (0.85, 1.20),
    "DRI-EAF": (0.70, 1.40),
    "Scrap-EAF": (0.60, 2.00),
    "Other": (0.65, 1.40),
}

# Statuses of a capacity row (GIST "Plant capacities and status" sheet)
OPERATING = {"operating", "operating pre-retirement"}
PIPELINE = {"construction"}
ANNOUNCED = {"announced"}

# --- Carbon price scenarios (USD / tCO2, applied in TARGET_YEAR) ------------
# The three levels proposed in the course "Projects Resources" (Q1, Q3), named
# after the NGFS families they roughly correspond to.
CARBON_PRICES = {
    "Current policies ($50)": 50.0,
    "Delayed transition ($100)": 100.0,
    "Net Zero 2050 ($150)": 150.0,
}

# --- Physical scenarios for 2030 (Lab 3 B6 / Lab 5 Part D) -----------------
# bf_retire: share of BF-BOF capacity retired by 2030 (replaced by nothing);
# util_mult: multiplier on utilisation (demand shock);
# include_announced: whether announced projects come online.
PHYSICAL_SCENARIOS = {
    "S0 Baseline": dict(bf_retire=0.0, util_mult=1.0, include_announced=False),
    "S1 Accelerated BF retirement": dict(bf_retire=0.30, util_mult=1.0, include_announced=True),
    "S2 Demand slump": dict(bf_retire=0.0, util_mult=0.90, include_announced=False),
}

# --- Financial assumptions (company value proxy) ----------------------------
# Projects Resources, Q3: "use revenue, EBITDA, or proxy metrics (e.g.
# production capacity x average unit revenue)". No company financials are in
# GIST, so revenue = production x average realised steel price, and
# EBITDA = revenue x margin. All three are uncertain inputs of the simulation.
STEEL_PRICE_USD_T = (520.0, 620.0, 760.0)     # triangular: low, mode, high
EBITDA_MARGIN = (0.06, 0.11, 0.16)             # triangular: low, mode, high
PASS_THROUGH = (0.0, 0.25, 0.60)               # share of carbon cost passed to clients

TOP_N_COMPANIES = 20

# --- Corporate groups --------------------------------------------------------
# GIST's 'Parent' field gives the direct parent, often a listed subsidiary
# (e.g. Baoshan Iron & Steel inside China Baowu). Exposure is a group-level
# question, so the listed subsidiaries of the largest groups are rolled up.
# Keys are case-insensitive substrings of the GIST name; values follow the
# worldsteel 2025 ranking names. Sources: company annual reports / worldsteel
# group perimeters (end-2025).
GROUP_MAP = {
    "china baowu": "China Baowu Group",
    "baoshan iron": "China Baowu Group",
    "maanshan iron": "China Baowu Group",
    "baosteel group xinjiang": "China Baowu Group",
    "wisco": "China Baowu Group",
    "kunming iron & steel holding": "China Baowu Group",
    "chongqing iron & steel co": "China Baowu Group",
    "xinyu iron & steel": "China Baowu Group",
    "ansteel": "Ansteel Group",
    "angang steel": "Ansteel Group",
    "bengang": "Ansteel Group",
    "hbis": "HBIS Group",
    "shougang": "Shougang Group",
    "hunan valin": "Hunan Steel Group",
    "shagang": "Shagang Group",
    "jianlong": "Jianlong Group",
    "jingye": "Jingye Group",
    "shandong iron and steel": "Shandong Steel Group",
    "liuzhou": "Liuzhou Steel",
    "arcelormittal": "ArcelorMittal",
    "nippon steel": "Nippon Steel Corporation",
    "posco": "POSCO Holdings",
    "tata steel": "Tata Steel Group",
    "tata metaliks": "Tata Steel Group",
    "jsw": "JSW Steel Limited",
    "jfe holdings": "JFE Steel Corporation",
    "nucor": "Nucor Corporation",
    "steel authority of india": "SAIL",
    "hyundai steel": "Hyundai Steel",
    "ternium": "Techint Group",
    "fangda": "Fangda Steel",
    "tsingshan": "Tsingshan Holding",
    "cleveland-cliffs": "Cleveland-Cliffs Inc.",
}
# Placeholder owners kept in sector totals but excluded from company rankings.
NON_COMPANIES = {"unknown", "natural person(s)", "Unknown owner"}
