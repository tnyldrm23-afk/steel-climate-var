"""Load, validate and reshape the Global Iron and Steel Tracker (GIST).

Output tables (all tidy, one row per observation):
- capacity rows: one row per (plant, capacity row) with technology, status,
  start / end year and nominal crude steel capacity (ttpa);
- capacity panel: one row per (capacity row, year) for active capacity;
- production: one row per (plant, year) with reported crude steel output;
- ownership: one row per (plant, parent company) with the ownership share.
"""

from __future__ import annotations

import json
import re
from datetime import datetime

import numpy as np
import pandas as pd
import pandera.pandas as pa

from src import config

CAPACITY_COL = "Nominal crude steel capacity (ttpa)"


def load_gist(path=config.GIST_FILE) -> dict[str, pd.DataFrame]:
    """Read the three data sheets of the GIST plant-level workbook."""
    sheets = ["Plant data", "Plant capacities and status", "Plant production"]
    return {name: pd.read_excel(path, sheet_name=name) for name in sheets}


def load_worldsteel(path=config.WORLDSTEEL_FILE) -> dict:
    """Official reference figures (worldsteel, World Steel in Figures 2026)."""
    ref = json.loads(path.read_text())
    ref["world_crude_steel_mt"] = {int(k): v for k, v in ref["world_crude_steel_mt"].items()}
    return ref


def to_number(values: pd.Series) -> pd.Series:
    """Coerce GIST numeric columns: 'unknown', '>0' and blanks become NaN."""
    return pd.to_numeric(values, errors="coerce")


def to_year(value) -> float:
    """Extract a year from GIST date cells (int, 'YYYY', 'YYYY-MM-DD', datetime)."""
    if isinstance(value, (datetime, pd.Timestamp)):
        return float(value.year)
    if isinstance(value, (int, float)) and not pd.isna(value):
        return float(value)
    match = re.match(r"^\s*(\d{4})", str(value))
    return float(match.group(1)) if match else np.nan


def classify_technology(equipment: str) -> str:
    """Map GIST 'Main production equipment' to four emission-relevant routes.

    Any blast furnace / basic oxygen / open hearth furnace makes the plant
    coal-based (BF-BOF), DRI with an electric furnace is DRI-EAF, an electric
    furnace alone is scrap-based EAF (induction furnaces included).
    """
    tokens = {t.strip() for t in str(equipment).split(";")}
    if tokens & {"BF", "BOF", "OHF"}:
        return "BF-BOF"
    if "DRI" in tokens and tokens & {"EAF", "IF"}:
        return "DRI-EAF"
    if tokens & {"EAF", "IF"}:
        return "Scrap-EAF"
    return "Other"


CAPACITY_SCHEMA = pa.DataFrameSchema(
    {
        "plant_id": pa.Column(str, pa.Check.str_startswith("P")),
        "country": pa.Column(str),
        "region": pa.Column(str, nullable=True),
        "status": pa.Column(
            str,
            pa.Check.isin(
                ["operating", "operating pre-retirement", "construction", "announced",
                 "retired", "mothballed", "mothballed pre-retirement", "cancelled"]
            ),
        ),
        "technology": pa.Column(str, pa.Check.isin(config.TECHNOLOGIES)),
        "start_year": pa.Column(float, pa.Check.ge(1700)),
        "end_year": pa.Column(float, pa.Check.ge(0)),
        "capacity_ttpa": pa.Column(float, pa.Check.ge(0)),
    },
    strict=False,
)


def build_capacity_rows(gist: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One clean row per capacity entry, with an activity window.

    Assumptions (stated in the paper, section 3):
    - unknown start year: existing assets (operating, mothballed, retired) are
      assumed to pre-date 2020; construction starts in 2027; announced projects
      without a start year are left out (too speculative for a 2030 horizon);
    - retired rows stop in the plant's 'Retired date' year (unknown -> before
      2020); mothballed rows stop in the 'Idled date' year (unknown -> before 2020);
    - operating rows with no closure date continue to 2030 (Lab 3 convention);
    - rows with no crude steel capacity (iron-only units) are dropped.
    """
    cap = gist["Plant capacities and status"].copy()
    plants = gist["Plant data"].set_index("GEM plant ID")

    rows = pd.DataFrame(
        {
            "plant_id": cap["GEM plant ID"],
            "plant_name": cap["Plant name (English)"],
            "country": cap["Country/area"],
            "status": cap["Status"].str.strip().str.lower(),
            "equipment": cap["Main production equipment"],
            "capacity_ttpa": to_number(cap[CAPACITY_COL]),
            "start_raw": cap["Start date"].map(to_year),
        }
    )
    rows["region"] = rows["plant_id"].map(plants["Region"])
    rows["technology"] = rows["equipment"].map(classify_technology)
    retired_year = rows["plant_id"].map(plants["Retired date"].map(to_year))
    idled_year = rows["plant_id"].map(plants["Idled date"].map(to_year))

    default_start = rows["status"].map(
        {"construction": 2027.0, "announced": 9999.0}
    ).fillna(1900.0)
    rows["start_year"] = rows["start_raw"].fillna(default_start)

    end = pd.Series(9999.0, index=rows.index)
    is_retired = rows["status"].eq("retired")
    is_mothballed = rows["status"].str.startswith("mothballed")
    end[is_retired] = retired_year[is_retired].fillna(2019.0)
    end[is_mothballed] = idled_year[is_mothballed].fillna(2019.0)
    end[rows["status"].eq("cancelled")] = 0.0
    rows["end_year"] = end

    rows = rows.dropna(subset=["capacity_ttpa"])
    rows = rows[rows["capacity_ttpa"] > 0].reset_index(drop=True)
    return CAPACITY_SCHEMA.validate(rows)


def capacity_panel(
    rows: pd.DataFrame,
    years=config.YEARS,
    include_construction: bool = True,
    include_announced: bool = False,
) -> pd.DataFrame:
    """Expand capacity rows to (row, year) for every year in which they are active.

    A row is active in year t if start_year <= t < end_year (a plant retired in
    year r no longer produces in r).
    """
    allowed = set(config.OPERATING) | {"retired", "mothballed", "mothballed pre-retirement"}
    if include_construction:
        allowed |= config.PIPELINE
    if include_announced:
        allowed |= config.ANNOUNCED
    base = rows[rows["status"].isin(allowed)]
    frames = []
    for year in years:
        active = base[(base["start_year"] <= year) & (year < base["end_year"])]
        frames.append(active.assign(year=year))
    return pd.concat(frames, ignore_index=True)


def production_observations(gist: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Reported plant-level crude steel production, long format (ttpa)."""
    prod = gist["Plant production"]
    crude = prod[prod["Type of production"].eq("Crude steel production (ttpa)")]
    year_cols = [c for c in crude.columns if isinstance(c, int)]
    long = crude.melt(
        id_vars=["GEM plant ID"], value_vars=year_cols, var_name="year", value_name="production_ttpa"
    ).rename(columns={"GEM plant ID": "plant_id"})
    long["production_ttpa"] = to_number(long["production_ttpa"])
    long = long.dropna(subset=["production_ttpa"])
    return long.groupby(["plant_id", "year"], as_index=False)["production_ttpa"].sum()


_OWNER_RE = re.compile(r"\s*(.*?)\s*\[(\d+(?:\.\d+)?)%\]\s*$")


def parse_parents(parent: str) -> list[tuple[str, float]]:
    """'A [60.0%]; B [40.0%]' -> [('A', 0.6), ('B', 0.4)].

    Shares are renormalised to sum to 1. Names without a share split the
    remainder equally. Missing parents return an empty list.
    """
    if pd.isna(parent) or str(parent).strip().lower() in {"", "unknown", "nan"}:
        return []
    parts = [p for p in str(parent).split(";") if p.strip()]
    named, unnamed = [], []
    for part in parts:
        match = _OWNER_RE.match(part)
        if match:
            named.append((match.group(1).strip(), float(match.group(2)) / 100))
        else:
            unnamed.append(part.strip())
    remainder = max(0.0, 1 - sum(s for _, s in named))
    if unnamed:
        named += [(name, remainder / len(unnamed)) for name in unnamed]
    total = sum(s for _, s in named)
    return [(n, s / total) for n, s in named] if total > 0 else []


def ownership_table(gist: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (plant, parent company, share). Owner is used if no parent."""
    plants = gist["Plant data"]
    records = []
    for _, row in plants.iterrows():
        parents = parse_parents(row["Parent (English)"]) or parse_parents(row["Owner"]) or [
            (str(row["Owner"]), 1.0)
        ]
        records += [(row["GEM plant ID"], name, share) for name, share in parents]
    table = pd.DataFrame(records, columns=["plant_id", "parent", "share"])
    table["company"] = table["parent"].map(to_group)
    return table.groupby(["plant_id", "company"], as_index=False)["share"].sum()


def to_group(name: str) -> str:
    """Roll a direct parent up to its corporate group (config.GROUP_MAP)."""
    lowered = str(name).lower()
    for key, group in config.GROUP_MAP.items():
        if key in lowered:
            return group
    return str(name)
