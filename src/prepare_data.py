"""Step 8 - Data preparation (separate from training, as required for M1).

Reads the merged master table (district x crop x year) made by
src/build_master.py. If that file does not exist, the script stops with an
error: it never generates or substitutes data.

This is the gate from silver to gold (src/quality.py):
  1. rows without the 3 previous years' yields (the first years of a series, or a gap in
     the records) cannot be used by the model: they are left out and counted. They are
     not bad data, so they are not quarantined.
  2. every other row is checked against the gold contract (contracts/gold/processed.yaml).
     Rows that break it - e.g. a yield outside the plausible range for its crop - are
     QUARANTINED in data/quarantine/processed.csv with the rule they broke, not dropped silently.
  3. the result must meet the gold contract completely, or the pipeline stops.

Output: data/gold/processed.csv; data/quarantine/processed.csv
"""

import os

import pandas as pd

from src import layers, quality

RAW_PATH = layers.MASTER
OUT_PATH = layers.PROCESSED

CROPS = ["wheat", "cotton", "rice", "sugarcane"]
PROVINCES = ["Punjab", "Sindh", "Khyber Pakhtunkhwa", "Balochistan", "Islamabad"]

FEATURES = [
    "crop",
    "province",
    "year",
    "season_tmax_mean",  # mean daily max temp over the crop's season (C)
    "season_rain_mm",  # total rainfall over the crop's season (mm, CHIRPS)
    "heat_days_40c",  # days above 40C in the season
    "rain_anomaly",  # season rain minus district mean of training years (mm)
    "soil_ph",
    "soil_oc",  # organic carbon (g/kg)
    "soil_clay",  # %
    "soil_sand",  # %
    "soil_nitrogen",  # g/kg
    "prev_yield",  # same district & crop, exactly 1 year before (t/ha)
    "prev2_yield",  # exactly 2 years before (t/ha)
    "prev3_yield",  # exactly 3 years before (t/ha)
    "trend_ratio",  # prev_yield / prev2_yield: is yield going up or down lately?
]
TARGET = "yield_t_ha"
DERIVED = ["trend_ratio"]  # computed here from other columns (see add_derived)
ID_COLS = ["district_id", "district"]
KEY = ["district_id", "crop", "year"]
REQUIRED_COLS = ID_COLS + FEATURES + [TARGET]

# Plausible yield ranges (t/ha). Rows outside are dropped (and reported), not fixed.
YIELD_BOUNDS = {
    "wheat": (0.3, 6.0),
    "cotton": (0.1, 4.0),
    "rice": (0.3, 6.0),
    "sugarcane": (10.0, 120.0),
}

def add_derived(df):
    """Columns computed from others. Used by prepare_data AND the API, so both match."""
    df = df.copy()
    df["trend_ratio"] = df["prev_yield"] / df["prev2_yield"]
    return df


def drop_incomplete(df):
    """Drop rows with any missing required value, reporting which column caused it.
    (prepare_data no longer uses this: its quality gate quarantines such rows instead.)"""
    missing = df[REQUIRED_COLS].isna()
    bad = missing.any(axis=1)
    if bad.any():
        counts = missing[bad].sum()
        print(
            f"Dropped {int(bad.sum())} rows with missing values: {counts[counts > 0].to_dict()}"
        )
    return df[~bad].copy()


def drop_missing_prev_yield(df):
    """Kept for compatibility: drop rows with no prev_yield (first year of a series)."""
    before = len(df)
    df = df.dropna(subset=["prev_yield"])
    if before - len(df):
        print(
            f"Dropped {before - len(df)} rows with no prev_yield (first year of a series)"
        )
    return df


def drop_implausible(df):
    """Drop rows whose yield is outside YIELD_BOUNDS for their crop, and report them.
    (prepare_data no longer uses this: its quality gate quarantines such rows instead.)"""
    keep = pd.Series(True, index=df.index)
    for crop, (lo, hi) in YIELD_BOUNDS.items():
        m = (df["crop"] == crop) & ((df[TARGET] < lo) | (df[TARGET] > hi))
        if m.any():
            print(
                f"Dropped {int(m.sum())} {crop} rows with yield outside [{lo}, {hi}] t/ha"
            )
        keep &= ~m
    return df[keep].copy()


def validate(df):
    """Validation rules. Raises AssertionError with a clear message."""
    missing = set(REQUIRED_COLS) - set(df.columns)
    assert not missing, f"Missing columns: {sorted(missing)}"
    assert len(df) > 0, "Empty dataset"
    assert df[REQUIRED_COLS].isnull().sum().sum() == 0, "Missing values found"
    assert not df.duplicated(KEY).any(), "Duplicate district x year x crop rows"
    assert set(df["crop"]) <= set(CROPS), f"Unknown crop in {set(df['crop'])}"
    assert set(df["province"]) <= set(PROVINCES), (
        f"Unknown province in {set(df['province']) - set(PROVINCES)}"
    )
    for crop, (lo, hi) in YIELD_BOUNDS.items():
        y = df.loc[df["crop"] == crop, TARGET]
        bad = y[(y < lo) | (y > hi)]
        assert bad.empty, f"{len(bad)} {crop} yields outside [{lo}, {hi}] t/ha"
    return True


HISTORY = ["prev_yield", "prev2_yield", "prev3_yield"]


def prepare_data(raw_path=RAW_PATH, out_path=OUT_PATH, quarantine_dir=None):
    """quarantine_dir: where the quarantined rows go; by default data/quarantine for the real
    gold table, and a quarantine/ folder next to out_path otherwise (tests, experiments)."""
    if not os.path.exists(raw_path):
        raise FileNotFoundError(
            f"{raw_path} not found. Build it from the real data first: "
            "python -m src.build_yield_labels && python -m src.build_master "
            "(or run everything with python -m src.run_pipeline)."
        )
    if quarantine_dir is None:
        quarantine_dir = layers.QUARANTINE_DIR if out_path == OUT_PATH else \
            os.path.join(os.path.dirname(out_path) or ".", "quarantine")
    df = add_derived(pd.read_csv(raw_path))
    print(f"Read {len(df)} rows from {raw_path}")
    history = df[HISTORY].notna().all(axis=1)
    print(f"Left out {int((~history).sum())} rows without the 3 previous years' yields "
          "(first years of a series or gaps; not quarantined)")
    df, rejected = quality.gate(df[history][REQUIRED_COLS], "processed", quarantine=True)
    path = quality.write_quarantine(rejected, "processed", quarantine_dir)
    for rule, n in rejected["quarantine_reason"].value_counts().items():
        print(f"Quarantined {n} rows: {rule}")
    print(f"Quarantine: {len(rejected)} rows -> {path}")
    df = df.reset_index(drop=True)
    validate(df)
    quality.gate(df, "processed")  # gold must meet its contract completely
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Data ready: {len(df)} rows -> {out_path}")
    print(df.groupby("crop").size().to_dict())
    return df


if __name__ == "__main__":
    prepare_data()
