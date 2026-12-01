"""Tests for the data contracts (contracts/, src/contracts.py).

The real tables are checked against their contracts; the checker itself is tested by taking real
rows and breaking one thing at a time.
"""

import os

import pandas as pd
import pytest

from src import contracts, layers
from src import fetch_nasa_power as power_src
from src.dataops import read_mnfsr
from src.prepare_data import CROPS, PROVINCES, YIELD_BOUNDS

ALL = contracts.load_all()


def test_every_contract_is_well_formed():
    assert [m for c in ALL.values() for m in contracts.lint(c)] == []


def test_every_table_in_the_layers_has_a_contract():
    tables = {layers.INGEST_LOG, layers.MANIFEST, layers.YIELD_WORKBOOK, layers.NEW_YIELDS_DIR + "/*.csv",
              layers.YIELD_LABELS, layers.DISTRICT_NAMES, layers.DISTRICT_ALIASES, layers.DISTRICT_POINTS,
              layers.DISTRICTS_GPKG, layers.POWER_DAILY, layers.CHIRPS_MONTHLY, layers.CLIMATE_FEATURES,
              layers.SOIL_FEATURES, layers.MASTER, layers.PROCESSED, layers.PROCESSED_SAMPLE}
    assert {c["path"] for c in ALL.values()} == {p.replace(os.sep, "/") for p in tables}


def test_contracts_agree_with_the_code():
    processed = ALL["processed"]
    assert {k: tuple(v) for k, v in processed["ranges_by"]["yield_t_ha"]["ranges"].items()} == YIELD_BOUNDS
    for c in ALL.values():
        if "crop" in c["columns"]:
            assert sorted(c["columns"]["crop"]["allowed"]) == sorted(CROPS), c["name"]
        if "province" in c["columns"]:
            assert sorted(c["columns"]["province"]["allowed"]) == sorted(PROVINCES), c["name"]
    assert list(ALL["new_yields"]["columns"]) == read_mnfsr.COLUMNS
    assert list(ALL["power_daily"]["columns"]) == ["district_id", "date"] + power_src.PARAMETERS


@pytest.mark.parametrize("name", list(ALL))
def test_the_real_table_meets_its_contract(name):
    problems = contracts.check_file(ALL[name])
    if problems is None:
        pytest.skip(f"{ALL[name]['path']} is not on this machine (built by the pipeline or not kept in git)")
    assert problems == [], contracts.report(name, problems)


# ---------- the checker: real rows, one thing broken at a time ----------

def rules(problems):
    return {(p["rule"], p["column"]): p["rows"] for p in problems}


@pytest.fixture(scope="module")
def gold():
    return pd.read_csv(layers.PROCESSED).head(50)


def test_a_clean_slice_passes(gold):
    assert contracts.check(gold, ALL["processed"]) == []


def test_out_of_range_yield_for_its_crop(gold):
    bad = gold.copy()
    i = bad.index[bad["crop"] == bad["crop"].iloc[0]][0]
    bad.loc[i, "yield_t_ha"] = 999.0
    assert rules(contracts.check(bad, ALL["processed"]))[("range_by", "yield_t_ha")] == [i]


def test_empty_value_wrong_type_and_unknown_crop(gold):
    bad = gold.copy()
    bad.loc[3, "soil_ph"] = None
    bad["heat_days_40c"] = bad["heat_days_40c"].astype(float)
    bad.loc[4, "heat_days_40c"] = 2.5
    bad.loc[5, "crop"] = "maize"
    found = rules(contracts.check(bad, ALL["processed"]))
    assert found[("not_null", "soil_ph")] == [3]
    assert found[("type", "heat_days_40c")] == [4]
    assert found[("allowed", "crop")] == [5]


def test_duplicate_key_unknown_district_and_missing_column(gold):
    bad = pd.concat([gold, gold.iloc[[0]]], ignore_index=True)
    bad.loc[1, "district_id"] = "PB_Atlantis"
    bad = bad.drop(columns="trend_ratio")
    found = contracts.check(bad, ALL["processed"])
    assert rules(found)[("unique_key", "district_id")] == [0, len(bad) - 1]
    assert rules(found)[("references", "district_id")] == [1]
    assert any(p["rule"] == "columns" and "trend_ratio" in p["message"] for p in found)


def test_physical_limits_and_future_years():
    climate = pd.read_csv(layers.CLIMATE_FEATURES).head(20)
    climate.loc[2, "season_rh_mean"] = 150.0   # humidity above 100 %
    climate.loc[6, "season_tmax_mean"] = 61.0  # above 55 C
    climate.loc[9, "year"] = 3000
    found = rules(contracts.check(climate, ALL["climate_features"]))
    assert found[("max", "season_rh_mean")] == [2]
    assert found[("max", "season_tmax_mean")] == [6]
    assert found[("max", "year")] == [9]


def test_a_bronze_checksum_must_look_like_one():
    log = pd.read_csv(layers.INGEST_LOG)
    log.loc[0, "sha256"] = "not-a-checksum"
    assert rules(contracts.check(log, ALL["ingest_log"]))[("pattern", "sha256")] == [0]
