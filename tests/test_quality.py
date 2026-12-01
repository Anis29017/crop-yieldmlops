"""Tests for the quality gates and quarantine (src/quality.py) and where the pipeline uses them.

Gates are tested on real rows with one thing broken at a time; the silver -> gold gate is run on
the real master table when it is on this machine (CI builds it before the tests).
"""

import os
from datetime import datetime, timezone

import pandas as pd
import pytest

from src import data_version, layers, quality
from src.dataops import read_books
from src.prepare_data import prepare_data


@pytest.fixture(scope="module")
def gold():
    return pd.read_csv(layers.PROCESSED).head(40)


def test_a_clean_table_passes_the_gate(gold):
    clean, rejected = quality.gate(gold, "processed", quarantine=True)
    assert len(clean) == len(gold) and rejected.empty


def test_bad_rows_are_quarantined_with_their_reason_and_the_rest_carries_on(gold):
    bad = gold.copy()
    bad.loc[3, "yield_t_ha"] = 999.0  # outside the range for its crop
    bad.loc[7, "soil_ph"] = 14.0      # outside 3-10
    clean, rejected = quality.gate(bad, "processed", quarantine=True)
    assert list(rejected.index) == [3, 7] and len(clean) == len(bad) - 2
    assert rejected.loc[3, "quarantine_rule"] == "range_by" and "yield_t_ha outside" in rejected.loc[3, "quarantine_reason"]
    assert rejected.loc[7, "quarantine_rule"] == "max" and "soil_ph above 10" in rejected.loc[7, "quarantine_reason"]


def test_a_row_breaking_two_rules_lists_both(gold):
    bad = gold.copy()
    bad.loc[5, "soil_ph"] = 14.0
    bad.loc[5, "crop"] = "maize"
    _, rejected = quality.gate(bad, "processed", quarantine=True)
    assert set(rejected.loc[5, "quarantine_rule"].split(", ")) == {"max", "allowed"}


def test_a_broken_table_stops_the_pipeline_even_with_quarantine(gold):
    with pytest.raises(quality.GateFailed, match="share the key"):
        quality.gate(pd.concat([gold, gold.iloc[[0]]], ignore_index=True), "processed", quarantine=True)
    with pytest.raises(quality.GateFailed, match="missing columns"):
        quality.gate(gold.drop(columns="trend_ratio"), "processed", quarantine=True)


def test_without_quarantine_any_bad_row_stops_the_pipeline():
    climate = pd.read_csv(layers.CLIMATE_FEATURES).head(30)
    climate.loc[4, "season_tmax_mean"] = 70.0
    with pytest.raises(quality.GateFailed, match="season_tmax_mean above 55"):
        quality.gate(climate, "climate_features")


def test_quarantine_file_is_replaced_each_run_and_shows_when_empty(tmp_path, gold):
    bad = gold.copy()
    bad.loc[0, "yield_t_ha"] = 999.0
    _, rejected = quality.gate(bad, "processed", quarantine=True)
    path = quality.write_quarantine(rejected, "processed", str(tmp_path))
    assert len(pd.read_csv(path)) == 1 and list(pd.read_csv(path).columns[:2]) == quality.REASON_COLUMNS
    _, none = quality.gate(gold, "processed", quarantine=True)
    quality.write_quarantine(none, "processed", str(tmp_path))
    assert pd.read_csv(path).empty  # header only: nothing in quarantine


def test_silver_to_gold_on_the_real_master_table(tmp_path):
    if not os.path.exists(layers.MASTER):
        pytest.skip("data/silver/master.csv is built by the pipeline (CI builds it before the tests)")
    out = tmp_path / "processed.csv"
    prepare_data(raw_path=layers.MASTER, out_path=str(out))
    quarantined = pd.read_csv(tmp_path / "quarantine" / "processed.csv")
    assert set(quarantined["quarantine_rule"]) == {"range_by"}  # only implausible yields are set aside
    gold = pd.read_csv(out)
    assert len(gold) + len(quarantined) == len(pd.read_csv(layers.MASTER).dropna(
        subset=["prev_yield", "prev2_yield", "prev3_yield"]))
    # quarantine changed nothing in the gold table itself: same data version as the committed one
    assert data_version.sha256(str(out))[:12] == pd.read_csv(layers.DATA_VERSIONS).iloc[-1]["data_version"]


def test_a_rejected_book_is_recorded_once(tmp_path):
    book = tmp_path / "mnfsr" / "CAP 2030-31.pdf"
    book.parent.mkdir()
    book.write_bytes(b"%PDF-1.4 a book")
    log = str(tmp_path / "books.csv")
    t = datetime(2027, 1, 1, tzinfo=timezone.utc)
    assert quality.record_book("mnfsr", str(book), "2 of 40 total checks failed", log, path=log, now=t) is True
    assert quality.record_book("mnfsr", str(book), "2 of 40 total checks failed", log, path=log, now=t) is False
    rows = pd.read_csv(log)
    assert len(rows) == 1 and rows.loc[0, "sha256"] == layers.sha256_file(str(book))


def test_reading_books_quarantines_a_book_that_cannot_be_read(tmp_path):
    (tmp_path / "mnfsr").mkdir()
    (tmp_path / "mnfsr" / "broken.pdf").write_bytes(b"not a pdf")
    log = tmp_path / "books.csv"
    read_books.read_folder(str(tmp_path), str(tmp_path / "accepted"), str(tmp_path / "run"), str(log))
    rows = pd.read_csv(log)
    assert list(rows["book"]) == ["broken.pdf"] and rows.loc[0, "reason"].startswith("could not read")


def test_summary_counts_what_is_in_quarantine(tmp_path, gold):
    bad = gold.copy()
    bad.loc[[0, 1], "yield_t_ha"] = 999.0
    _, rejected = quality.gate(bad, "processed", quarantine=True)
    quality.write_quarantine(rejected, "processed", str(tmp_path))
    text = quality.summary(str(tmp_path))
    assert "| data/quarantine/processed.csv | 2 | range_by: 2 |" in text
    assert "Nothing in quarantine" in quality.summary(str(tmp_path / "empty"))
