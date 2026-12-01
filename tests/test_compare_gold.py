"""Tests for checking the gold table against the last trusted version (src/compare_gold.py).

Every scenario starts from the real gold table: a "previous version" is recorded from it with
data_version.record (the same code the monthly workflow uses), then one realistic change is made.
"""

import pandas as pd
import pytest

from src import compare_gold as cg
from src import data_version, layers

GOLD = pd.read_csv(layers.PROCESSED)


def versions_with(before, tmp_path):
    """A DATA_VERSIONS.csv whose last line is `before` (the trusted version)."""
    path = tmp_path / "before.csv"
    before.to_csv(path, index=False)
    versions = tmp_path / "DATA_VERSIONS.csv"
    data_version.record("trusted", processed=str(path), versions=str(versions), patterns=[])
    return str(versions)


def check(now, before, tmp_path, approvals=None):
    path = tmp_path / "now.csv"
    now.to_csv(path, index=False)
    return cg.run(str(path), versions_with(before, tmp_path), approvals or str(tmp_path / "none.csv"))


def levels(result):
    return {(f["crop"], f["measure"]): f["level"] for f in result["findings"] if f["level"] != "ok"}


def without_newest_year(df):
    return df[df["year"] < df["crop"].map(df.groupby("crop")["year"].max())]


def test_the_committed_version_line_matches_the_committed_gold_table():
    line = pd.read_csv(layers.DATA_VERSIONS).iloc[-1]
    assert line["data_version"] == data_version.sha256(layers.PROCESSED)[:12]
    assert cg.line_stats(line) == cg.stats(GOLD)


def test_today_there_is_nothing_older_to_compare_with():
    result = cg.run()
    assert result["trusted"] is None and not result["blocked"]


def test_a_normal_yearly_update_passes_without_a_flag(tmp_path):
    result = check(GOLD, without_newest_year(GOLD), tmp_path)  # the real 2024 / 2025 seasons arriving
    assert not result["blocked"] and levels(result) == {}


def test_rows_fanning_out_like_the_slide_deck_story_is_blocked(tmp_path):
    wheat = GOLD[GOLD["crop"] == "wheat"]
    doubled = pd.concat([GOLD, wheat.sample(frac=0.12, random_state=0)], ignore_index=True)  # a join that doubles 12%
    result = check(doubled, GOLD, tmp_path)
    assert result["blocked"] and levels(result) == {("wheat", "rows"): "block"}


def test_a_lost_year_is_blocked(tmp_path):
    lost = GOLD[~((GOLD["crop"] == "wheat") & (GOLD["year"] == 2025))]
    result = check(lost, GOLD, tmp_path)
    assert result["blocked"]
    assert levels(result) == {("wheat", "newest year"): "block", ("wheat", "rows"): "block"}


def test_a_moderate_increase_is_flagged_not_blocked(tmp_path):
    rice = GOLD[GOLD["crop"] == "rice"]
    more = pd.concat([GOLD, rice.sample(frac=0.07, random_state=0)], ignore_index=True)
    result = check(more, GOLD, tmp_path)
    assert not result["blocked"] and levels(result) == {("rice", "rows"): "flag"}


@pytest.mark.parametrize("factor, level", [(1.03, "flag"), (1.08, "block")])
def test_mean_yield_shift(tmp_path, factor, level):
    shifted = GOLD.copy()
    shifted.loc[shifted["crop"] == "cotton", "yield_t_ha"] *= factor  # e.g. a unit read wrongly from a book
    result = check(shifted, GOLD, tmp_path)
    assert levels(result) == {("cotton", "mean yield (t/ha)"): level}
    assert result["blocked"] == (level == "block")


def test_an_approved_block_passes_and_says_who_approved_it(tmp_path):
    lost = GOLD[~((GOLD["crop"] == "wheat") & (GOLD["year"] == 2025))]
    first = check(lost, GOLD, tmp_path)
    assert first["blocked"]
    approvals = tmp_path / "APPROVED_CHANGES.csv"
    pd.DataFrame([{"data_version": first["version"], "approved_by": "Adeena Arif", "date": "2026-12-01",
                   "reason": "test"}]).to_csv(approvals, index=False)
    result = check(lost, GOLD, tmp_path, str(approvals))
    assert not result["blocked"] and result["approval"]["approved_by"] == "Adeena Arif"
    assert "Approved by Adeena Arif" in cg.markdown(result)


def test_the_report_tells_the_reviewer_what_to_do(tmp_path):
    lost = GOLD[~((GOLD["crop"] == "wheat") & (GOLD["year"] == 2025))]
    text = cg.markdown(check(lost, GOLD, tmp_path))
    assert "| wheat | newest year | 2025 | 2024 | -1 | BLOCK |" in text
    assert "data/APPROVED_CHANGES.csv" in text


def test_the_limits_come_from_the_gold_contract():
    from src import contracts
    limits = contracts.load("processed")["change_limits"]
    assert limits["rows_increase_pct"] == {"flag": 5, "block": 10}
    assert limits["mean_yield_change_pct"] == {"flag": 2, "block": 5}
    assert limits["rows_decrease"] == "block" and limits["newest_year_back"] == "block"
