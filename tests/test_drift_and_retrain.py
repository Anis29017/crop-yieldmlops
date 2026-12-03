"""Tests for climate drift (src/drift.py) and the retraining gate (src/retrain.py).

Every test runs on the real gold table (data/gold/processed.csv): the 2022 floods are the real
2022 seasons, and an ordinary year is the real 2021.
"""

import json
import os
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from src import drift, layers
from src.drift import detect_feature_drift, reference_end, run_drift_check, send_discord_alert
from src.retrain import compute_expanding_splits, retrain, should_promote

GOLD = pd.read_csv(layers.PROCESSED)
KHARIF = ["cotton", "rice", "sugarcane"]  # grown through the monsoon, when the 2022 floods came


def season(crop, year):
    return GOLD[(GOLD["crop"] == crop) & (GOLD["year"] == year)]


def training(crop, train_end=2019):
    return GOLD[(GOLD["crop"] == crop) & (GOLD["year"] <= train_end)]


@pytest.fixture(autouse=True)
def no_live_service(monkeypatch, tmp_path):
    """No test asks the live service, reads a local best_run.json, or posts to Discord."""
    monkeypatch.delenv("ROUTER_URL", raising=False)
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    monkeypatch.setattr(drift, "BEST_RUN_PATH", str(tmp_path / "no_best_run.json"))


# ---------- drift ----------

def test_only_the_seasons_climate_is_checked():
    assert drift.DRIFT_FEATURES == ["season_tmax_mean", "season_rain_mm", "heat_days_40c"]
    # prev_yield rises over the decades and rain_anomaly is measured against the long-term average:
    # both would flag every season
    assert "prev_yield" not in drift.DRIFT_FEATURES and "rain_anomaly" not in drift.DRIFT_FEATURES


@pytest.mark.parametrize("crop", KHARIF)
def test_the_2022_floods_are_flagged_on_every_climate_input(crop):
    report = detect_feature_drift(training(crop), season(crop, 2022))
    assert report["drift_detected"] is True
    assert set(report["drifted_features"]) == set(drift.DRIFT_FEATURES)
    rain = report["features"]["season_rain_mm"]
    assert rain["current_mean"] > 1.4 * rain["reference_mean"]  # a much wetter season


def test_wheat_2022_ended_before_the_floods_and_only_its_heat_days_are_flagged():
    report = detect_feature_drift(training("wheat"), season("wheat", 2022))
    assert report["drifted_features"] == ["heat_days_40c"]


@pytest.mark.parametrize("crop", ["wheat", *KHARIF])
def test_an_ordinary_year_is_not_flagged(crop):
    report = detect_feature_drift(training(crop), season(crop, 2021))
    assert report["drift_detected"] is False and report["drifted_features"] == []


def test_an_input_needs_a_large_shift_not_only_a_small_p_value():
    # wheat 2025 heat days: p < 0.05, but KS just under 0.3, so not flagged
    report = detect_feature_drift(training("wheat"), season("wheat", 2025))
    heat = report["features"]["heat_days_40c"]
    assert heat["p_value"] < drift.P_THRESHOLD and heat["ks_statistic"] <= drift.KS_THRESHOLD
    assert heat["drifted"] is False


def test_the_report_names_the_reference_years_and_the_flood_crops(tmp_path):
    report = run_drift_check(target_year=2022, report_path=str(tmp_path / "r.json"), train_end=2019)
    assert report["reference_end"] == 2019 and report["reference_source"] == "--train-end"
    assert sorted(report["drifted_crops"]) == ["cotton", "rice", "sugarcane", "wheat"]
    saved = json.loads((tmp_path / "r.json").read_text())
    assert saved["crops"]["cotton"]["target_year"] == 2022
    text = drift.format_markdown_report(report)
    assert "years <= 2019" in text and "| cotton | 2022 |" in text


def test_2021_gives_a_quiet_report(tmp_path):
    report = run_drift_check(target_year=2021, report_path=str(tmp_path / "r.json"), train_end=2019)
    assert report["drift_detected"] is False
    assert "No significant climate drift" in drift.format_markdown_report(report)


# ---------- which training years ----------

def test_reference_years_come_from_the_live_models_best_run(tmp_path):
    best = tmp_path / "best_run.json"
    best.write_text(json.dumps({"train_end": 2019}))
    assert reference_end(best_run_path=str(best), router_url="") == (2019, str(best))


def test_reference_years_come_from_the_live_service_when_there_is_no_local_file(tmp_path):
    answer = MagicMock()
    answer.json.return_value = {"train_end": 2019, "image_tag": "retrain-3"}
    with patch("src.drift.requests.get", return_value=answer) as get:
        assert reference_end(best_run_path=str(tmp_path / "none.json"), router_url="https://router") == (
            2019, "live service /version")
    get.assert_called_once_with("https://router/version", timeout=120)


def test_without_any_source_the_reference_is_the_train_py_split(tmp_path):
    with patch("src.drift.requests.get", side_effect=drift.requests.ConnectionError("asleep")):
        assert reference_end(best_run_path=str(tmp_path / "none.json"), router_url="https://router") == (
            2017, "src/train.py split")
    assert reference_end(2020) == (2020, "--train-end")


def test_train_py_and_the_api_report_the_training_years():
    from src import app, train
    assert "train_end" in app.VERSION_FIELDS
    assert train.TRAIN_END == 2017


# ---------- alerts ----------

def test_discord_alert_posts_when_webhook_configured(tmp_path):
    report = run_drift_check(target_year=2022, report_path=str(tmp_path / "r.json"), quiet=True, train_end=2019)
    with patch("src.drift.requests.post", return_value=MagicMock(status_code=204)) as post:
        assert send_discord_alert(report, webhook_url="https://discord.com/api/webhooks/test/token") is True
    message = post.call_args.kwargs["json"]["content"]
    assert "**cotton** (year `2022`" in message and "(<= `2019`)" in message


# ---------- retraining gate ----------

def test_should_promote_gate():
    assert should_promote(0.145, 0.150) is True
    assert should_promote(0.155, 0.150) is False
    assert should_promote(0.150, 0.150) is False
    assert should_promote(0.160, None) is True


def test_expanding_splits_follow_the_newest_year():
    _, _, _, bounds = compute_expanding_splits(GOLD)                       # data up to 2025
    assert bounds == (2019, 2020, 2022, 2023, 2025)
    _, _, _, bounds = compute_expanding_splits(GOLD[GOLD["year"] <= 2023])  # the M1 data, up to 2023
    assert bounds == (2017, 2018, 2020, 2021, 2023)


def test_retrain_rejects_when_not_better(tmp_path, monkeypatch):
    data = os.path.abspath(layers.PROCESSED)
    monkeypatch.chdir(tmp_path)
    best_run_path = tmp_path / "models" / "best_run.json"
    best_run_path.parent.mkdir(parents=True, exist_ok=True)
    best_run_path.write_text(json.dumps({"val_score": 0.0}))  # a score no model can beat

    tiny_candidate = [("random_forest", RandomForestRegressor, {"n_estimators": 10, "max_depth": 3})]
    res = retrain(
        data_path=data,
        best_run_path=str(best_run_path),
        model_path=str(tmp_path / "models" / "model.pkl"),
        force=True,
        candidates=tiny_candidate,
    )
    assert res["promoted"] is False
    assert res["status"] == "rejected_not_better"
    assert res["train_end"] == 2019
