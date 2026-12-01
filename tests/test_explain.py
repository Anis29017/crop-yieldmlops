"""Tests for /explain (src/explain.py): on real rows, the explanation must give exactly the forecast
/predict gives, and the effects must multiply back to it."""

import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src import layers
from src.app import app, load_model
from src.blue_green import SAMPLE
from src.explain import NotExplainable, explain
from src.prepare_data import FEATURES
from src.train import build_pipeline

client = TestClient(app)
GOLD = pd.read_csv(layers.PROCESSED)
needs_model = pytest.mark.skipif(not os.path.exists("models/model.pkl"), reason="run train.py first")


def real_rows(n_per_crop=5):
    return pd.concat([d.sample(n_per_crop, random_state=1) for _, d in GOLD.groupby("crop")])


def check_explanation(model, row):
    e = explain(model, row)
    assert e["predicted_yield_t_ha"] == pytest.approx(float(model.predict(row)[0]), abs=1e-3)
    product = e["baseline_t_ha"] * np.prod([1 + x["effect_percent"] / 100 for x in e["effects"]])
    assert product == pytest.approx(e["predicted_yield_t_ha"], rel=5e-3)  # effects are rounded to 0.01%
    assert sorted(x["feature"] for x in e["effects"]) == sorted(FEATURES)  # one effect per input field
    for x in e["effects"]:  # the label always agrees with the number shown
        assert x["direction"] == ("up" if x["effect_percent"] > 0 else "down" if x["effect_percent"] < 0 else "none")
    sizes = [abs(x["effect_percent"]) for x in e["effects"]]
    assert sizes == sorted(sizes, reverse=True)
    return e


@needs_model
def test_explanation_equals_the_forecast_on_real_rows_of_every_crop():
    model = load_model()
    for _, r in real_rows().iterrows():
        check_explanation(model, r.to_frame().T.astype(GOLD.dtypes.to_dict())[FEATURES])


@needs_model
def test_explain_endpoint_matches_predict():
    p = client.post("/predict", json=SAMPLE).json()
    r = client.post("/explain", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_yield_t_ha"] == p["predicted_yield_t_ha"]
    assert {e["feature"] for e in body["effects"]} >= {"crop", "province", "prev_yield", "season_rain_mm"}
    assert body["district"] == "Faisalabad" and "TreeSHAP" in body["method"]


def test_explain_rejects_invalid_input():
    assert client.post("/explain", json={**SAMPLE, "crop": "maize"}).status_code == 422


def small_model(tree):
    train = GOLD[GOLD["year"] <= 2015]
    return build_pipeline(tree).fit(train[FEATURES], train["yield_t_ha"])


def test_xgboost_models_are_explained_too():
    model = small_model(XGBRegressor(n_estimators=30, max_depth=3))
    check_explanation(model, real_rows(2).iloc[[0]][FEATURES])


def test_a_model_without_contributions_says_so():
    model = small_model(RandomForestRegressor(n_estimators=5, max_depth=3, random_state=0))
    with pytest.raises(NotExplainable, match="LightGBM and XGBoost"):
        explain(model, real_rows(1).iloc[[0]][FEATURES])
