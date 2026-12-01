"""Explain one prediction: how much each feature moved the forecast, and in which direction.

The model (src/model.py, RecentYieldRatioRegressor) does not predict yield directly. It predicts
    log(yield / recent average),   recent average = mean of the previous 3 years' yields,
and the forecast is  recent average x exp(that).

The tree model's own per-feature contributions (TreeSHAP: LightGBM `pred_contrib`, XGBoost
`pred_contribs`) split that log value exactly into a base value plus one part per feature. On the
log scale the parts add up; in tonnes per hectare they multiply:

    forecast = recent average x exp(base) x exp(part_1) x exp(part_2) x ...
             = baseline_t_ha  x (1 + effect_1) x (1 + effect_2) x ...

so each feature's effect is reported as a percentage change of the forecast, and the effects
multiplied together with the baseline give the forecast exactly. Crop and province are one-hot
encoded inside the model; their parts are added back together so each input field gets one effect.
"""

import numpy as np
import pandas as pd

from src.model import recent_average
from src.prepare_data import FEATURES


class NotExplainable(Exception):
    """The model type has no built-in per-feature contributions."""


def _contributions(estimator, X):
    """(names, parts, base) on the model's log scale, for one row, before regrouping one-hot columns."""
    pre, tree = estimator[:-1], estimator[-1]
    Xt = pre.transform(X)
    names = list(pre.get_feature_names_out())
    kind = type(tree).__name__
    if kind == "LGBMRegressor":
        out = tree.predict(Xt, pred_contrib=True)[0]
    elif kind == "XGBRegressor":
        import xgboost as xgb
        out = tree.get_booster().predict(xgb.DMatrix(np.asarray(Xt, dtype=float)), pred_contribs=True)[0]
    else:
        raise NotExplainable(f"{kind} has no built-in per-feature contributions; /explain supports LightGBM and XGBoost")
    return names, np.asarray(out[:-1], dtype=float), float(out[-1])


def _input_field(name):
    """'cat__crop_wheat' -> 'crop', 'num__soil_ph' -> 'soil_ph'."""
    group, _, rest = name.partition("__")
    if group == "cat":
        return next(f for f in ("crop", "province") if rest.startswith(f + "_"))
    return rest


def explain(model, row):
    """Explain one prepared row (the FEATURES columns, as /predict uses). Returns a dict."""
    X = row[FEATURES]
    names, parts, base = _contributions(model.estimator_, X)
    by_field = pd.Series(parts, index=[_input_field(n) for n in names]).groupby(level=0).sum()
    ref = float(recent_average(X)[0])
    baseline = ref * np.exp(base)
    forecast = baseline * float(np.exp(by_field.sum()))
    effects = []
    for f, p in by_field.reindex(FEATURES).items():
        pct = round(float(np.exp(p) - 1) * 100, 2) + 0.0  # + 0.0 turns -0.0 into 0.0
        value = X.iloc[0][f]
        effects.append({"feature": f, "value": value.item() if hasattr(value, "item") else value,
                        "effect_percent": pct,
                        # from the rounded value, so an effect shown as 0 is never labelled up or down
                        "direction": "up" if pct > 0 else "down" if pct < 0 else "none"})
    effects.sort(key=lambda e: abs(e["effect_percent"]), reverse=True)
    return {
        "predicted_yield_t_ha": round(float(forecast), 3),
        "recent_average_t_ha": round(ref, 3),
        "baseline_t_ha": round(float(baseline), 3),
        "effects": effects,
        "how_to_read": "baseline_t_ha is the forecast before any feature is looked at (the 3-year average "
                       "times the model's average change). Each effect is the % change that feature makes; "
                       "baseline x (1 + effect/100) for every feature = predicted_yield_t_ha.",
        "method": f"{type(model.estimator_[-1]).__name__} per-feature contributions (TreeSHAP) on "
                  "log(yield / mean of the previous 3 years)",
    }
