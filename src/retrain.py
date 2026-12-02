"""Automated annual / drift-triggered retraining with fair promotion gate & Discord alerts.

Workflow:
1. Optionally check per-crop drift first (when --check-drift is passed). If no
   drift is detected and --force is not set, skip retraining cleanly.
2. Compute expanding train / val / test windows from the latest available year.
3. Train candidate models on the updated training window and pick the best one
   on `val_score`.
4. Score the currently deployed model (`models/model.pkl`) on the EXACT SAME
   validation & test windows so the comparison is strictly apples-to-apples.
5. Promote (register new MLflow version + update `models/model.pkl` and
   `models/best_run.json`) ONLY if `new_val_score < current_val_score`.
6. Post a summary alert to Discord when `DISCORD_WEBHOOK_URL` is configured.
"""

import argparse
import json
import os
import pickle
import shutil
import sys
from datetime import datetime, timezone

import mlflow
import pandas as pd
import requests

from src import data_version
from src.drift import run_drift_check
from src.prepare_data import CROPS, FEATURES, TARGET
from src.train import (
    BEST_RUN_PATH,
    CANDIDATES,
    DATA_PATH,
    EXPERIMENT,
    MODEL_PATH,
    REGISTERED_NAME,
    metrics,
    train_one,
)

LAST_RETRAIN_PATH = os.path.join(os.path.dirname(BEST_RUN_PATH) or ".", "last_retrain.json")


def _write_last_retrain(summary: dict, path: str | None = None) -> None:
    """Always write a small result file so CI can tell if a run was promoted."""
    target = path or LAST_RETRAIN_PATH
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(target, "w") as f:
        json.dump(summary, f, indent=2, default=str)


def compute_expanding_splits(df: pd.DataFrame, val_years: int = 3, test_years: int = 3):
    """Build train / val / test splits dynamically from the latest available year.

    Preserves the M1 baseline split (train <= 2017, val 2018-2020, test 2021-2023)
    when max_year <= 2023, and advances forward as new annual data is added.
    """
    max_year = int(df["year"].max())
    if max_year <= 2023:
        train_end, val_start, val_end = 2017, 2018, 2020
        test_start, test_end = 2021, 2023
    else:
        test_end = max_year
        test_start = max_year - test_years + 1
        val_end = test_start - 1
        val_start = val_end - val_years + 1
        train_end = val_start - 1

    train_df = df[df["year"] <= train_end]
    val_df = df[(df["year"] >= val_start) & (df["year"] <= val_end)]
    test_df = df[(df["year"] >= test_start) & (df["year"] <= test_end)]
    return train_df, val_df, test_df, (train_end, val_start, val_end, test_start, test_end)


def load_current_best_score(best_run_path: str = BEST_RUN_PATH) -> float | None:
    """Read current production model's recorded validation score if available."""
    if not os.path.exists(best_run_path):
        return None
    with open(best_run_path) as f:
        data = json.load(f)
    score = data.get("val_score")
    return float(score) if score is not None else None


def evaluate_current_model(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_path: str = MODEL_PATH,
    best_run_path: str = BEST_RUN_PATH,
) -> tuple[float | None, dict | None]:
    """Score the existing production model on the exact same val/test windows.

    If `model_path` exists on disk, loads it and computes fresh metrics on
    `val_df` and `test_df` for a fair same-window comparison. Falls back to
    `best_run_path['val_score']` when no model pickle is present on disk.
    """
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            current_model = pickle.load(f)
        cur_val_m = metrics(
            val_df[TARGET],
            current_model.predict(val_df[FEATURES]),
            val_df["crop"],
            prefix="val",
        )
        cur_test_m = metrics(
            test_df[TARGET],
            current_model.predict(test_df[FEATURES]),
            test_df["crop"],
            prefix="test",
        )
        combined = {**cur_val_m, **cur_test_m}
        return float(cur_val_m["val_score"]), combined

    return load_current_best_score(best_run_path), None


def should_promote(new_val_score: float, current_val_score: float | None, min_improvement: float = 0.0) -> bool:
    """Return True if there is no existing model or new_val_score beats current_val_score."""
    if current_val_score is None:
        return True
    return new_val_score < (current_val_score - min_improvement)


def send_retrain_discord_alert(summary: dict, webhook_url: str | None = None) -> bool:
    """Post retraining outcome and before/after metrics to Discord."""
    url = webhook_url or os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    status_label = "PROMOTED" if summary["promoted"] else "REJECTED (kept current model)"
    prev_val = f"{summary['previous_val_score']:.4f}" if summary["previous_val_score"] is not None else "none"
    new_val = f"{summary['new_val_score']:.4f}"
    new_test = f"{summary['test_score']:.4f}"
    prev_test = (
        f"{summary['previous_test_score']:.4f}"
        if summary.get("previous_test_score") is not None
        else "n/a"
    )

    lines = [
        f"**Crop Yield API — Retraining Report: {status_label}**",
        f"• Candidate model: `{summary['model_type']}` (data `{summary.get('data_version', 'unknown')}`, rows `{summary.get('data_rows', '?')}`)",
        f"• Splits: train `<= {summary['train_end']}`, val `{summary['val_start']}-{summary['val_end']}`, test `{summary['test_start']}-{summary['test_end']}`",
        f"• Validation score (same window): current `{prev_val}` → candidate `{new_val}`",
        f"• Held-out test score (same window): current `{prev_test}` → candidate `{new_test}`",
    ]
    if summary.get("registered_version"):
        lines.append(f"• MLflow registry: `{REGISTERED_NAME}` **v{summary['registered_version']}**")

    crop_parts = []
    for crop in CROPS:
        key = f"val_rmse_{crop}"
        if key in summary:
            crop_parts.append(f"{crop}=`{summary[key]:.3f}`")
    if crop_parts:
        lines.append(f"• Candidate val RMSE by crop: {', '.join(crop_parts)}")

    message = "\n".join(lines)

    if not url:
        print("[RETRAIN ALERT - DRY RUN (DISCORD_WEBHOOK_URL not set)]\n" + message, file=sys.stderr)
        return False

    resp = requests.post(url, json={"content": message}, timeout=10)
    resp.raise_for_status()
    print(f"[RETRAIN ALERT SENT] Discord webhook notified (status {resp.status_code}).", file=sys.stderr)
    return True


def retrain(
    data_path: str = DATA_PATH,
    best_run_path: str = BEST_RUN_PATH,
    model_path: str = MODEL_PATH,
    check_drift: bool = False,
    drift_year: int | None = None,
    force: bool = True,
    candidates=None,
) -> dict:
    """Run candidate retraining and promote only if same-window validation score improves."""
    if check_drift and not force:
        drift_report = run_drift_check(data_path=data_path, target_year=drift_year)
        if not drift_report["drift_detected"]:
            result = {
                "status": "skipped_no_drift",
                "promoted": False,
                "drift_year": drift_year,
            }
            print("No drift detected and --force not set; skipping retraining.")
            _write_last_retrain(result)
            return result

    df = pd.read_csv(data_path)
    train_df, val_df, test_df, bounds = compute_expanding_splits(df)
    train_end, val_start, val_end, test_start, test_end = bounds
    print(
        f"Retraining splits: train <= {train_end} ({len(train_df)} rows), "
        f"val {val_start}-{val_end} ({len(val_df)} rows), "
        f"test {test_start}-{test_end} ({len(test_df)} rows)"
    )

    mlflow.set_experiment(EXPERIMENT)
    model_candidates = candidates if candidates is not None else CANDIDATES
    data_info = data_version.describe(data_path)
    print(f"Data version {data_info['data_version']} ({data_info['rows']} rows), code {data_info['git_commit']}")

    best = None
    for name, cls, params in model_candidates:
        model, m, run_id, uri = train_one(name, cls, params, train_df, val_df, data_info, df)
        if best is None or m["val_score"] < best["metrics"]["val_score"]:
            best = {
                "model": model,
                "metrics": m,
                "run_id": run_id,
                "uri": uri,
                "model_type": name,
                "params": params,
            }

    current_score, current_metrics = evaluate_current_model(
        val_df,
        test_df,
        model_path=model_path,
        best_run_path=best_run_path,
    )
    new_score = float(best["metrics"]["val_score"])
    promoted = should_promote(new_score, current_score)

    test_m = metrics(
        test_df[TARGET],
        best["model"].predict(test_df[FEATURES]),
        test_df["crop"],
        prefix="test",
    )

    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_metrics(test_m)
        if current_score is not None:
            mlflow.log_metric("previous_val_score_same_window", current_score)
        mlflow.set_tag("retrain_candidate", "true")
        mlflow.set_tag("promoted", str(promoted).lower())

    summary = {
        "status": "promoted" if promoted else "rejected_not_better",
        "promoted": promoted,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": best["run_id"],
        "model_type": best["model_type"],
        "params": best["params"],
        "train_end": train_end,
        "val_start": val_start,
        "val_end": val_end,
        "test_start": test_start,
        "test_end": test_end,
        "previous_val_score": current_score,
        "previous_test_score": float(current_metrics["test_score"]) if current_metrics else None,
        "new_val_score": new_score,
        "val_score": new_score,
        **data_version.summary_fields(data_info),
        **best["metrics"],
        **test_m,
    }

    if promoted:
        version = mlflow.register_model(best["uri"], REGISTERED_NAME)
        model_dir = os.path.dirname(model_path) or "."
        os.makedirs(model_dir, exist_ok=True)
        versioned = os.path.join(
            model_dir,
            f"model_v{version.version}_{best['model_type']}.pkl",
        )
        with open(versioned, "wb") as f:
            pickle.dump(best["model"], f)
        shutil.copyfile(versioned, model_path)

        summary["registered_version"] = int(version.version)
        summary["model_file"] = versioned
        best_run_dir = os.path.dirname(best_run_path)
        if best_run_dir:
            os.makedirs(best_run_dir, exist_ok=True)
        with open(best_run_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(
            f"PROMOTED '{REGISTERED_NAME}' v{version.version}: "
            f"val_score {new_score:.4f} (previous same-window={current_score})"
        )
    else:
        print(
            f"NOT PROMOTED: candidate val_score {new_score:.4f} did not beat "
            f"current same-window val_score {current_score:.4f}"
        )

    _write_last_retrain(summary)
    send_retrain_discord_alert(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Annual / drift-triggered model retraining pipeline.")
    parser.add_argument("--data-path", default=DATA_PATH, help="Path to processed dataset CSV")
    parser.add_argument("--check-drift", action="store_true", help="Only retrain if drift check triggers")
    parser.add_argument(
        "--drift-year",
        type=int,
        default=None,
        help="Optional explicit year slice to check when --check-drift is set (defaults to latest season per crop)",
    )
    parser.add_argument("--force", action="store_true", help="Force retraining even if no drift is detected")
    args = parser.parse_args()

    force = args.force or not args.check_drift
    retrain(
        data_path=args.data_path,
        check_drift=args.check_drift,
        drift_year=args.drift_year,
        force=force,
    )


if __name__ == "__main__":
    main()