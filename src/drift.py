"""Climate-driven data drift detection and Discord alerting (per crop).

Asks one question: is a crop's newest season (or an explicit --year, such as the 2022 floods)
climatically unlike the seasons the live model was trained on? If so, the model is forecasting
outside what it learned, and an alert goes to Discord.

  compared    each crop's season against that crop's rows in the live model's training years
  inputs      season_tmax_mean, season_rain_mm, heat_days_40c: the season's climate.
              Left out on purpose: prev_yield (yields rise over the decades, so it always
              "drifts"; the model already handles that trend) and rain_anomaly (it is measured
              against the long-term average, so a single season never looks average).
  flagged     an input only when its shift is both significant and large: two-sample
              Kolmogorov-Smirnov p < 0.05 AND KS statistic > 0.3. All districts in one season
              share that season's weather, so p alone flags even modest shifts.
  drifted     a crop with at least one flagged input.

On the real data this flags the 2022 floods (cotton, rice and sugarcane on all three inputs;
wheat, whose season ended before the floods, on heat days only) and nothing in an ordinary year
such as 2021.

The training years ("<= train_end") come from, in this order: --train-end; models/best_run.json
(the retraining workflow fetches the live model's file); the live service's /version through
ROUTER_URL; 2017, the split of src/train.py.

Writes a JSON report, optionally appends a Markdown report (--report <path>, '-' for stdout) for
pull request texts, and sends a Discord alert when drift is found.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
from scipy.stats import ks_2samp

from src import layers
from src.prepare_data import FEATURES

DATA_PATH = layers.PROCESSED
REPORT_PATH = "models/drift_report.json"
BEST_RUN_PATH = "models/best_run.json"
TRAIN_END = 2017  # the training years of src/train.py (year <= 2017), when nothing else says otherwise

DRIFT_FEATURES = ["season_tmax_mean", "season_rain_mm", "heat_days_40c"]
P_THRESHOLD = 0.05
KS_THRESHOLD = 0.3


def reference_end(train_end=None, best_run_path=BEST_RUN_PATH, router_url=None):
    """(last training year, where it came from) for the live model; see the module docstring."""
    if train_end is not None:
        return int(train_end), "--train-end"
    try:
        with open(best_run_path) as f:
            value = json.load(f).get("train_end")
        if value is not None:
            return int(value), best_run_path
    except (OSError, ValueError):
        pass
    router_url = (os.getenv("ROUTER_URL", "") if router_url is None else router_url).rstrip("/")
    if router_url:
        try:
            # through the router, /version is answered by the live colour; a sleeping free service
            # can take about a minute to answer
            value = requests.get(f"{router_url}/version", timeout=120).json().get("train_end")
            if value is not None:
                return int(value), "live service /version"
        except (requests.RequestException, ValueError):
            pass
    return TRAIN_END, "src/train.py split"


def detect_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list[str] | None = None,
    p_threshold: float = P_THRESHOLD,
    ks_threshold: float = KS_THRESHOLD,
    min_drifted_features: int = 1,
) -> dict:
    """Compare current_df against reference_df feature-by-feature using KS tests."""
    cols = [c for c in (features or DRIFT_FEATURES) if c in reference_df.columns and c in current_df.columns]
    if reference_df.empty or current_df.empty:
        raise ValueError("Reference and current DataFrames must both be non-empty.")

    feature_results = {}
    drifted_features = []

    for col in cols:
        ref_vals = reference_df[col].dropna().to_numpy(dtype=float)
        cur_vals = current_df[col].dropna().to_numpy(dtype=float)
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        ks_stat, p_value = ks_2samp(ref_vals, cur_vals)
        ref_mean = float(np.mean(ref_vals))
        cur_mean = float(np.mean(cur_vals))
        ref_std = float(np.std(ref_vals))
        z_shift = float((cur_mean - ref_mean) / ref_std) if ref_std > 0 else 0.0

        drifted = bool((p_value < p_threshold) and (ks_stat > ks_threshold))
        if drifted:
            drifted_features.append(col)

        feature_results[col] = {
            "ks_statistic": round(float(ks_stat), 4),
            "p_value": round(float(p_value), 6),
            "reference_mean": round(ref_mean, 4),
            "current_mean": round(cur_mean, 4),
            "z_shift": round(z_shift, 4),
            "drifted": drifted,
        }

    drift_detected = len(drifted_features) >= min_drifted_features
    return {
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "p_threshold": p_threshold,
        "ks_threshold": ks_threshold,
        "drift_detected": drift_detected,
        "drifted_feature_count": len(drifted_features),
        "drifted_features": drifted_features,
        "features": feature_results,
    }


def format_markdown_report(report: dict) -> str:
    """Render a concise Markdown summary suitable for a GitHub PR body."""
    lines = ["### Data Drift Check (Per Crop)", ""]
    if "reference_end" in report:
        lines += [f"Each crop's season compared with its rows in years <= {report['reference_end']} (the live "
                  f"model's training years, from {report.get('reference_source', '')}); climate inputs only; an "
                  f"input is flagged when KS > {KS_THRESHOLD} and p < {P_THRESHOLD}.", ""]
    lines.append("| Crop | Target Year | Rows (Cur / Ref) | Drift Detected | Drifted Features |")
    lines.append("| :--- | :---: | :---: | :---: | :--- |")

    for crop, res in report.get("crops", {}).items():
        status = "YES" if res["drift_detected"] else "No"
        feats = ", ".join(f"`{f}`" for f in res["drifted_features"]) if res["drifted_features"] else "none"
        lines.append(
            f"| {crop} | {res.get('target_year', '')} | {res.get('current_rows', '')} / {res.get('reference_rows', '')} | "
            f"**{status}** | {feats} |"
        )

    drifted_crops = report.get("drifted_crops", [])
    lines.append("")
    if drifted_crops:
        lines.append(f"**Result:** Drift detected in **{len(drifted_crops)}** crop(s): {', '.join(drifted_crops)}.")
    else:
        lines.append("**Result:** No significant climate drift detected.")
    return "\n".join(lines)


def send_discord_alert(report, webhook_url=None, label=None, **kwargs):
    """Post a per-crop drift alert to Discord if a webhook URL is configured."""
    url = webhook_url or os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    
    drifted_crops = report.get("drifted_crops", [])
    target_label = label or report.get("target_label", "Run")
    drift_detected = report.get("drift_detected", False)

    if "crops" in report and drifted_crops:
        summary_lines = [
            f"**Crop Yield API — Data Drift Alert ({target_label})**",
            f"• Drift detected: `{drift_detected}` ({len(drifted_crops)}/{len(report.get('crops', {}))} crops shifted)",
            f"• Compared with the live model's training years (<= `{report.get('reference_end', '')}`)",
        ]
        for crop in drifted_crops:
            res = report["crops"][crop]
            feats = ", ".join(res["drifted_features"])
            summary_lines.append(
                f"• **{crop}** (year `{res.get('target_year', '')}`, `{res.get('current_rows', '')}` vs `{res.get('reference_rows', '')}` rows): `{feats}`"
            )
            for feat in res["drifted_features"]:
                stats = res["features"][feat]
                summary_lines.append(
                    f"  - `{feat}`: mean `{stats.get('reference_mean', '')}` → `{stats.get('current_mean', '')}` "
                    f"(KS={stats.get('ks_statistic', '')}, p={stats.get('p_value', '')})"
                )
        message = "\n".join(summary_lines)
    else:
        drifted_features = report.get("drifted_features", [])
        message = (
            f"**Crop Yield API — Data Drift Alert ({target_label})**\n"
            f"• Drift detected: `{drift_detected}`\n"
            f"• Drifted features: {', '.join(drifted_features) if drifted_features else 'none'}"
        )

    if not url:
        print("[ALERT - DRY RUN (DISCORD_WEBHOOK_URL not set)]\n" + message, file=sys.stderr)
        return False

    resp = requests.post(url, json={"content": message}, timeout=10)
    resp.raise_for_status()
    print(f"[ALERT SENT] Discord webhook notified (status {resp.status_code}).", file=sys.stderr)
    return True


def run_drift_check(
    data_path: str = DATA_PATH,
    target_year: int | None = None,
    new_data_path: str | None = None,
    report_path: str = REPORT_PATH,
    quiet: bool = False,
    train_end: int | None = None,
) -> dict:
    """Run per-crop drift detection comparing each crop's newest year (or target_year) with its rows in
    the live model's training years (reference_end)."""
    ref_end, ref_source = reference_end(train_end)
    df = pd.read_csv(data_path)
    incoming_df = pd.read_csv(new_data_path) if new_data_path else df
    available_features = [f for f in DRIFT_FEATURES if f in FEATURES]

    crops = sorted(df["crop"].dropna().unique().tolist())
    crop_reports = {}
    drifted_crops = []

    for crop in crops:
        ref_crop = df[(df["crop"] == crop) & (df["year"] <= ref_end)]
        cur_pool = incoming_df[incoming_df["crop"] == crop]
        if ref_crop.empty or cur_pool.empty:
            continue

        year_to_check = int(target_year) if target_year is not None else int(cur_pool["year"].max())
        cur_crop = cur_pool[cur_pool["year"] == year_to_check]
        if cur_crop.empty:
            continue

        res = detect_feature_drift(ref_crop, cur_crop, features=available_features)
        res["target_year"] = year_to_check
        crop_reports[crop] = res
        if res["drift_detected"]:
            drifted_crops.append(crop)

    if not crop_reports:
        raise ValueError("No valid crop slices found to run drift detection.")

    label = f"year={target_year}" if target_year is not None else "latest season per crop"
    if new_data_path:
        label = f"{os.path.basename(new_data_path)} ({label})"

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "target_label": label,
        "reference_end": ref_end,
        "reference_source": ref_source,
        "drift_detected": len(drifted_crops) > 0,
        "drifted_crops": drifted_crops,
        "crops": crop_reports,
    }

    if report_path:
        parent = os.path.dirname(report_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

    if not quiet:
        print(f"Drift check ({label}, against years <= {ref_end} from {ref_source}): "
              f"drift_detected={report['drift_detected']}, drifted_crops={drifted_crops}")
    if report["drift_detected"] and not quiet:
        send_discord_alert(report)

    return report


def main():
    parser = argparse.ArgumentParser(description="Check incoming crop-yield features for per-crop climate drift.")
    parser.add_argument("--data-path", default=DATA_PATH, help="Path to master gold processed CSV")
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Optional explicit year slice to check (defaults to each crop's newest year)",
    )
    parser.add_argument("--new-data", default=None, help="Optional separate CSV of new incoming rows")
    parser.add_argument("--train-end", type=int, default=None,
                        help="Last training year of the live model (default: best_run.json, the live service, 2017)")
    parser.add_argument("--report-path", default=REPORT_PATH, help="Where to save JSON drift report")
    parser.add_argument(
        "--report",
        default=None,
        help="Optional Markdown file path to append the drift summary to (for PR bodies; use '-' for stdout)",
    )
    args = parser.parse_args()

    report = run_drift_check(
        data_path=args.data_path,
        target_year=args.year,
        new_data_path=args.new_data,
        report_path=args.report_path,
        quiet=bool(args.report),
        train_end=args.train_end,
    )
    if args.report:
        md = "\n" + format_markdown_report(report) + "\n"
        if args.report == "-":
            print(md)
        else:
            parent = os.path.dirname(args.report)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(args.report, "a", encoding="utf-8") as f:
                f.write(md)
        if report["drift_detected"]:
            send_discord_alert(report)


if __name__ == "__main__":
    main()