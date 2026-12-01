"""Check a new gold table against the last trusted version before it is used.

Every check before this one looks at a table on its own: columns, types, ranges, keys. A change
can pass all of them and still be wrong - a join that doubles some rows, a book read twice, a year
that disappears. So the new data/gold/processed.csv is compared, crop by crop, with the last
trusted version: the last line of data/DATA_VERSIONS.csv with a different data version (the
lines on main are the ones a person reviewed and merged).

Measures per crop: newest year, number of rows, mean yield. The limits are in the gold contract
(contracts/gold/processed.yaml, change_limits):
  block   the newest year goes backwards, rows decrease, rows grow over 10%, mean yield moves
          over 5%: CI fails on the pull request, so it cannot go to main or be deployed
  flag    rows grow over 5%, mean yield moves over 2%: listed in the pull request as a warning
A normal yearly update adds about 3% rows per crop and moves the mean yield by under 1%.

A block that is a real change (e.g. two years of books arriving together) is approved by adding
the data version to data/APPROVED_CHANGES.csv, with who approved it and why, in the same pull
request. That line is the record that a person looked at it.

Usage:
  python -m src.compare_gold                      # exit 1 on a block that is not approved
  python -m src.compare_gold --report FILE        # also append the comparison as markdown
  python -m src.compare_gold --warn-only          # never exit 1 (the monthly workflow: the pull
                                                  # request opens and CI on it does the blocking)
"""

import argparse
import csv
import os
import sys

import pandas as pd

from src import contracts, data_version, layers

APPROVED = os.path.join(layers.DATA, "APPROVED_CHANGES.csv")
APPROVED_FIELDS = ["data_version", "approved_by", "date", "reason"]


def stats(df):
    """Newest year, rows and mean yield per crop."""
    g = df.groupby("crop")
    return {c: {"newest": int(g["year"].max()[c]), "rows": int(g.size()[c]),
                "mean_yield": round(float(g["yield_t_ha"].mean()[c]), 4)} for c in g.groups}


def trusted_line(current_version, versions=layers.DATA_VERSIONS):
    """The last line of DATA_VERSIONS.csv with a different data version, or None (no earlier version)."""
    if not os.path.exists(versions):
        return None
    t = pd.read_csv(versions)
    older = t[t["data_version"] != current_version]
    return older.iloc[-1] if len(older) else None


def line_stats(line):
    return {c: {"newest": int(line[f"newest_{c}"]), "rows": int(line[f"rows_{c}"]),
                "mean_yield": float(line[f"mean_yield_{c}"])} for c in data_version.CROPS}


def compare(now, before, limits):
    """One finding per crop and measure: before, now, change and level (ok / flag / block)."""
    out = []
    for crop in data_version.CROPS:
        a, b = before.get(crop), now.get(crop)
        if a is None or b is None:
            out.append({"crop": crop, "measure": "crop", "before": "present" if a else "absent",
                        "now": "present" if b else "absent", "change": "",
                        "level": "block" if a and not b else "flag"})
            continue
        level = "block" if b["newest"] < a["newest"] and limits.get("newest_year_back") == "block" else "ok"
        out.append({"crop": crop, "measure": "newest year", "before": a["newest"], "now": b["newest"],
                    "change": f"{b['newest'] - a['newest']:+d}", "level": level})
        pct = (b["rows"] / a["rows"] - 1) * 100
        inc = limits["rows_increase_pct"]
        level = ("block" if (pct < 0 and limits.get("rows_decrease") == "block") or pct > inc["block"]
                 else "flag" if pct > inc["flag"] else "ok")
        out.append({"crop": crop, "measure": "rows", "before": a["rows"], "now": b["rows"],
                    "change": f"{pct:+.1f}%", "level": level})
        pct = (b["mean_yield"] / a["mean_yield"] - 1) * 100
        lim = limits["mean_yield_change_pct"]
        level = "block" if abs(pct) > lim["block"] else "flag" if abs(pct) > lim["flag"] else "ok"
        out.append({"crop": crop, "measure": "mean yield (t/ha)", "before": a["mean_yield"], "now": b["mean_yield"],
                    "change": f"{pct:+.2f}%", "level": level})
    return out


def approved(version, path=APPROVED):
    if not os.path.exists(path):
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return next((r for r in csv.DictReader(f) if r["data_version"] == version), None)


def run(processed=layers.PROCESSED, versions=layers.DATA_VERSIONS, approvals=APPROVED):
    """Compare the gold table on disk with the last trusted version. Returns a result dict."""
    version = data_version.sha256(processed)[:12]
    limits = contracts.load("processed")["change_limits"]
    line = trusted_line(version, versions)
    if line is None:
        return {"version": version, "trusted": None, "findings": [], "blocked": False, "approval": None}
    findings = compare(stats(pd.read_csv(processed)), line_stats(line), limits)
    approval = approved(version, approvals)
    blocked = any(f["level"] == "block" for f in findings) and approval is None
    return {"version": version, "trusted": line["data_version"], "findings": findings,
            "blocked": blocked, "approval": approval}


def markdown(result):
    lines = ["## Gold table against the last trusted version", ""]
    if result["trusted"] is None:
        return "\n".join(lines + [f"Data version {result['version']} is the first one: nothing to compare with."]) + "\n"
    changed = [f for f in result["findings"] if f["change"] not in ("+0", "+0.0%", "+0.00%")]
    lines.append(f"New data version **{result['version']}** against the last trusted version **{result['trusted']}**.")
    lines.append("")
    if not changed:
        return "\n".join(lines + ["No change in newest year, rows or mean yield for any crop."]) + "\n"
    lines += ["| Crop | Measure | Before | Now | Change | Result |", "|---|---|---|---|---|---|"]
    mark = {"ok": "ok", "flag": "FLAG - check", "block": "BLOCK"}
    lines += [f"| {f['crop']} | {f['measure']} | {f['before']} | {f['now']} | {f['change']} | {mark[f['level']]} |"
              for f in changed]
    lines.append("")
    if result["approval"]:
        a = result["approval"]
        lines.append(f"Approved by {a['approved_by']} on {a['date']}: {a['reason']} (data/APPROVED_CHANGES.csv).")
    elif result["blocked"]:
        lines.append("**Blocked:** this change is larger than a normal update. Check the books and rows behind it. "
                     "If it is right, add this data version to data/APPROVED_CHANGES.csv (who, date, why) in this "
                     "pull request; CI then passes.")
    elif any(f["level"] == "flag" for f in changed):
        lines.append("Flagged changes are allowed, but check them before merging.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check the gold table against the last trusted version")
    ap.add_argument("--report", help="markdown file to append the comparison to (e.g. the pull request text)")
    ap.add_argument("--warn-only", action="store_true", help="report, but never exit with an error")
    args = ap.parse_args(argv)
    result = run()
    text = markdown(result)
    print(text)
    if args.report:
        with open(args.report, "a") as f:
            f.write("\n" + text)
    return 1 if result["blocked"] and not args.warn_only else 0


if __name__ == "__main__":
    sys.exit(main())
