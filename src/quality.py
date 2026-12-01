"""Quality gates and quarantine: data moves to the next layer only if it meets its contract.

A gate checks a table against its contract (contracts/, src/contracts.py) where data moves
between layers. Two kinds of problem, two reactions:

  the whole table is wrong   missing or extra columns, or two rows with the same key: the gate
                             STOPS the pipeline (GateFailed). Nothing is written, and no one has
                             to guess which of two rows is right.
  single rows are wrong      an empty required value, a value of the wrong type, outside its
                             allowed values or range, or a district that does not exist: where
                             the gate allows it, those rows are QUARANTINED - written to
                             data/quarantine/<table>.csv with the rule they broke - and the rest
                             carries on. Elsewhere the gate stops on them too.

Quarantined rows are never put back automatically. A row comes back only when its source is
fixed (a corrected book, reader or workbook, through a reviewed pull request) and the pipeline
is run again, which rebuilds the quarantine file from scratch.

Books that fail their checks when the monthly workflow reads them are recorded in
data/quarantine/books.csv (one line per book, kept across runs).

Gates in the pipeline:
  bronze -> silver   book readers: every district must add up to the printed totals (read_books)
                     yield rows: src/validate_yields.py E1-E9 stop the pipeline
                     yield_labels meets its contract (build_yield_labels)            - stops
  silver -> silver   yield_labels, climate_features, soil_features meet their contracts
                     before they are joined, and master afterwards (build_master)    - stops
  silver -> gold     master rows that break the gold contract are quarantined, then gold
                     must meet its contract completely (prepare_data)                - quarantine, then stops

Commands:
  python -m src.quality report [--report FILE]   what is in quarantine (FILE: append as markdown)
"""

import argparse
import csv
import os
import sys
from datetime import datetime, timezone

import pandas as pd

from src import contracts, layers

TABLE_RULES = {"columns", "unique_key"}  # these mean the table as a whole is wrong
REASON_COLUMNS = ["quarantine_rule", "quarantine_reason"]
BOOK_FIELDS = ["date_utc", "source", "book", "sha256", "reason", "excel"]


class GateFailed(Exception):
    """A table does not meet its contract; the pipeline stops."""


def _contract(name_or_contract):
    return contracts.load(name_or_contract) if isinstance(name_or_contract, str) else name_or_contract


def gate(df, contract, quarantine=False, reference_tables=None):
    """Check df against its contract. Returns (clean, rejected).

    quarantine=False: any problem stops the pipeline (GateFailed).
    quarantine=True: table-wide problems still stop it; rows that break a row rule go to
    `rejected` with the rules and reasons, and `clean` is the rest."""
    c = _contract(contract)
    problems = contracts.check(df, c, reference_tables)
    stop = [p for p in problems if p["rule"] in TABLE_RULES or not p["rows"]]
    if stop or (problems and not quarantine):
        raise GateFailed(f"{c['name']} does not meet its contract ({c['_file']}):\n"
                         + contracts.report(c["name"], problems))
    reasons = {}
    for p in problems:
        for i in p["rows"]:
            reasons.setdefault(i, []).append((p["rule"], p["message"]))
    bad = df.index.isin(list(reasons))
    rejected = df[bad].copy()
    rejected["quarantine_rule"] = [", ".join(r for r, _ in reasons[i]) for i in rejected.index]
    rejected["quarantine_reason"] = ["; ".join(m for _, m in reasons[i]) for i in rejected.index]
    return df[~bad].copy(), rejected


def write_quarantine(rejected, name, folder=layers.QUARANTINE_DIR):
    """Write the rows set aside from one table (replacing the last run's file, so re-running gives
    the same file). An empty result still writes the header: 'nothing in quarantine' is visible."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}.csv")
    cols = REASON_COLUMNS + [c for c in rejected.columns if c not in REASON_COLUMNS]
    rejected[cols].to_csv(path, index=False)
    return path


def record_book(source, book_path, reason, excel="", path=layers.QUARANTINE_BOOKS, now=None):
    """Add a rejected book to the book quarantine, unless the same book (same SHA-256) is already
    there for the same reason. Returns True if a line was added."""
    sha = layers.sha256_file(book_path) if os.path.exists(book_path) else ""
    book = os.path.basename(book_path)
    rows = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    if any(r["sha256"] == sha and r["book"] == book and r["reason"] == reason for r in rows):
        return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=BOOK_FIELDS)
        if new:
            w.writeheader()
        w.writerow({"date_utc": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
                    "source": source, "book": book, "sha256": sha, "reason": reason, "excel": excel})
    return True


def summary(folder=layers.QUARANTINE_DIR):
    """Markdown: what is in quarantine, per file and rule."""
    lines = ["## Quarantine", ""]
    files = sorted(f for f in os.listdir(folder) if f.endswith(".csv")) if os.path.isdir(folder) else []
    if not files:
        return "\n".join(lines + ["Nothing in quarantine."]) + "\n"
    lines += ["| File | Rows | By rule |", "|---|---|---|"]
    for f in files:
        df = pd.read_csv(os.path.join(folder, f))
        col = "quarantine_rule" if "quarantine_rule" in df else "reason"
        by = df[col].value_counts().to_dict() if len(df) else {}
        lines.append(f"| data/quarantine/{f} | {len(df)} | "
                     + (", ".join(f"{k}: {v}" for k, v in by.items()) or "-") + " |")
    lines += ["", "Quarantined rows are not used. They come back only when their source is fixed through a "
                  "reviewed pull request and the pipeline is run again."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Quality gates: show what is in quarantine")
    sub = ap.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("report", help="what is in quarantine")
    rep.add_argument("--report", help="markdown file to append the summary to (e.g. the pull request text)")
    args = ap.parse_args(argv)
    text = summary()
    print(text)
    if args.report:
        with open(args.report, "a") as f:
            f.write("\n" + text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
