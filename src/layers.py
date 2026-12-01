"""Medallion layers: where every data file lives, and the bronze rules.

  data/bronze/  data exactly as it came from its source. Append-only: a file is added once
                and never edited. data/bronze/INGEST_LOG.csv records each file (source, URL,
                SHA-256, size, fetch time); the yield books are recorded in data/bronze/manifest.csv.
  data/silver/  cleaned, standardised and validated tables built from bronze.
  data/gold/    the model-ready table (processed.csv) that training, drift checks and tests read.

Every script takes its paths from here, so a layer can only be changed in one place.

Commands:
  python -m src.layers check     every bronze file still matches the SHA-256 recorded for it
  python -m src.layers adopt     record bronze files that were on disk before logging began
                                 (their fetch time is unknown and left empty)
  python -m src.layers migrate   move files from the old layout (data/raw, data/interim,
                                 data/sources, data/processed.csv) to bronze/silver/gold
"""

import argparse
import csv
import hashlib
import os
import shutil
import sys
from datetime import datetime, timezone

DATA = "data"
BRONZE = os.path.join(DATA, "bronze")
SILVER = os.path.join(DATA, "silver")
GOLD = os.path.join(DATA, "gold")

# ---------- bronze: as received, never edited ----------
INGEST_LOG = os.path.join(BRONZE, "INGEST_LOG.csv")
MANIFEST = os.path.join(BRONZE, "manifest.csv")              # yield books found on the source pages
BOOKS_DIR = os.path.join(BRONZE, "books")                    # downloaded PDFs: books/<source>/<file>.pdf
YIELD_WORKBOOK = os.path.join(BRONZE, "Pakistan_Master_Yield_1981-2025.xlsx")
NASA_POWER_DIR = os.path.join(BRONZE, "nasa_power")
CHIRPS_DIR = os.path.join(BRONZE, "chirps")
SOILGRIDS_DIR = os.path.join(BRONZE, "soilgrids")
HDX_DIR = os.path.join(BRONZE, "hdx", "pak_admin_boundaries")

# ---------- silver: cleaned and validated ----------
NEW_YIELDS_DIR = os.path.join(SILVER, "new_yields")         # rows of new books that passed every check
YIELD_LABELS = os.path.join(SILVER, "yield_labels.csv")
DISTRICT_NAMES = os.path.join(SILVER, "district_name_table.csv")
DISTRICT_ALIASES = os.path.join(SILVER, "district_aliases.csv")
DISTRICT_POINTS = os.path.join(SILVER, "district_points.csv")
DISTRICTS_GPKG = os.path.join(SILVER, "districts.gpkg")
POWER_DAILY = os.path.join(SILVER, "power_daily.csv")
CHIRPS_MONTHLY = os.path.join(SILVER, "chirps_monthly.csv")
CLIMATE_FEATURES = os.path.join(SILVER, "climate_features.csv")
SOIL_FEATURES = os.path.join(SILVER, "soil_features.csv")
MASTER = os.path.join(SILVER, "master.csv")                  # labels + climate + soil, one row per district x crop x year

# ---------- gold: ready for the model ----------
PROCESSED = os.path.join(GOLD, "processed.csv")
PROCESSED_SAMPLE = os.path.join(GOLD, "processed_sample.csv")

# ---------- about the data, not a layer ----------
DATA_VERSIONS = os.path.join(DATA, "DATA_VERSIONS.csv")
QUARANTINE_DIR = os.path.join(DATA, "quarantine")            # rows and books set aside by the quality gates
QUARANTINE_BOOKS = os.path.join(QUARANTINE_DIR, "books.csv")

# old path -> new path (for `migrate`)
OLD_LAYOUT = {
    "data/raw/Pakistan_Master_Yield_1981-2025.xlsx": YIELD_WORKBOOK,
    "data/sources/manifest.csv": MANIFEST,
    "data/raw/nasa_power": NASA_POWER_DIR,
    "data/raw/chirps": CHIRPS_DIR,
    "data/raw/soilgrids": SOILGRIDS_DIR,
    "data/raw/hdx": os.path.join(BRONZE, "hdx"),
    "data/sources/new_yields": NEW_YIELDS_DIR,
    "data/raw/yield_labels.csv": YIELD_LABELS,
    "data/raw/district_name_table.csv": DISTRICT_NAMES,
    "data/raw/district_aliases.csv": DISTRICT_ALIASES,
    "data/interim/district_points.csv": DISTRICT_POINTS,
    "data/interim/districts.gpkg": DISTRICTS_GPKG,
    "data/interim/power_daily.csv": POWER_DAILY,
    "data/interim/chirps_monthly.csv": CHIRPS_MONTHLY,
    "data/interim/climate_features.csv": CLIMATE_FEATURES,
    "data/interim/soil_features.csv": SOIL_FEATURES,
    "data/raw/master.csv": MASTER,
    "data/processed.csv": PROCESSED,
    "data/processed_sample.csv": PROCESSED_SAMPLE,
}

LOG_FIELDS = ["path", "source", "url", "sha256", "bytes", "fetched_at_utc", "note"]


class BronzeChanged(Exception):
    """A bronze file differs from what was recorded when it arrived."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _key(path):
    return os.path.relpath(path).replace(os.sep, "/")


def read_log(log=INGEST_LOG):
    if not os.path.exists(log):
        return []
    with open(log, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _append(row, log):
    os.makedirs(os.path.dirname(log), exist_ok=True)
    new = not os.path.exists(log)
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def record_bronze(path, source, url="", note="", log=INGEST_LOG, fetched_at=None):
    """Record a file that has just arrived in bronze. Recording the same file again does
    nothing; a file whose content differs from its record raises BronzeChanged (bronze
    files are never edited: a new download gets a new file name)."""
    digest = sha256_file(path)
    old = next((r for r in read_log(log) if r["path"] == _key(path)), None)
    if old:
        if old["sha256"] != digest:
            raise BronzeChanged(f"{_key(path)} differs from its record in {log}: bronze files are never edited")
        return old
    row = {"path": _key(path), "source": source, "url": url, "sha256": digest, "bytes": os.path.getsize(path),
           "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds") if fetched_at is None
           else fetched_at, "note": note}
    _append(row, log)
    return row


def bronze_files(root=BRONZE, logs=(INGEST_LOG, MANIFEST)):
    """Every data file under bronze, except the logs themselves."""
    skip = {_key(p) for p in logs}
    out = []
    for folder, _, files in os.walk(root):
        for name in files:
            p = _key(os.path.join(folder, name))
            if p not in skip and not name.startswith("."):
                out.append(p)
    return sorted(out)


def _book_path(row, books_dir=BOOKS_DIR):
    from src.dataops.sources import _name
    return os.path.join(books_dir, row["source"], _name(row["url"]))


def check(log=INGEST_LOG, manifest=MANIFEST, books_dir=BOOKS_DIR):
    """Problems found in bronze (empty list = every recorded file is unchanged).
    Recorded files that are not on this machine (large downloads are not in git) are skipped."""
    problems = []
    for r in read_log(log):
        if os.path.exists(r["path"]) and sha256_file(r["path"]) != r["sha256"]:
            problems.append(f"{r['path']}: changed since it was recorded on {r['fetched_at_utc'] or 'an unknown date'}")
    if os.path.exists(manifest):
        with open(manifest, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                p = _book_path(r, books_dir)
                if r.get("sha256") and os.path.exists(p) and sha256_file(p) != r["sha256"]:
                    problems.append(f"{_key(p)}: differs from the SHA-256 in {manifest}")
    return problems


def unrecorded(log=INGEST_LOG, root=BRONZE, manifest=MANIFEST, books_dir=BOOKS_DIR):
    """Bronze files on disk with no SHA-256 on record: in neither the ingest log nor the book
    manifest (a book listed as 'known' without a SHA-256 counts as unrecorded)."""
    known = {r["path"] for r in read_log(log)}
    if os.path.exists(manifest):
        with open(manifest, newline="", encoding="utf-8") as f:
            known |= {_key(_book_path(r, books_dir)) for r in csv.DictReader(f) if r.get("sha256")}
    return [p for p in bronze_files(root, (log, manifest)) if p not in known]


def adopt(log=INGEST_LOG, root=BRONZE):
    """Record bronze files that were downloaded before logging began. Their fetch time is not
    known, so it is left empty rather than guessed."""
    rows = []
    for p in unrecorded(log, root):
        parts = os.path.relpath(p, root).replace(os.sep, "/").split("/")
        if parts[0] == "books" and len(parts) > 2:
            parts = parts[1:]  # books/<source>/<file>.pdf
        source = parts[0] if len(parts) > 1 else "unknown"  # the folder under bronze: nasa_power, mnfsr, ...
        rows.append(record_bronze(p, source, note="on disk before logging began; fetch time unknown",
                                  log=log, fetched_at=""))
    return rows


def migrate(layout=OLD_LAYOUT):
    """Move files and folders from the old layout to their layer. Returns (moved, already_there)."""
    moved, skipped = [], []
    for old, new in layout.items():
        if not os.path.exists(old):
            continue
        if os.path.exists(new):
            skipped.append(f"{old} (already at {new})")
            continue
        os.makedirs(os.path.dirname(new), exist_ok=True)
        shutil.move(old, new)
        moved.append(f"{old} -> {new}")
    for folder in ("data/raw", "data/interim", "data/sources"):
        if os.path.isdir(folder) and not any(f for _, _, fs in os.walk(folder) for f in fs if f != ".DS_Store"):
            shutil.rmtree(folder)
    return moved, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description="Medallion layers: bronze checks and the move to the new layout")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="every bronze file still matches its recorded SHA-256")
    sub.add_parser("adopt", help="record bronze files that were on disk before logging began")
    sub.add_parser("migrate", help="move files from data/raw, data/interim, data/sources to the layers")
    args = ap.parse_args(argv)
    if args.command == "check":
        problems = check()
        for p in problems:
            print(f"CHANGED  {p}")
        for p in unrecorded():
            print(f"NOT RECORDED  {p}  (run: python -m src.layers adopt)")
        print("Bronze OK: no recorded file has changed." if not problems else f"{len(problems)} bronze file(s) changed.")
        return 1 if problems else 0
    if args.command == "adopt":
        rows = adopt()
        print(f"Recorded {len(rows)} file(s) in {INGEST_LOG}.")
        return 0
    moved, skipped = migrate()
    for m in moved:
        print(f"moved   {m}")
    for s in skipped:
        print(f"skipped {s}")
    print(f"{len(moved)} moved, {len(skipped)} skipped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
