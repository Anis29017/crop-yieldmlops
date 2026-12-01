"""Tests for the medallion layers (src/layers.py): the layout, and bronze being append-only."""

import csv
import os
from datetime import date, datetime, timezone

import pandas as pd
import pytest

from src import layers, update_climate
from src.dataops import read_books


def test_every_path_is_in_its_layer():
    bronze = [layers.INGEST_LOG, layers.MANIFEST, layers.BOOKS_DIR, layers.YIELD_WORKBOOK, layers.NASA_POWER_DIR,
              layers.CHIRPS_DIR, layers.SOILGRIDS_DIR, layers.HDX_DIR]
    silver = [layers.NEW_YIELDS_DIR, layers.YIELD_LABELS, layers.DISTRICT_NAMES, layers.DISTRICT_ALIASES,
              layers.DISTRICT_POINTS, layers.DISTRICTS_GPKG, layers.POWER_DAILY, layers.CHIRPS_MONTHLY,
              layers.CLIMATE_FEATURES, layers.SOIL_FEATURES, layers.MASTER]
    gold = [layers.PROCESSED, layers.PROCESSED_SAMPLE]
    for paths, root in ((bronze, layers.BRONZE), (silver, layers.SILVER), (gold, layers.GOLD)):
        assert all(p.startswith(root + os.sep) for p in paths)


def test_the_repo_uses_the_layer_layout():
    assert not any(os.path.exists(old) for old in ("data/raw", "data/interim", "data/sources")), \
        "old layout found: run python -m src.layers migrate"
    for p in (layers.YIELD_WORKBOOK, layers.MANIFEST, layers.CLIMATE_FEATURES, layers.PROCESSED):
        assert os.path.exists(p)


def test_the_committed_workbook_matches_its_bronze_record():
    rows = {r["path"]: r for r in layers.read_log()}
    assert rows["data/bronze/Pakistan_Master_Yield_1981-2025.xlsx"]["sha256"] == layers.sha256_file(layers.YIELD_WORKBOOK)
    assert layers.check() == []


def test_recording_is_append_only(tmp_path):
    log, f = str(tmp_path / "log.csv"), tmp_path / "a.csv"
    f.write_text("x\n1\n")
    first = layers.record_bronze(str(f), "test", "https://example.org/a", log=log)
    again = layers.record_bronze(str(f), "test", "https://example.org/a", log=log)
    assert first["sha256"] == again["sha256"] and len(layers.read_log(log)) == 1
    f.write_text("x\n2\n")  # someone edits a bronze file
    with pytest.raises(layers.BronzeChanged):
        layers.record_bronze(str(f), "test", log=log)
    assert len(layers.read_log(log)) == 1


def test_check_finds_an_edited_file_and_an_edited_book(tmp_path):
    log, f = str(tmp_path / "log.csv"), tmp_path / "a.csv"
    f.write_text("x\n1\n")
    layers.record_bronze(str(f), "test", log=log)
    books = tmp_path / "books"
    (books / "punjab_crs").mkdir(parents=True)
    pdf = books / "punjab_crs" / "kharif.pdf"
    pdf.write_bytes(b"%PDF-1.4 original")
    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="") as m:
        w = csv.DictWriter(m, fieldnames=["source", "url", "sha256"])
        w.writeheader()
        w.writerow({"source": "punjab_crs", "url": "https://example.org/kharif.pdf", "sha256": layers.sha256_file(pdf)})
    assert layers.check(log, str(manifest), str(books)) == []
    f.write_text("x\n2\n")
    pdf.write_bytes(b"%PDF-1.4 changed")
    problems = layers.check(log, str(manifest), str(books))
    assert len(problems) == 2 and "changed since it was recorded" in problems[0] and "kharif.pdf" in problems[1]


def test_adopt_records_old_downloads_without_a_fetch_time(tmp_path):
    root, log = tmp_path / "bronze", str(tmp_path / "bronze" / "INGEST_LOG.csv")
    (root / "nasa_power").mkdir(parents=True)
    (root / "nasa_power" / "PB_LAHORE.csv").write_text("date,T2M_MAX\n2020-01-01,18.2\n")
    (root / "books" / "punjab_crs").mkdir(parents=True)
    (root / "books" / "punjab_crs" / "Final Kharif Estimates 2024-25.pdf").write_bytes(b"%PDF-1.4 book")
    rows = layers.adopt(log, str(root))
    assert [r["source"] for r in rows] == ["punjab_crs", "nasa_power"]
    assert all(r["fetched_at_utc"] == "" and "unknown" in r["note"] for r in rows)
    assert layers.adopt(log, str(root)) == []  # nothing left to adopt


def test_migrate_moves_the_old_layout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("data/raw/nasa_power")
    os.makedirs("data/interim")
    open("data/raw/nasa_power/PB_LAHORE.csv", "w").write("x\n")
    open("data/interim/climate_features.csv", "w").write("x\n")
    open("data/processed.csv", "w").write("x\n")
    moved, skipped = layers.migrate()
    assert len(moved) == 3 and skipped == []
    assert os.path.exists(os.path.join(layers.NASA_POWER_DIR, "PB_LAHORE.csv"))
    assert os.path.exists(layers.CLIMATE_FEATURES) and os.path.exists(layers.PROCESSED)
    assert not os.path.exists("data/raw") and not os.path.exists("data/interim")


def test_reading_books_writes_nothing_into_bronze(tmp_path):
    books, run = tmp_path / "books", tmp_path / "run"
    (books / "mnfsr").mkdir(parents=True)
    (books / "mnfsr" / "broken.pdf").write_bytes(b"not a pdf")
    read_books.main([str(books), "--run-dir", str(run)])
    assert sorted(p.name for p in books.rglob("*") if p.is_file()) == ["broken.pdf"]
    assert (run / "reading.md").exists()


def test_climate_updates_keep_each_download_in_a_new_bronze_file(tmp_path, monkeypatch):
    power = pd.read_csv(layers.CLIMATE_FEATURES).head(3)  # real rows; only the file handling is tested
    monkeypatch.chdir(tmp_path)  # layer paths are relative: the log and files go under tmp_path
    t1, t2 = datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc), datetime(2027, 1, 1, 3, 0, tzinfo=timezone.utc)
    update_climate.save_power(power, date(2026, 10, 1), date(2026, 11, 30), now=t1)
    update_climate.save_power(power, date(2026, 10, 1), date(2026, 11, 30), now=t2)
    assert len(os.listdir(layers.NASA_POWER_DIR)) == 2
    assert [r["source"] for r in layers.read_log()] == ["nasa_power", "nasa_power"]
