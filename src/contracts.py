"""Data contracts: what every table must look like, and the check that it does.

Each table has a contract in contracts/<layer>/<name>.yaml (see contracts/README.md): its purpose,
owner, refresh, columns with types and allowed values or ranges, unique key and references to
other tables. This module loads them and checks a table against its contract.

Every problem names the rule, the column, how many rows break it and which rows (their index), so
a later step can set exactly those rows aside instead of dropping or fixing them silently.

Commands:
  python -m src.contracts check    check every table on this machine against its contract
  python -m src.contracts list     the contracts: layer, table, owner, refresh
"""

import argparse
import glob
import os
import re
import sys
from datetime import date

import pandas as pd
import yaml

CONTRACTS_DIR = "contracts"
LAYER_ORDER = {"bronze": 0, "silver": 1, "gold": 2}
TYPES = {"int", "float", "str", "date", "datetime", "geometry"}
COLUMN_FIELDS = {"type", "nullable", "allowed", "min", "max", "gt", "pattern", "unit", "note"}
EXAMPLES = 5


def load_all(folder=CONTRACTS_DIR):
    """Every contract, in layer order (bronze, silver, gold), as {name: contract}."""
    contracts = {}
    for path in sorted(glob.glob(os.path.join(folder, "*", "*.yaml"))):
        with open(path, encoding="utf-8") as f:
            c = yaml.safe_load(f)
        c["_file"] = path.replace(os.sep, "/")
        contracts[c["name"]] = c
    return dict(sorted(contracts.items(), key=lambda kv: (LAYER_ORDER.get(kv[1]["layer"], 9), kv[0])))


def load(name, folder=CONTRACTS_DIR):
    return load_all(folder)[name]


def lint(contract):
    """Mistakes in a contract itself (empty list = well formed)."""
    out = []
    for field in ("name", "layer", "path", "owner", "purpose", "built_by", "refresh", "privacy", "freshness", "columns"):
        if not contract.get(field):
            out.append(f"{contract.get('name', '?')}: missing '{field}'")
    if contract.get("layer") not in LAYER_ORDER:
        out.append(f"{contract.get('name')}: layer must be bronze, silver or gold")
    elif not contract.get("path", "").startswith(f"data/{contract['layer']}/"):
        out.append(f"{contract['name']}: path is not in data/{contract['layer']}/")
    cols = contract.get("columns") or {}
    for col, rule in cols.items():
        if rule.get("type") not in TYPES:
            out.append(f"{contract['name']}.{col}: unknown type {rule.get('type')!r}")
        unknown = set(rule) - COLUMN_FIELDS
        if unknown:
            out.append(f"{contract['name']}.{col}: unknown fields {sorted(unknown)}")
    for col in list(contract.get("key") or []) + list(contract.get("references") or {}) + list(contract.get("ranges_by") or {}):
        if col not in cols:
            out.append(f"{contract['name']}: '{col}' is used in key/references/ranges_by but not listed in columns")
    return out


def read_table(contract, path=None):
    """The table a contract describes, read the way the pipeline reads it."""
    path = path or contract["path"]
    if path.endswith(".xlsx"):
        return pd.read_excel(path, sheet_name=contract.get("sheet", 0))
    if path.endswith(".gpkg"):
        import geopandas as gpd
        return gpd.read_file(path)
    if "*" in path:
        files = sorted(glob.glob(path))
        frames = [pd.read_csv(f, dtype={"pdf_page": str, "production_as_printed_000": str}).assign(_file=f)
                  for f in files]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(contract["columns"]))
    return pd.read_csv(path)


def _limit(value):
    return date.today().year + 1 if value == "next_year" else value


def _type_bad(s, kind):
    """Rows whose (non-empty) value is not of the contract's type."""
    v = s.dropna()
    if kind == "int":
        num = pd.to_numeric(v, errors="coerce")
        return v.index[num.isna() | (num % 1 != 0)]
    if kind == "float":
        return v.index[pd.to_numeric(v, errors="coerce").isna()]
    if kind == "str":
        return v.index[~v.map(lambda x: isinstance(x, str) or (not isinstance(x, bool) and isinstance(x, (int, float))))]
    if kind in ("date", "datetime"):
        return v.index[pd.to_datetime(v.astype(str), errors="coerce", utc=True, format="mixed").isna()]
    return v.index[[]]


def _problem(out, rule, column, rows, message, df):
    rows = list(rows)
    if rows:
        shown = df.loc[rows[:EXAMPLES], [column]].to_dict("records") if column in df.columns else []
        out.append({"rule": rule, "column": column, "count": len(rows), "rows": rows,
                    "message": message, "examples": shown})


def check(df, contract, reference_tables=None):
    """Problems of one table (empty list = it meets its contract).

    reference_tables: {path: DataFrame} for the tables named in `references` (read from disk if missing)."""
    out, cols = [], contract["columns"]
    missing = [c for c in cols if c not in df.columns]
    extra = [c for c in df.columns if c not in cols and c != "_file"]
    if missing:
        out.append({"rule": "columns", "column": ", ".join(missing), "count": len(missing), "rows": [],
                    "message": f"missing columns: {missing}", "examples": []})
    if extra:
        out.append({"rule": "columns", "column": ", ".join(extra), "count": len(extra), "rows": [],
                    "message": f"columns not in the contract: {extra}", "examples": []})
    for col, rule in cols.items():
        if col not in df.columns:
            continue
        s = df[col]
        if not rule.get("nullable", False):
            _problem(out, "not_null", col, s.index[s.isna()], f"{col} is empty", df)
        _problem(out, "type", col, _type_bad(s, rule["type"]), f"{col} is not {rule['type']}", df)
        v = s.dropna()
        if "allowed" in rule:
            _problem(out, "allowed", col, v.index[~v.isin(rule["allowed"])], f"{col} not one of {rule['allowed']}", df)
        if "pattern" in rule:
            rx = re.compile(rule["pattern"])
            _problem(out, "pattern", col, v.index[~v.astype(str).map(lambda x: bool(rx.search(x)))],
                     f"{col} does not match {rule['pattern']}", df)
        num = pd.to_numeric(v, errors="coerce") if any(k in rule for k in ("min", "max", "gt")) else None
        if "min" in rule:
            _problem(out, "min", col, num.index[num < _limit(rule["min"])], f"{col} below {rule['min']}", df)
        if "max" in rule:
            _problem(out, "max", col, num.index[num > _limit(rule["max"])], f"{col} above {rule['max']}", df)
        if "gt" in rule:
            _problem(out, "gt", col, num.index[num <= rule["gt"]], f"{col} not greater than {rule['gt']}", df)
    for col, spec in (contract.get("ranges_by") or {}).items():
        if col in df.columns and spec["by"] in df.columns:
            for group, (lo, hi) in spec["ranges"].items():
                g = df[(df[spec["by"]] == group) & df[col].notna()]
                _problem(out, "range_by", col, g.index[(g[col] < lo) | (g[col] > hi)],
                         f"{col} outside [{lo}, {hi}] for {spec['by']} = {group}", df)
    key = contract.get("key") or []
    if key and all(k in df.columns for k in key):
        _problem(out, "unique_key", key[0], df.index[df.duplicated(key, keep=False)],
                 f"two or more rows share the key {key}", df)
    for col, ref_path in (contract.get("references") or {}).items():
        if col not in df.columns:
            continue
        ref = (reference_tables or {}).get(ref_path)
        if ref is None:
            ref = pd.read_csv(ref_path) if os.path.exists(ref_path) else None
        if ref is None:
            out.append({"rule": "references", "column": col, "count": 0, "rows": [],
                        "message": f"{ref_path} not found: {col} could not be checked", "examples": []})
            continue
        v = df[col].dropna()
        _problem(out, "references", col, v.index[~v.isin(set(ref[col]))], f"{col} not found in {ref_path}", df)
    return out


def check_file(contract):
    """Problems of the table on disk; None if the table is not on this machine."""
    if not (glob.glob(contract["path"]) if "*" in contract["path"] else os.path.exists(contract["path"])):
        return None
    return check(read_table(contract), contract)


def report(name, problems):
    if problems is None:
        return f"  -    {name}: not on this machine (skipped)"
    if not problems:
        return f"  OK   {name}"
    lines = [f"  FAIL {name}"]
    for p in problems:
        lines.append(f"         {p['rule']}: {p['message']} ({p['count']} rows)"
                     + (f" e.g. {p['examples'][:3]}" if p["examples"] else ""))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Data contracts: check every table against its contract")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="check every table on this machine")
    sub.add_parser("list", help="list the contracts")
    args = ap.parse_args(argv)
    contracts = load_all()
    if args.command == "list":
        for name, c in contracts.items():
            print(f"{c['layer']:6s} {name:20s} owner: {c['owner']:12s} refresh: {c['refresh']}")
        return 0
    failed = 0
    for layer in LAYER_ORDER:
        print(layer)
        for name, c in contracts.items():
            if c["layer"] != layer:
                continue
            problems = lint(c) and [{"rule": "contract", "message": m, "count": 0, "examples": []} for m in lint(c)]
            problems = problems or check_file(c)
            failed += bool(problems)
            print(report(name, problems))
    print("All tables meet their contracts." if not failed else f"{failed} table(s) break their contract.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
