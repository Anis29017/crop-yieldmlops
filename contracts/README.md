# Data contracts

One contract per table, in the folder of its medallion layer (see `src/layers.py`). A contract
says what the table is for, who owns it, how often it changes, and the rules its data must meet:
columns and types, which values may be empty, allowed values and ranges, the unique key, and
which other table its districts must exist in.

`python -m src.contracts check` checks every table that is on this machine against its contract
(`src/contracts.py`); `tests/test_contracts.py` does the same in CI. Fields:

| Field | Meaning |
|---|---|
| `name`, `layer`, `path` | the table and where it lives |
| `owner` | who answers for the table |
| `purpose` | what it is used for |
| `built_by` | the code that writes it |
| `refresh` | how often it changes |
| `privacy` | the kind of data it holds |
| `freshness` | how up to date it must be (set in Phase 6) |
| `key` | columns that identify one row; no two rows may share them |
| `references` | a column whose values must exist in another table |
| `columns` | each column: `type` (int, float, str, date, datetime), `nullable` (default false), `allowed`, `min`, `max`, `gt` (greater than), `pattern`, `unit`, `note` |
| `ranges_by` | a range that depends on another column (yield per crop) |
| `change_limits` | (gold only) how much the table may change against the last trusted version before it is flagged or blocked (`src/compare_gold.py`) |
| `also_checked_by` | rules enforced elsewhere in the code |
