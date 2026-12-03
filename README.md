# District-Level Crop Yield Prediction for Pakistan Under Climate-Driven Data Drift

## Pitch
Crop yield models for Pakistan are trained once and assume the future climate resembles the past. Floods and
heatwaves (2010, 2022) break that assumption, so static models degrade exactly when accuracy matters most.
We predict district-level yield (t/ha) for wheat, cotton, rice and sugarcane, and run it as a service that
collects each new year of official data itself, checks it, notices climate drift, retrains, and releases new
versions safely.

## Architecture

```mermaid
flowchart LR
    S[Official yield books<br/>Punjab CRS, MNFSR, Sindh BoS] -->|monthly: fetch + read + check| P[Pull request<br/>new rows + checks + drift]
    W[NASA POWER + CHIRPS] -->|monthly: new seasons| P
    P -->|a person reviews and merges| D[bronze: as received<br/>silver: cleaned, validated<br/>gold: model table]
    D -->|data version changed| RT[retrain.yml<br/>drift + retrain + fair comparison]
    RT -->|new model better| IMG[version-tagged image<br/>ghcr.io]
    C[code change, tag v*] -->|release.yml: new code + live model| IMG
    IMG -->|deploy to the idle colour, check, switch| BG[Render: blue + green]
    U[Users] --> R[Router<br/>one public address]
    R -->|all traffic| BG
    R --- A["/admin: roles + audit trail"]
```

Every stage is described below; the short version is: **data** comes in through checked, reviewed pull
requests; a **model** changes only through retraining, and only when it beats the live model on the same
years; **code** is released by tag and keeps the live model; every release goes to the idle colour first and
only then gets the traffic; and every operation on the live service is done by role and recorded.

## Live service

**https://crop-yield-router.onrender.com** (the public address; `/docs` opens the interactive API docs)

The router sends every request to the live colour (blue or green, see [Blue-green release](#blue-green-release))
and says which one answered in the `X-Deploy-Color` response header. Use only this address: the blue and green
addresses are the servers behind it, and a user who calls them directly bypasses the switch.

The services are free Render web services (region Singapore). A free service sleeps after 15 minutes without
traffic, and the first request then takes about a minute.

| Endpoint | What it returns |
|---|---|
| `GET /health` | `{"status": "ok"}` (used by Render, the Docker healthcheck and every release check) |
| `POST /predict` | Predicted yield (t/ha) for one district, crop and year |
| `POST /explain` | The same forecast, and how much each input moved it up or down (%) |
| `GET /stats` | Request count, average / p95 / max latency per endpoint, model prediction time |
| `GET /version` | The image tag, the model, its scores, its training years, and the data version and code it was trained on |
| `GET /docs` | Interactive docs with a real example filled in (`/` redirects here) |
| `GET /admin` | The operations page: sign in, see the deployment, act by role ([RBAC](#roles-and-the-operations-page-rbac)) |
| `GET /router/status` | Which colour is live, and the address of each colour |

The earlier single-service deployment from Milestone 2, **https://crop-yield-api-hy6r.onrender.com**, still runs:
Render rebuilds it from `main` after CI passes. It is the plain deployment (one service, model trained in its
own build); the router address above is the blue-green service and the one to use.

### cURL examples

```bash
URL=https://crop-yield-router.onrender.com

curl -i $URL/health            # X-Deploy-Color: blue or green

curl -X POST $URL/predict -H "Content-Type: application/json" -d '{
  "district": "Faisalabad", "province": "Punjab", "crop": "wheat", "year": 2025,
  "season_tmax_mean": 29.57, "season_rain_mm": 63.93, "heat_days_40c": 22, "rain_anomaly": -19.59,
  "soil_ph": 8.02, "soil_oc": 7.18, "soil_clay": 20.99, "soil_sand": 34.26, "soil_nitrogen": 0.73,
  "prev_yield": 3.764, "prev2_yield": 3.659, "prev3_yield": 3.276}'

curl -X POST $URL/explain -H "Content-Type: application/json" -d '{ ...same body as /predict... }'

curl $URL/stats
curl $URL/version
```

Expected: `{"status":"ok"}`, a `predicted_yield_t_ha` of about 3.65 (3.647 from the Milestone 2 model, 3.655 from
the retrained one), `/stats` counting the requests, and `/version` showing the image tag and model. On Windows use
`curl.exe`; in cmd, write the JSON on one line with `\"` inside, or use the `/docs` page, where **Execute** sends
the Faisalabad example as it is.

### Reading `/explain`

`/explain` takes the same body as `/predict` and returns the forecast with each input's effect on it, computed
from the model's own per-feature contributions (TreeSHAP: LightGBM `pred_contrib`, XGBoost `pred_contribs`;
`src/explain.py`). For Faisalabad wheat 2025 (Milestone 2 model):

- `recent_average_t_ha` 3.566: the mean of the last three yields, the starting point of every forecast;
- `baseline_t_ha` 3.649: the forecast before any input is looked at (the recent average times the model's
  average change);
- `effects`: one per input, largest first, e.g. `prev3_yield` -2.74% (down), `trend_ratio` +0.70% (up). The
  one-hot parts of crop and province are added back into `crop` and `province`;
- `predicted_yield_t_ha` 3.647 = `baseline_t_ha` x (1 + effect/100) for every input.

The effects multiply because the model predicts the logarithm of the change from the recent average. A model
without per-feature contributions (Random Forest) answers `/explain` with 501; `/predict` still works.

## Run with Docker (one command)

```bash
docker build -t crop-yield:v1 . && docker run -p 8000:8000 crop-yield:v1
```

Then open http://localhost:8000/docs. The model is not in the repository: the image trains it during the build
from the real data files in `data/` (about 4 minutes). Docker reports the container `(healthy)` once `/health`
answers (`docker ps`).

The image uses **Python 3.12** (`python:3.12-slim`), not 3.11: `xgboost==3.4.1` in `requirements.txt` needs 3.12,
and CI uses the same version.

There are two Dockerfiles: `Dockerfile` trains the model during the build (used by CI, the M2 service, and a
release before blue-green existed); `Dockerfile.pretrained` copies in a model that is already trained (used by
retraining, to ship the model it promoted, and by a release, to keep the live model).

## Blue-green release

**Same server or different servers?** Different. Blue, green and the router are three separate Render web
services, each on its own instance with its own address, settings and deploys. Blue and green each run one
version-tagged image (`ghcr.io/anis29017/crop-yieldmlops:<tag>`); the router is a third service (same image,
started as the router with `APP_MODULE=src.router:app`) and the one public address. Locally,
`deploy/blue-green/` runs the same three parts as containers on one machine, for testing.

**A release** deploys the new image to the idle colour while users stay on the live one, checks it, and only
then moves all traffic in one step. The old version keeps running, so a rollback is one step too.

```
                                   +--> blue   (one image tag, e.g. v2.9)        live
users --> router (public address) -|
                                   +--> green  (another tag, e.g. retrain-3)     idle: previous version
```

Before any switch the target colour must: answer `/health`; answer a real `/predict` (Faisalabad wheat 2025)
with a sensible yield; on a release, report at `/version` the image tag just deployed; and, after the switch,
really answer through the router (`X-Deploy-Color`). If any check fails, nothing changes; if the last one fails,
the old colour is put back. (`src/blue_green.py`)

**Three ways a new version goes live** (all through `src/blue_green.py release`):

| Trigger | What is built | Workflow |
|---|---|---|
| A version tag `v*` (code change) | the new code **with the live model**, copied out of the image that is live now (`Dockerfile.pretrained`); the release checks the new image serves exactly that model (same validation score) and refuses to release if the live image cannot be found | `.github/workflows/release.yml` |
| A promoted model (retraining) | the code with the **newly promoted model**, image tag `retrain-<run>` | `.github/workflows/retrain.yml` |
| By hand: release an existing tag, roll back, or show the status | nothing is built | `release.yml` (Run workflow) |

So **code and model are released separately**: a code release never retrains or replaces the model, and the
model changes only through retraining, where it must beat the live model.

**The live colour survives restarts.** The router keeps it in memory, and after every switch it is also saved on
the router service as `ACTIVE_COLOR` (through the Render API) and the router restarts with it (free Render
services lose their files when they restart or sleep). `GET /router/status` shows it.

**Switching** needs the router's secret (`ROUTER_ADMIN_TOKEN`), held by the release workflows, or an admin on
`/admin`. Every switch is in the [audit trail](#audit-trail).

## Roles and the operations page (RBAC)

`/admin` on the router is a web page to operate the live service. Forecasts (`/predict`, `/explain`, `/docs`)
stay open; operations need a sign-in, and what a person may do depends on their role:

| Role | May |
|---|---|
| viewer | see which colour is live and what each colour runs (image, model, data version, code) |
| operator | the above, run the checks on both colours (`/health` and a real forecast), and read the audit trail |
| admin | the above, switch the live colour (also the rollback), and see the users |

Every rule is checked on the server for each request (`src/rbac.py`, `allowed()`); a button a role does not see
is also refused if called directly (403, and recorded). An admin's switch runs the same checks as a release
first, and is saved on Render like any other switch.

Users are in the router's `RBAC_USERS` setting, with passwords stored only as salted PBKDF2-SHA256 hashes
(`python -m src.rbac user NAME ROLE` makes an entry). A sign-in gives a cookie signed with `SESSION_SECRET`
(HMAC-SHA256), valid 8 hours, sent only to `/admin` pages and never passed on to blue or green; the role is looked
up again on every request, so a role change applies at once. (`src/admin.py`, `src/rbac.py`)

## Audit trail

Who did what to the live service, and when, in a record that cannot be quietly changed (`src/audit.py`):

| Recorded | From |
|---|---|
| every sign-in (also a failed one), sign-out, check, switch, and every action a role was refused | `/admin` |
| every switch through the router's token, and every refused token | the router |
| every release, rollback and status run, with who started it and how it ended | `release.yml` |

Each record has the time, who (and their role), where it came from, the action, its target, the result and the
caller's address. Records are lines of `audit/audit_log.jsonl` on the repository's own `audit-log` branch,
written through the GitHub API (one commit each, author "crop-yield audit"), so they survive restarts and anyone
with the repository can read them. Every line holds the SHA-256 of the line before it, so an edited, removed or
moved line breaks the chain: `python -m src.audit verify` checks it, and `/admin` shows "chain intact" above the
newest 15 records (operators and admins). A record that cannot be written never stops the action itself; the
page then warns that it was not recorded.

Never merge the `audit-log` branch: GitHub offers "Compare & pull request" after each new record; ignore it.

## CI and workflows (GitHub Actions)

| Workflow | When | What it does |
|---|---|---|
| `ci.yml` | every push to `main` and every pull request | **lint** (`ruff check src/ tests/`); **test** (builds the data from the real files, checks the gold table against the last trusted version, trains the model, runs `pytest`); **build** (only if both pass: builds the Docker image, waits for `(healthy)`, calls `/health`, `/predict`, `/explain`, `/stats` and `/version` in the container) |
| `fetch-sources.yml` | 1st of every month, or by hand | DataOps: new books and climate seasons, every check, the data version, the gold check, the drift check, one pull request with a report of all of it |
| `retrain.yml` | when `data/DATA_VERSIONS.csv` changes on `main` (a reviewed data update was merged), every 1 May, or by hand | drift check, retraining, the fair comparison with the live model, and on promotion the image and the blue-green release |
| `release.yml` | a version tag `v*`, or by hand | release (code + live model), rollback, status |

Every change reaches `main` through a pull request with green CI, merged by someone other than its author.

## Monitoring and latency

A middleware in `src/app.py` times every request, logs it with its latency (Render -> Logs, or `docker logs`)
and adds an `X-Latency-ms` header. `/stats` shows the request count and average latency overall and per endpoint
(with p95 and max) and the model's own prediction time. Counters reset when the app restarts.

Training also logs prediction speed to MLflow for every model run (`latency_single_row_ms`: one row, like one API
request; `latency_ms_per_1k_rows`; `fit_seconds`). Speed is reported, not used to choose the model.

| Model | One row (`latency_single_row_ms`) |
|---|---|
| LightGBM (chosen) | about 1.3 ms |
| XGBoost | about 1.1 ms |
| Random Forest | about 27 ms |
| Baselines (last year / 3-year average) | 0.03 / 0.19 ms |

Random Forest is about 20x slower than LightGBM, because it starts a pool of threads for every prediction
(`n_jobs=-1`). Times depend on the machine; the ranking does not.

**Build time: 64 minutes -> 4 minutes.** The first Render build took over an hour: XGBoost and LightGBM start one
thread per CPU they see, and on Render's shared build machine those threads fought over a small CPU share. The
Dockerfile sets `OMP_NUM_THREADS=1` (and `LOKY_MAX_CPU_COUNT=1`); one thread gives exactly the same scores on this
data, and the build now takes about 4 minutes.

## Project Focus: keeping the model current under climate-driven drift

**What it is.** Our focus is to keep the model correct as new seasons and new climate arrive, with a person
approving every data change. It has four connected parts: **DataOps** (collect and check each new year of data
automatically), **drift detection** (notice when a season's climate is unlike the years the live model learned
from, and alert us), **retraining** (rebuild the model on the new data and keep it only if it beats the live one)
and **blue-green release** (put a new version live in one checked step, with an instant way back). Around them:
roles for who may operate the service, and an audit trail of who did.

**Why it suits this project.** Yields are published once a year by three government sources (Punjab Crop
Reporting Service, MNFSR, Sindh Bureau of Statistics) as PDF books, one of them scanned. In M1 we copied them by
hand; every new year would mean doing that again. And the model already showed the problem we are built for: on
the held-out 2021-2023 years, which include the 2022 floods, the M1 model lost its edge over the 3-year average
(see below). A model that is not updated, and not watched, gets worse exactly when the climate shifts.

**What we built.**

| Part | What it does | Where |
|---|---|---|
| Layers | Medallion layout: bronze keeps every source file exactly as received (append-only, SHA-256 in `INGEST_LOG.csv` / `manifest.csv`, checked by `python -m src.layers check`), silver holds the cleaned and validated tables, gold the model table. All paths come from one module | `src/layers.py`, `data/bronze/`, `data/silver/`, `data/gold/` |
| Contracts | Every table in bronze, silver and gold has a written contract: purpose, owner, refresh, privacy, columns with types, allowed values and physical limits, unique key, and the districts it must match. `python -m src.contracts check` checks every table against its contract, and CI runs the same check on the real data | `contracts/`, `src/contracts.py` |
| Quality gates | Data moves to the next layer only if it meets its contract: a table with missing columns or duplicate keys stops the pipeline; single bad rows (e.g. a yield outside the plausible range for its crop) are set aside in `data/quarantine/` with the rule they broke instead of being dropped silently, and rejected books are recorded too. Today 19 rows are in quarantine; the gold table is unchanged | `src/quality.py`, `data/quarantine/` |
| Gold check | Before a new gold table is used it is compared, per crop, with the last trusted version (newest year, rows, mean yield). A normal yearly update (+3% rows, under 1% yield change) passes; rows growing over 5% or yield moving over 2% are flagged in the pull request; a lost year, fewer rows, rows growing over 10% or yield moving over 5% make CI fail until a person approves the change in `data/APPROVED_CHANGES.csv` | `src/compare_gold.py`, `contracts/gold/processed.yaml` |
| Collect | Monthly GitHub Actions workflow checks the three official pages, downloads only new books (checked: real PDF, fingerprint recorded) | `src/dataops/fetch.py`, `sources.py`, `.github/workflows/fetch-sources.yml`, `data/bronze/manifest.csv` |
| Read | Three readers turn each book into rows: MNFSR tables, Punjab CRS (two layouts) and the scanned Sindh book (OCR) | `src/dataops/read_mnfsr.py`, `read_punjab.py`, `read_sindh.py`, `read_books.py` |
| Check | Every book: districts must add up to the printed division / province totals (exactly, for OCR), row totals must equal their parts, every district name must be known. Every row: 9 validation rules stop the pipeline (`validate_yields.py`); 2 more warn | `src/dataops/*`, `src/validate_yields.py` |
| Approve | Rows of a book that passed every check go into a pull request with a report of all checks; nothing is used until a person merges it | `data/silver/new_yields/`, `src/build_yield_labels.py` |
| Climate | Each month the newest finished seasons are added from NASA POWER and CHIRPS (only the new months are downloaded) | `src/update_climate.py` |
| Data versions | Every change of the training data gets a version (fingerprint of `data/gold/processed.csv`), listed in `data/DATA_VERSIONS.csv`; every MLflow run and `/version` record which data and code a model was trained on | `src/data_version.py` |
| Drift | Each crop's newest season (or any `--year`) is compared with that crop's rows in the **live model's training years** (from its `best_run.json`, or `/version` of the live service), on the season's climate: mean maximum temperature, rain, days above 40 C. An input is flagged only when its shift is both large and significant (KS statistic > 0.3 and p < 0.05); a crop with any flagged input has drifted. Runs in every monthly DataOps run (result in the pull request) and before every retraining; a Discord alert is sent when drift is found | `src/drift.py` |
| Retrain | Starts when a reviewed data update is merged (`data/DATA_VERSIONS.csv` changes), every 1 May, or by hand. Moves the train / validation / test years forward with the data, trains the candidates, and **compares the best one with the live model on the same years** (the live model is copied out of the live image). Promoted only if better; then built into an image `retrain-<run>`, released through blue-green, and tagged. Discord messages for promoted or rejected | `src/retrain.py`, `.github/workflows/retrain.yml`, `Dockerfile.pretrained` |
| Release | Blue-green on three Render services: a new image goes to the idle colour, is checked, then gets all traffic; rollback is one step; a code release keeps the live model | `src/router.py`, `src/blue_green.py`, `.github/workflows/release.yml`, `deploy/blue-green/` |
| Roles | The `/admin` page: viewer, operator, admin; checked on the server | `src/admin.py`, `src/rbac.py` |
| Audit trail | Every sign-in, check, switch, refusal and release, chained so a change shows | `src/audit.py`, branch `audit-log` |

**Why drift looks only at the season's climate.** The drift check asks whether a season is unlike what the live
model learned from. Two inputs are left out on purpose: `prev_yield` rises over the decades, so it always looks
"drifted" (the model already handles that trend), and `rain_anomaly` is measured against the long-term average,
so a single season never looks average. With both included, every crop was flagged every month. On the real data
the check now flags the 2022 floods and nothing in an ordinary year (training years up to 2019):

| Season | Result |
|---|---|
| 2022, cotton / rice / sugarcane | all three inputs flagged: rain 192 -> 376 mm (cotton), 258 -> 390 (rice), 253 -> 399 (sugarcane); far fewer days above 40 C |
| 2022, wheat | only days above 40 C (7.7 -> 18.2): its season ended in April, before the floods |
| 2021, every crop | nothing flagged |
| newest: 2024 cotton / rice / sugarcane | flagged (wetter, fewer very hot days), less strongly than 2022 |
| newest: 2025 wheat | not flagged |

**Why a retrained model is compared on the same years.** Retraining moves the years forward (with data up to
2025: train up to 2019, validate 2020-2022, test 2023-2025), so the live model's own recorded score is from
different years. The live model is therefore scored again on the new validation years, and the new model must
beat that.

**Tested.**
- Real books: every Punjab book from 2020-21 on reads with all checks passing and matches our hand-checked M1
  data; the MNFSR 2022-23, 2023-24 and 2024-25 books match it outside Punjab (where M1 used the Punjab CRS
  books); the scanned Sindh book reads with 22 of 24 year columns adding up exactly (the one misread column is
  left out automatically). The checks also caught real errors printed in the books (e.g. Wazirabad rice 2024-25
  printed as 1156.7 instead of 157.8).
- Retraining on GitHub (run 3): the best new model (LightGBM, validation 0.1891) beat the live model on the same
  years (0.1960), was released as `retrain-3` through blue-green, and tagged `v2.8`.
- A code release by tag (`v2.9`) kept that model: same validation score in `/version`, `train_end` 2019.
- Blue-green on Render: releases by tag, a rollback, and switches from `/admin`, all recorded in the audit trail.
  Locally (router and both colours as plain processes), 836 forecasts through the router during a switch and a
  rollback gave 0 errors.
- 243 tests (`pytest`) pass; every test of the data, drift and retraining runs on the real data.

**Known limits.**
- A book with a new layout or a failed check gets no rows: it is fixed in its reader or entered by hand. MNFSR's
  site does not answer GitHub's servers, so its new books are checked from a machine in Pakistan (RUNBOOK).
- Nothing switches back automatically when the live colour breaks on its own: a person rolls back (`/admin` or the
  workflow).
- Two switches within about a minute can briefly send traffic to the first colour again while the router
  restarts; it settles on the last switch.
- Free Render services sleep after 15 minutes; wake them before a demo.
- Drift checks the inputs; real yields arrive once a year, so checking the model's error on a new season is only
  possible when its yields are published.
- `/version` shows, under "code", the commit the model was trained with (from its `best_run.json`), not the code
  of the image; a model made by retraining reports `trained_at` as null (its time is in `timestamp`).
- The audit trail is written with a GitHub key that expires on the date it was given; after that, records are not
  written (actions still work, and the page warns).

## Run locally without Docker

```
git clone https://github.com/Anis29017/crop-yieldmlops.git
cd crop-yieldmlops
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Data steps (download + build features; run once, in this order)

| # | Command | Output |
|---|---------|--------|
| 1 | `python -m src.fetch_districts` | `data/silver/districts.gpkg`, `district_points.csv` (134 districts, HDX boundaries) |
| 2 | `python -m src.fetch_nasa_power` | `data/silver/power_daily.csv` (daily temperature, humidity, sunlight 1981-2025) |
| 3 | `python -m src.fetch_chirps` | `data/silver/chirps_monthly.csv` (monthly rainfall 1981-2025) |
| 4 | `python -m src.fetch_soilgrids` | `data/silver/soil_features.csv` (0-30 cm soil, real pixels only) |
| 5 | `python -m src.build_climate_features` | `data/silver/climate_features.csv` (per-season features) |

Steps 1-5 are only needed to rebuild the climate and soil tables: `climate_features.csv`, `soil_features.csv` and
`district_points.csv` are in the repository.
Rain comes only from CHIRPS: NASA POWER's PRECTOTCORR jumps from 2020 onwards
(all-district mean ~1,250 mm vs ~400 mm before) and would look like drift in the test years.

### Model steps (one command)

```
python -m src.run_pipeline          # 6 yield labels -> 7 merge -> 8 prepare -> 9 train -> tests
mlflow ui                           # http://127.0.0.1:5000
uvicorn src.app:app --reload        # http://127.0.0.1:8000/docs
```

Or step by step: `python -m src.build_yield_labels`, `python -m src.build_master`,
`python -m src.prepare_data`, `python -m src.train`, `pytest -q`.

Other commands: `python -m src.drift --year 2022 --report -` (drift for one year),
`python -m src.retrain --force` (retraining with the comparison), `python -m src.blue_green status`
(the deployment; addresses from `ROUTER_URL`, `BLUE_PUBLIC_URL`, `GREEN_PUBLIC_URL`),
`python -m src.audit verify` (the audit chain; see RUNBOOK).

## Data
One row per district x crop x year (134 districts, wheat / rice / cotton / sugarcane, 1981-2025; 10,672 rows in
data version `a1b9813dc42f`). Target: `yield_t_ha` = production / area.

- **Yields:** `data/bronze/Pakistan_Master_Yield_1981-2025.xlsx`, compiled by hand from PBS (1981-2009),
  provincial Crop Reporting Service / Development Statistics books (2009-2020) and MNFSR (2020-2025).
  Every source error found is documented in its Notes sheet.
- **Weather:** NASA POWER daily (temperature, humidity, sunlight); **rain:** CHIRPS v2.0 monthly.
- **Soil:** ISRIC SoilGrids 2.0, 0-30 cm, district mean of real pixels.
- **Districts:** OCHA/HDX Pakistan boundaries (2022), matched to the yield data's districts by
  `data/silver/district_name_table.csv`.

Split by year (never at random, so the model never sees the future). `train.py` (Milestone 1 and every image
built with `Dockerfile`): train <= 2017, validate 2018-2020 (used to choose the model), test 2021-2023 (held out;
the chosen model is scored once). `retrain.py` moves the years with the newest data: the last three years are the
test years and the three before them the validation years (with data up to 2025: train <= 2019, validate
2020-2022, test 2023-2025).

Features: season weather (mean max temperature, days above 40C, rain, rain vs normal), soil (pH, organic carbon,
clay, sand, nitrogen), crop, province, year, and the district's yields in exactly 1, 2 and 3 years before
(+ their trend). Rows without all three previous years are dropped.

Task: predict this season's yield (t/ha). The model learns the change from the average of the previous
3 years (`src/model.py`), because yields change slowly and drift upwards, and tree models cannot predict
outside the range they were trained on. It must beat two naive baselines: last year's yield and the 3-year average.

## Models

Score = average over the 4 crops of (RMSE for that crop / mean yield of that crop), i.e. the typical error as a
share of a crop's normal yield; lower is better.

### Milestone 1 best run (`train.py`)

11 runs in experiment `crop-yield-m1`: 2 naive baselines + 9 models (RandomForest / XGBoost / LightGBM,
from cautious to flexible settings).

| | Value |
|---|---|
| Run ID | `c98c304b60824ca9beac0468871e6b58` (registered as `crop-yield-model` version 1) |
| Model | LightGBM, predicting the change from the 3-year average yield |
| Hyperparameters | `n_estimators=300, num_leaves=7, learning_rate=0.03, min_child_samples=100, reg_lambda=5, subsample=0.8, colsample_bytree=0.8` |
| Validation score (2018-2020) | **0.150** |
| Baselines (validation): last year / 3-year average | 0.161 / 0.159 |
| Held-out test score (2021-2023) | **0.202** (baselines: last year 0.243, 3-year average 0.196) |
| Validation RMSE per crop (t/ha) | wheat 0.280, rice 0.241, cotton 0.168, sugarcane 6.78 |
| Validation R2 / MAE (pooled) | 0.980 / 1.39 t/ha |
| Saved model | `models/model_v1_lightgbm.pkl` (+ `models/model.pkl`, the copy the API loads) |

**Why this run:** it has the lowest validation score of the 9 model runs, and it beats both naive baselines
(about 6% better than the 3-year average and 7% better than last year's yield). The cautious settings
(few leaves, large minimum leaf size, regularisation) won; the most flexible XGBoost and LightGBM runs scored
0.164-0.170, worse than the baselines, because year-to-year yield change is mostly noise and flexible trees fit it.

**On the held-out test years** the model clearly beats last year's yield (0.202 vs 0.243) but is slightly behind
the 3-year average (0.202 vs 0.196). 2021-2023 includes the 2022 floods: a model trained on calmer years loses its
edge when the climate shifts. This is the drift the project then addresses by monitoring and retraining.

### The live model (retraining run 3)

| | Value |
|---|---|
| Model | LightGBM `n_estimators=300, num_leaves=15, learning_rate=0.03, min_child_samples=50` |
| Years | train <= 2019, validate 2020-2022, test 2023-2025 |
| Validation score (2020-2022) | **0.1891**, against **0.1960** for the M1 model on the same years: promoted |
| Test score (2023-2025) | 0.179 |
| Released as | `retrain-3`, then kept by the code release `v2.9` |

The two scores of the two models are not comparable across their own years (0.150 for 2018-2020 vs 0.1891 for
2020-2022): later years, including the 2022 floods, are harder to forecast. Only the same-year comparison
decides.

## Tests

```
ruff check src tests
pytest -q
```
Offline tests (no internet); every data, drift and retraining test runs on the real data: data steps and validation, weather / soil features, the
yield-book readers (on rows copied from the real books), the fetcher (fake pages built from the real ones),
new-book rows, climate update, layers, contracts, quality gates, the gold check, data versioning, drift (the 2022
floods and an ordinary year), the retraining comparison and workflows, `/explain`, blue-green (router, switch,
release, keeping the live model), roles and the operations page, the audit trail, and the API (`/health`,
`/predict`, `/explain`, `/stats`, `/version`, `/docs`). External services (Render, GitHub, Discord) are stand-ins
that answer like the real ones. Tests that need the trained model are skipped until `python -m src.train` has run
(CI runs them). Full-book tests run when the PDFs are given (`MNFSR_TEST_PDF`, `PUNJAB_TEST_RABI`,
`PUNJAB_TEST_KHARIF`, `SINDH_TEST_PDF`).

## Repository layout
```
src/fetch_districts.py         1  district boundaries + query points (HDX)
src/fetch_nasa_power.py        2  daily weather (NASA POWER)
src/fetch_chirps.py            3  monthly rainfall (CHIRPS via IRI)
src/fetch_soilgrids.py         4  soil (SoilGrids)
src/build_climate_features.py  5  per-season weather features
src/build_yield_labels.py      6  yields (workbook + approved new books) + district_id, validated
src/build_master.py            7  merge yields + weather + soil + previous-year yield
src/prepare_data.py            8  cleaning + validation -> data/gold/processed.csv
src/model.py                      model wrapper (predicts change from the 3-year average)
src/train.py                   9  training + MLflow logging (with data version) + model registry
src/app.py                     10 FastAPI service (/health, /predict, /explain, /stats, /version, /docs)
src/explain.py                 per-feature effects on one forecast (/explain)
src/run_pipeline.py            runs 6-9 and the tests
src/layers.py                  medallion layers: every data path, bronze append-only check
src/contracts.py               data contracts: loads contracts/ and checks each table against its contract
src/quality.py                 quality gates between the layers, and the quarantine
src/compare_gold.py            new gold table against the last trusted version (block / flag)
src/validate_yields.py         yield validation rules (DataOps)
src/dataops/                   fetch new books, read them (MNFSR, Punjab CRS, Sindh OCR) (DataOps)
src/update_climate.py          add the newest finished seasons to the climate table (DataOps)
src/data_version.py            data versions (DATA_VERSIONS.csv, MLflow, /version)
src/drift.py                   climate drift per crop against the live model's training years + Discord alert
src/retrain.py                 retraining, the same-year comparison with the live model, Discord alert
src/router.py                  blue-green router: the one public address, the live colour, /router/*
src/blue_green.py              blue-green release, switch, rollback, status, live-tag (Render API)
src/admin.py, src/rbac.py      the operations page /admin and its roles, users and sign-in
src/audit.py                   the audit trail (branch audit-log), chained records, verify
Dockerfile                     image with the model trained in the build
Dockerfile.pretrained          image with a model already trained (retraining, releases)
deploy/blue-green/             docker compose for blue-green on one machine + its steps
data/bronze/                   as received, never edited: yield workbook, book manifest, ingest log
                               (large downloads - books, NASA POWER, CHIRPS, SoilGrids - not in git)
data/silver/                   cleaned and validated: approved new-book rows, yield labels, districts,
                               climate and soil features, master table
data/gold/                     processed.csv, the model's training table
data/DATA_VERSIONS.csv         one line per data version
data/quarantine/               rows and books set aside by the quality gates, with the rule they broke
data/APPROVED_CHANGES.csv      data versions a person approved despite a large change (who, when, why)
contracts/                     one data contract per table, by layer (bronze/, silver/, gold/)
.github/workflows/             ci.yml, fetch-sources.yml (monthly), retrain.yml, release.yml
tests/                         unit tests (offline)
```

## Open-source software used

The service and pipeline are built on these libraries (versions in `requirements.txt`): FastAPI, Uvicorn and
Pydantic (the API), httpx and Requests (HTTP clients), pandas and NumPy (tables), scikit-learn, XGBoost and
LightGBM (models), SciPy (the KS tests of the drift check), MLflow (experiments and model registry), GeoPandas,
Shapely, rasterio, rasterstats, xarray, h5py and h5netcdf (district boundaries, soil rasters and rainfall files),
pdfplumber and pytesseract with Tesseract OCR (reading the yield books), openpyxl (the yield workbook), PyYAML
(the data contracts), pytest and Ruff (tests and lint). The interactive docs page is Swagger UI, served by
FastAPI. Hosting: Render; images: GitHub Container Registry; CI and workflows: GitHub Actions; alerts: Discord
webhooks.

Data: PBS, Punjab Crop Reporting Service, MNFSR and Sindh Bureau of Statistics (yields); NASA POWER (weather);
CHIRPS v2.0 (rain); ISRIC SoilGrids 2.0 (soil); OCHA/HDX (district boundaries).

## Team
See [CONTRIBUTION.md](CONTRIBUTION.md). AI use: [AI_USAGE.md](AI_USAGE.md). Operating the service:
[RUNBOOK.md](RUNBOOK.md).
