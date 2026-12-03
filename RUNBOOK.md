# Runbook: Crop Yield Prediction API

How to check, release, retrain, roll back and operate the deployed service.

## The services

| | |
|---|---|
| Public address | **https://crop-yield-router.onrender.com** (the router; `/docs` for the API, `/admin` for operations) |
| Blue / green | `https://crop-yield-blue.onrender.com`, `https://crop-yield-green.onrender.com`: the two servers behind the router; never give these to users |
| M2 service | https://crop-yield-api-hy6r.onrender.com: the earlier single service, rebuilt from `main` after CI passes |
| Platform | Render, Free web services, region Singapore |
| Images | `ghcr.io/anis29017/crop-yieldmlops:<tag>` (public), built by the release and retraining workflows |

| Render service | Image | Settings (Environment) | Health check |
|---|---|---|---|
| `crop-yield-blue` | a version tag | `DEPLOY_COLOR=blue` | `/health` |
| `crop-yield-green` | a version tag | `DEPLOY_COLOR=green` | `/health` |
| `crop-yield-router` | a version tag (any tag with the router code) | `APP_MODULE=src.router:app`, `BLUE_URL`, `GREEN_URL`, `ACTIVE_COLOR`, `ROUTER_ADMIN_TOKEN`, `RBAC_USERS`, `SESSION_SECRET`, `RENDER_API_KEY`, `RENDER_ROUTER_ID`, `AUDIT_GITHUB_TOKEN`, `AUDIT_REPO` | `/router/status` (the router's own answer; `/health` would be passed on to blue or green) |

Free services sleep after 15 minutes without traffic and take about a minute to wake. **Before any demo or
grading**, open `/router/status` on the router and `/health` on blue and green, and wait until each answers.

## Endpoints

| Endpoint | Use |
|---|---|
| `GET /health` | Liveness: returns `{"status": "ok"}` |
| `POST /predict` | Yield prediction (t/ha) for one district, crop and year |
| `POST /explain` | The same forecast, and each input's effect on it (%) |
| `GET /stats` | Request count, average / p95 / max latency per endpoint, model prediction time (resets on restart) |
| `GET /version` | Image tag, model, scores, training years (`train_end`), data version, the code the model was trained with |
| `GET /docs` | Interactive API docs (`/` redirects here) |
| `GET /admin` | Operations page (router only): sign in, see the deployment, check, switch |
| `GET /router/status` | Router only: which colour is live, and the address of each colour |

Every answer through the router has an `X-Deploy-Color` header: the colour that answered.

## Check that the service works

Run after every release, switch or rollback.

```bash
URL=https://crop-yield-router.onrender.com

curl $URL/router/status         # "active": the live colour
curl -i $URL/health             # {"status":"ok"} and X-Deploy-Color: the live colour
curl $URL/version               # image_tag: the version you expect live

curl -X POST $URL/predict -H "Content-Type: application/json" -d '{
  "district": "Faisalabad", "province": "Punjab", "crop": "wheat", "year": 2025,
  "season_tmax_mean": 29.57, "season_rain_mm": 63.93, "heat_days_40c": 22, "rain_anomaly": -19.59,
  "soil_ph": 8.02, "soil_oc": 7.18, "soil_clay": 20.99, "soil_sand": 34.26, "soil_nitrogen": 0.73,
  "prev_yield": 3.764, "prev2_yield": 3.659, "prev3_yield": 3.276}'
```

Expected: the live colour, `{"status":"ok"}`, the expected `image_tag`, and a `predicted_yield_t_ha` of about
3.65. Or sign in on `/admin` as operator or admin and press **Check both colours**: both should be "ready".
Every request is also logged with its latency: Render → the service → **Logs**.

## Release new code

Code reaches `main` through a pull request with green CI, merged by someone other than its author. Then, from
the latest `main`, once CI on `main` is green:

```bash
git checkout main && git pull
git tag v2.10                       # the next free version: check Actions or `git tag` first
git push origin v2.10
```

Use a tag that does not exist yet: the retraining workflow also creates tags (it made `v2.8`).

The tag starts **Actions → "Release (blue-green on Render)"**:
1. **Copy the model out of the live image**: asks the router which image is live and copies its model; the log
   says `Keeping the model of the live image <tag>`. If the live image cannot be found, the run stops here and
   nothing is released (wake the services, then push the tag again: see below).
2. **Build** the new code with that model (`Dockerfile.pretrained`), **check** it starts, answers, and serves
   exactly the live model (same validation score), and **push** it to the registry.
3. **Release**: deploys it to the idle colour, waits until Render reports it live, checks it, switches the
   router, saves the live colour on Render, and records the run in the audit trail.

Check: the run's summary says `Model kept from <tag>: val_score ...` and `Switched: ... -> ...`; then run the
checks above. The router's own image only needs a new tag when the router or `/admin` code changed: Render →
`crop-yield-router` → **Settings → Image** → change the tag → **Save**.

**A tag push that starts no run** (e.g. during a GitHub outage): wait until GitHub Actions is working
(githubstatus.com), then push the tag again:

```bash
git push origin :refs/tags/v2.10    # removes the tag on GitHub only
git push origin v2.10
```

**Release an older image** (already in the registry): Actions → "Release (blue-green on Render)" → **Run
workflow** → action `release`, tag e.g. `v2.9`.

## Retrain the model

Retraining starts by itself when a reviewed data update is merged (`data/DATA_VERSIONS.csv` changes on `main`)
and every 1 May. To run it by hand: Actions → **"Annual Model Retraining"** → **Run workflow** → branch `main`:

| Input | Effect |
|---|---|
| `check_drift_only` `false` (default) | retrain, whatever the drift check says |
| `check_drift_only` `true` | retrain only if the drift check finds drift |
| `drift_year` empty (default) | drift on each crop's newest season |
| `drift_year` e.g. `2022` | drift on that year (2022: the floods) |

What to look for in the run (click the job, then each step):
- **Fetch current production model**: `Using image tag: <the live image>`.
- **Run per-crop drift check**: the table per crop, and the Discord alert if drift is found.
- **Run retraining and promotion gate**: the years used, every candidate's score, then `PROMOTED ... (previous
  same-window=...)` or `NOT PROMOTED`; a Discord message either way.
- If promoted: **Build pretrained image**, **Smoke-test the image** (two "Connection reset" lines while the
  container starts are normal), **Push image**, **Blue-green release** (`retrain-<run>` to the idle colour, then
  the switch), **Push Git Tag** (the next `v` tag).
- Artifacts: **retrain-reports** (`drift_report.json`, `best_run.json`, `last_retrain.json`).

Retraining needs the repository secret `DISCORD_WEBHOOK_URL` for the alerts (without it they are only printed,
"DRY RUN").

## Roll back

### 1. Switch back to the other colour (fastest: seconds)

The other colour still runs the previous version. Any one of:
- `/admin` → sign in as **admin** → **Switch to <other colour>** (it is checked first);
- Actions → "Release (blue-green on Render)" → **Run workflow** → action `rollback`;
- from a terminal with the router's secret: `python -m src.blue_green rollback` (settings as in
  [Settings and secrets](#settings-and-secrets)).

Wait about a minute between two switches: each switch restarts the router to save the colour, and a second
switch during that restart can briefly send traffic to the first colour again (it settles on the last switch).

### 2. Release an older image

Actions → "Release (blue-green on Render)" → **Run workflow** → action `release`, tag = the last good version.
It goes to the idle colour, is checked, then takes the traffic.

### 3. In the code (permanent fix)

```bash
git checkout main && git pull
git checkout -b revert-bad-change
git revert -m 1 <merge-commit-of-the-bad-pull-request>
git push -u origin revert-bad-change      # then open a pull request, like any other change
```

Then release it with a new tag.

### 4. The M2 service (crop-yield-api)

Render → service → **Deploys** (older dashboards: **Events**) → the last deploy that worked → **Rollback** →
**Rollback to this deploy**. Check **Settings → Auto-Deploy**: while the broken commit is still on `main`, a new
merge would deploy it again.

### 5. A previous Docker image (locally)

```bash
docker pull ghcr.io/anis29017/crop-yieldmlops:v2.9
docker run -p 8000:8000 ghcr.io/anis29017/crop-yieldmlops:v2.9
```

Or build an older version from git: `git checkout <commit-or-tag>` then `docker build -t crop-yield:<tag> .`.

## Users and roles (`/admin`)

Roles: **viewer** (see the deployment), **operator** (also the checks and the audit trail), **admin** (also
switch / roll back, and see the users).

**Add a user or change a password.** On any computer with the project:

```bash
python -m src.rbac user saadan viewer      # asks for a password (at least 10 characters), prints one line
```

The line holds only a hash, never the password. Add it to the router's `RBAC_USERS` setting (Render →
`crop-yield-router` → **Environment**), which is one JSON object with every user:

```
{"adeena": {"role": "admin", "password": "pbkdf2_sha256$..."}, "anis": {"role": "operator", "password": "..."}}
```

**Change a role**: edit `"role"` in that object. **Remove a user**: delete their entry. Then **Save
and deploy** (Render restarts the router; the live colour and sign-ins are kept, and the change applies at once).
An object that is not valid JSON turns the page off ("Operations page is off"): check the brackets.

## Audit trail

On `/admin` (operator, admin): the newest 15 records and "chain intact". All records:
`audit/audit_log.jsonl` on the `audit-log` branch on GitHub. Never merge that branch; ignore GitHub's "Compare &
pull request" banner for it.

From a terminal (a GitHub key that can read the repository):

```bash
export AUDIT_GITHUB_TOKEN=<key>   AUDIT_REPO=Anis29017/crop-yieldmlops     # Windows cmd: set NAME=value
python -m src.audit show -n 50     # the newest 50 records
python -m src.audit verify         # the whole chain: "chain intact", or the first broken line
```

`verify` reports any line that was changed, removed or moved since it was written.

## Drift by hand

```bash
python -m src.drift --report -                 # each crop's newest season
python -m src.drift --year 2022 --report -     # one year (2022: the floods)
python -m src.drift --year 2022 --train-end 2019 --report -     # with an explicit reference
```

Without `--train-end`, the reference years come from `models/best_run.json`, else `/version` of the live service
(set `ROUTER_URL`), else 2017. A Discord alert is sent when drift is found and `DISCORD_WEBHOOK_URL` is set.

## New yield books (monthly) and MNFSR

The monthly run (Actions → **"Fetch source data"**, the 1st of every month, or **Run workflow**) opens one pull
request "DataOps: new data (run N)" when anything changed. Review its report (books, checks, gold check, drift,
quarantine) and merge it if it is right. If it changes the data version (`data/DATA_VERSIONS.csv`), merging
starts retraining; a run that only records downloads (as in PR #34) does not. A gold check marked **BLOCK** makes CI fail
until the change is approved in `data/APPROVED_CHANGES.csv` (who, date, why) in the same pull request.

MNFSR's site does not answer GitHub's servers (the run reports it "unreachable"). Check its books from a machine
in Pakistan, in the project folder (Tesseract OCR is needed only for the Sindh book):

```bash
git checkout main && git pull && git checkout -b dataops/mnfsr-books
python -m src.dataops.fetch
python -m src.dataops.read_books data/bronze/books --run-dir /tmp/crop-yield-run --accept data/silver/new_yields
python -m src.build_yield_labels && python -m src.build_master && python -m src.prepare_data
python -m src.data_version --record "MNFSR books (local)" --report /tmp/crop-yield-run/report.md
python -m src.compare_gold --report /tmp/crop-yield-run/report.md
python -m src.layers check && python -m src.contracts check
```

Then commit the same files the monthly run commits (`data/bronze/manifest.csv`, `data/bronze/INGEST_LOG.csv`,
`data/silver/new_yields`, `data/silver/climate_features.csv`, `data/gold/processed.csv`, `data/quarantine`,
`data/DATA_VERSIONS.csv`) and open a pull request with `/tmp/crop-yield-run/report.md` as its text. The PDFs stay
on that machine (they are not in git).

## Settings and secrets

GitHub → repository **Settings → Secrets and variables → Actions**:

| Name | Kind | Used by |
|---|---|---|
| `RENDER_API_KEY` | secret | release, retraining: deploy, save the live colour |
| `ROUTER_ADMIN_TOKEN` | secret (the same value as on the router) | release, retraining: switch |
| `DISCORD_WEBHOOK_URL` | secret | drift and retraining alerts |
| `ROUTER_URL`, `BLUE_PUBLIC_URL`, `GREEN_PUBLIC_URL` | variables | the three addresses |
| `RENDER_ROUTER_ID`, `RENDER_BLUE_ID`, `RENDER_GREEN_ID` | variables | the Render services (`srv-...`, from each service's page address) |

Never paste a secret into a chat, an issue, a commit or a screenshot.

**Keys that expire or can be replaced:**
- **The audit key** (`AUDIT_GITHUB_TOKEN` on the router): a fine-grained GitHub token, repository
  `crop-yieldmlops` only, **Contents: Read and write**, with an expiry date. After it expires records are not
  written (actions still work, and `/admin` warns). Make a new one and replace the setting on Render.
- **The Render API key**: Render → Account Settings → API Keys. If it leaks: delete it, make a new one, and
  replace it in GitHub (`RENDER_API_KEY`) and on the router.
- **The router's secret** (`ROUTER_ADMIN_TOKEN`): `python -c "import secrets; print(secrets.token_urlsafe(32))"`;
  replace it on the router and in GitHub at the same time.
- **The sign-in secret** (`SESSION_SECRET`): changing it signs everyone out.

## When something goes wrong

| Symptom | Likely cause | What to do |
|---|---|---|
| The first request takes about a minute, then works | A free service was asleep | Normal; wake the services before demos |
| Release run stops at "Copy the model out of the live image" | The router or the live colour did not answer | Wake the services, then push the tag again |
| Release run stops at the release step: "NOT released ..." | The new version failed its checks; the live colour was never touched | Read the reason in the log; fix in a pull request |
| A tag push starts no run | GitHub Actions outage | Wait, then push the tag again (see Release new code) |
| `/admin` says "Operations page is off" | `RBAC_USERS` or `SESSION_SECRET` missing, or `RBAC_USERS` not valid JSON | Fix the router's settings on Render |
| `/admin` warns "NOT written to the audit trail" | Audit key expired or missing, or GitHub down | Replace `AUDIT_GITHUB_TOKEN` on the router |
| Switch from `/admin` says "NOT switched" | The other colour failed its checks | It is listed with the reason; nothing changed |
| Drift alert every month for every crop | An old `drift.py` | The current check flags only large climate shifts; release the latest code |
| `curl` shows "Binary output can mess up your terminal" | An old router image (before v2.2) | Set the router's image to a current tag |
| `/predict` returns 422 | Invalid input (e.g. unknown crop, value out of range) | The response says which field; fix the request |
| `/explain` returns 501 | The serving model has no per-feature contributions (Random Forest) | `/predict` still works |
| Container never becomes healthy | The app failed to start | Render → **Logs**; locally `docker logs <container>` |
