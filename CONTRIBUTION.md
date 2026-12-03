# Contribution

| Name | ERP |
|---|---|
| Adeena Arif | 29283 |
| Anis Imran | 29017 |
| Saadan Ashraf | 29223 |

## Task table

| Task | Owner | Status |
|---|---|---|
| Repo setup, venv, .gitignore, project skeleton (prepare / train / API / tests) | Anis Imran | Done |
| District yield data: extraction from PBS, provincial CRS / Development Statistics books and MNFSR; checks and corrections; Pakistan master workbook | Adeena Arif | Done |
| District boundaries (HDX) and district name table | Adeena Arif | Done |
| Weather and soil retrieval (NASA POWER, CHIRPS, SoilGrids) and season features | Saadan Ashraf | Done |
| Merge into data/raw/master.csv, prepare_data.py validation | Adeena Arif | Done |
| train.py + MLflow runs + model registry | Adeena Arif | Done |
| FastAPI app.py | Anis Imran | Done |
| Tests (pytest) + ruff | Anis Imran | Done |
| README / AI_USAGE | Anis Imran | Done |

## Milestone 2 task table

| Task | Owner | Status |
|---|---|---|
| Remove the synthetic-data fallback (missing real inputs now stop the pipeline) | Adeena Arif | Done |
| Dockerfile and .dockerignore (model trained in the build, healthcheck, PORT) | Adeena Arif | Done |
| Monitoring: request timing middleware, `/stats`, latency logged in MLflow | Anis Imran | Done |
| CI: lint, test and Docker build jobs (`.github/workflows/ci.yml`) | Anis Imran | Done |
| Render deployment and settings (build-time fix, auto-deploy after CI) | Anis Imran | Done |
| RUNBOOK.md (redeploy, rollback, older image tag, monthly data update) | Adeena Arif | Done |
| Testing the runbook: redeploy and rollback by following it | Saadan Ashraf | Done |
| DataOps: fetching new yield books, readers for all three sources (MNFSR, Punjab CRS, Sindh OCR), monthly workflow, climate updates | Adeena Arif | Done |
| DataOps: validation of the yield data (`validate_yields.py`) and of every book (totals, names) | Adeena Arif | Done |
| Data versioning (`DATA_VERSIONS.csv`, MLflow, `/version`) | Adeena Arif | Done |
| Drift detection (`drift.py`) and Discord alert | Saadan Ashraf | Done |
| Retraining with a promotion gate (`retrain.py`, `retrain.yml`) | Saadan Ashraf | Done |
| Blue-green deployment (router, checked switch, rollback, Docker compose) | Anis Imran | Done |
| First data workflow run, recording the MNFSR books | Anis Imran | Done |
| README, CONTRIBUTION.md, AI_USAGE.md | Adeena Arif | Done |

## Final milestone task table

From the pull requests on GitHub (#24 to #44); the owner is the author of the pull request's commits.

| Task | Owner | Pull requests | Status |
|---|---|---|---|
| Medallion layers (bronze / silver / gold), bronze append-only check | Adeena Arif | #25 | Done |
| Data contracts for every table (`contracts/`, `src/contracts.py`) | Adeena Arif | #26 | Done |
| Quality gates and quarantine (`src/quality.py`) | Adeena Arif | #27 | Done |
| Gold check against the last trusted version, approvals (`src/compare_gold.py`) | Adeena Arif | #28 | Done |
| `/explain` endpoint (per-feature effects, `src/explain.py`) and its CI check | Anis Imran | #29 | Done |
| Blue-green on Render: three services, version-tagged images, release workflow, token-protected switch; router fix | Anis Imran | #30, #31 | Done |
| RBAC with a GUI: roles, sign-in, the `/admin` operations page (`src/rbac.py`, `src/admin.py`) | Anis Imran | #32 | Done |
| Audit trail (`src/audit.py`, branch `audit-log`), compose file fix, audit commit author | Anis Imran | #33, #35 | Done |
| Operations page layout and `/docs` improvements | Anis Imran | #36 | Done |
| Drift per crop on the newest season, drift in the monthly run, Discord alerts | Saadan Ashraf | #37, #38, #39 | Done |
| Retraining end to end: trigger on new data, same-year comparison with the live model, promoted model built, released through blue-green and tagged; workflow fixes | Saadan Ashraf | #39, #40, #41, #42 | Done |
| Drift on the season's climate only, against the live model's training years; training years in `/version` | Adeena Arif | #43 | Done |
| A release by tag keeps the live model (`live-tag`, `Dockerfile.pretrained` in `release.yml`) | Adeena Arif | #44 | Done |
| Monthly DataOps runs reviewed and merged | Adeena Arif, Anis Imran | #24, #34 | Done |
| Render setup (blue, green, router, settings, keys), releases v2.1 to v2.9 | Anis Imran | - | Done |
| First retraining run on GitHub (`retrain-3` promoted and released) | Saadan Ashraf | - | Done |
| README, RUNBOOK, blue-green README, CONTRIBUTION, AI_USAGE (final) | Anis Imran | this pull request | Done |

## Reflections

### Milestone 1

**Adeena Arif:** Working with agricultural datasets taught me how challenging it can be to collect and standardize data from multiple sources. The biggest difficulty was handling inconsistent district names, missing records, and different reporting formats while ensuring the final dataset remained reliable.

**Anis Imran:** This milestone helped me understand how different components of an MLOps pipeline fit together, from model training and MLflow experiment tracking to API development and automated testing. One of the main challenges was integrating everything into a reproducible workflow while resolving dependency, code quality, and repository structure issues.

**Saadan Ashraf:** I learned practical skills like collecting and processing data. In the case of our project, soil and weather data from external sources like NASA POWER and SoilGrids. The challenge was transforming raw data to season specific features and mapping the data to physical locations while ensuring the names are consistent throughout the data sources and ensure model training faces no data issues

### Milestone 2

**Adeena Arif:** I built the Dockerfile, the DataOps pipeline that reads new yield books from three government sources (including a scanned book with OCR), its validation checks, and data versioning. I learned that a reader cannot handle every future book perfectly, so the safety lies in checks that must add up and a person approving every change before it reaches the model, with every model traceable to the exact data it was trained on.

**Anis Imran:** I set up monitoring, CI, the Render deployment (cutting the build from over an hour to about four minutes) and ran blue-green deployment in Docker. I learned how automated checks keep broken code out of main, and how two version-tagged images with a checked switch let a new version go live, or roll back, in one step without risk.

**Saadan Ashraf:** Working on M2 made me realize that getting a good model is only half the job. Keeping it reliable when real world conditions change is essential as well. When I built the drift checker and tested it on the 2022 flood data, seeing how much weather numbers can shift showed me why a static model would fail. Setting up the retraining pipeline also taught me that automation needs safety checks so a worse model never accidentally replaces the live one. Discord alerts was a new thing I learned as I've never used it with other apps especially github.

### Final milestone


**Adeena Arif:** I built the medallion layers, the data contracts, the quality gates with quarantine and the gold check, and then the roles and the operations page, the drift fix and the change that keeps the live model on every code release. The biggest lesson was that a pipeline can pass every test and still do the wrong thing: the drift check flagged every crop every month, and a normal code release would have silently replaced a model that had just been promoted. Checking the system against real data and real runs, not only against its tests, is what found both.

**Anis Imran:** : I added the /explain endpoint, moved blue-green onto three separate Render services with a release workflow and a protected switch, and built the audit trail. Running it live taught me things no local test showed: Render's front end asking for compression our router could not unpack, a GitHub outage that delayed our releases, and why a switch must be saved outside the router, since free services lose their files on every restart.

**Saadan Ashraf:** I built the statistical drift detection and the automated retraining pipeline, including the validation promotion gate that blocks underperforming models.  I also designed the pretrained Docker release workflow and the workflow tests to verify the Blue-Green deployment triggers correctly.
