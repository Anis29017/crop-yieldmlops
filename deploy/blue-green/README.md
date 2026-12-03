# Blue-green deployment

Two copies of the API run side by side, each from its own version-tagged image. A router in front sends all
traffic to one of them, the live colour. A new version goes to the idle colour, gets checked there while users
keep using the live one, and then all traffic moves to it in one step. The old version keeps running, so going
back is the same one step.

```
                        +--> blue    one image tag    (live)
client --> router ------|
                        +--> green   another tag      (idle: the new version, or the previous one)
```

It runs in two places, with the same code (`src/router.py`, `src/blue_green.py`):

| | Live service (Render) | This folder (one machine, Docker) |
|---|---|---|
| Blue, green, router | three separate Render web services: different servers | three containers on one host |
| Images | `ghcr.io/anis29017/crop-yieldmlops:<tag>`, built by the workflows | `crop-yield:<tag>`, built with `docker build` |
| A release | a version tag, or a promoted model (workflows) | `python -m src.blue_green switch <colour>` after starting the new tag on the idle colour |
| Where the live colour is kept | `ACTIVE_COLOR` on the router service (Render wipes files on restart) | `state/active` on a Docker volume |
| Audit trail | branch `audit-log` on GitHub | `state/audit_log.jsonl` |

Operating the live service (releases, retraining, rollback, users, audit) is in [RUNBOOK.md](../../RUNBOOK.md);
how it all works is in the [README](../../README.md#blue-green-release).

| Part | File |
|---|---|
| Router: sends each request to the live colour, adds the `X-Deploy-Color` header, switches only with the secret `ROUTER_ADMIN_TOKEN`, serves `/admin` | `src/router.py`, `src/admin.py` |
| Switch, rollback, release, status: checks the target colour, switches, confirms, records it | `src/blue_green.py` |
| Containers and image tags (local) | `docker-compose.yml` (`BLUE_TAG`, `GREEN_TAG`, `ROUTER_TAG`; defaults v2, v3, v3) |
| Which colour is live, every switch, the audit trail (local) | `state/active`, `state/history.csv`, `state/audit_log.jsonl` (created on first use) |

The switch refuses to move traffic unless the target colour passes `/health`, answers a real `/predict` request
(Faisalabad wheat 2025) with a sensible yield, and then really answers through the router. If any check fails,
nothing changes.

## Steps (one machine, Docker)

Run everything from the project folder, with Docker Desktop running.

**1. Build two versions as tagged images.** Each tag is a version you can always return to.

```bash
git checkout v2.7 && docker build -t crop-yield:v2 .
git checkout main && docker build -t crop-yield:v3 .
docker images crop-yield
```

**2. Set the router's secret, and optionally users for `/admin`.** Switching needs the secret; without
`RBAC_USERS` and `SESSION_SECRET` the `/admin` page is off.

```bash
export ROUTER_ADMIN_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
export SESSION_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
python -m src.rbac user admin admin          # asks for a password, prints one line of JSON
export RBAC_USERS='<the line it printed>'
```

(Windows cmd: `set NAME=value`, with the value typed in.)

**3. Start both colours and the router.** Blue is live at first.

```bash
docker compose -f deploy/blue-green/docker-compose.yml up -d
python -m src.blue_green status
curl -i http://localhost:8080/health      # header X-Deploy-Color: blue
```

**4. Switch to green (the new version).** It is checked first; users see no downtime.

```bash
python -m src.blue_green switch green
curl -i http://localhost:8080/health      # X-Deploy-Color: green
curl http://localhost:8080/version        # image tag, model, data version
```

Or open http://localhost:8080/admin, sign in as the admin, and press **Switch to green**.

**5. Roll back** (if the new version misbehaves): one step, blue is still running.

```bash
python -m src.blue_green rollback
```

**6. Next release.** Build the new tag, start it on the idle colour only, then switch:

```bash
docker build -t crop-yield:v4 .
BLUE_TAG=v4 docker compose -f deploy/blue-green/docker-compose.yml up -d blue
python -m src.blue_green switch blue
```

**Stop:** `docker compose -f deploy/blue-green/docker-compose.yml down`

`python -m src.blue_green` uses the local ports by default (router 8080, blue 8001, green 8002); for the live
service set `ROUTER_URL`, `BLUE_PUBLIC_URL`, `GREEN_PUBLIC_URL` and the secret (RUNBOOK, Settings and secrets).

## Tested

- Locally, without Docker (the three parts as plain processes on ports 8001, 8002 and 8080), under a steady
  stream of `/predict` requests through the router during a switch and a rollback: 836 requests, 0 errors. A
  wrong secret was refused.
- On Render: releases by tag (v2.1 to v2.9), the release of a promoted model (`retrain-3`), rollbacks, and
  switches from `/admin`, all in the audit trail.
- `tests/test_blue_green.py`: the router, the switch rules, releases against a stand-in for the Render API
  (a failed deploy, a broken new version and the wrong image are refused), the live tag, and that the compose
  file is valid.
