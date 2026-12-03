"""Blue-green release: put a new version on the idle colour, check it, then move all traffic to it.

Two copies of the API run side by side (blue and green), each from a version-tagged image, behind
one router (src/router.py). The router says which colour is live; the other one is idle.

Commands (the same locally with deploy/blue-green and on Render; the addresses and keys come from
environment variables, listed below):
  python -m src.blue_green status           which colour is live; health and version of both
  python -m src.blue_green switch green     check green, then send all traffic to it
  python -m src.blue_green rollback         send traffic back to the other colour (instant: it is
                                            still running the previous version)
  python -m src.blue_green release IMAGE    Render only: deploy IMAGE (e.g.
                                            ghcr.io/anis29017/crop-yieldmlops:v3.1) to the idle
                                            colour, wait until it is live and checked, then switch
                                            (.github/workflows/release.yml runs this)
  python -m src.blue_green live-tag         print the image tag the live colour runs (exit 1 if it
                                            cannot be found); a release copies that image's model,
                                            so shipping code never replaces the promoted model

Before any switch, the target colour must pass these checks, or nothing changes:
  1. GET /health answers {"status": "ok"}
  2. POST /predict with a real request (Faisalabad wheat 2025) answers with a sensible yield
  3. on a release: GET /version reports the image tag that was just deployed
  4. after the switch, a request through the router is answered by the new colour
     (X-Deploy-Color header); if not, the old colour is put back.
Every switch is added to the history file (time, from, to, image tag, model and data version).

Environment variables:
  ROUTER_URL, BLUE_PUBLIC_URL, GREEN_PUBLIC_URL   addresses (default: the local ports)
  ROUTER_ADMIN_TOKEN                              the router's secret, needed to switch
  RENDER_API_KEY, RENDER_ROUTER_ID,               Render only: the API key and the three service
  RENDER_BLUE_ID, RENDER_GREEN_ID                 IDs (srv-...). With them, every switch is also
                                                  saved on the router service (ACTIVE_COLOR), so a
                                                  restart of the router keeps the live colour.
"""

import argparse
import csv
import getpass
import os
import sys
import time
from datetime import datetime, timezone

import httpx

COLORS = ("blue", "green")
HISTORY_FILE = os.getenv("BLUE_GREEN_HISTORY", "deploy/blue-green/state/history.csv")
URLS = {
    "router": os.getenv("ROUTER_URL", "http://localhost:8080").rstrip("/"),
    "blue": os.getenv("BLUE_PUBLIC_URL", "http://localhost:8001").rstrip("/"),
    "green": os.getenv("GREEN_PUBLIC_URL", "http://localhost:8002").rstrip("/"),
}
# a real request: Faisalabad wheat 2025 (the same as in RUNBOOK.md)
SAMPLE = {"district": "Faisalabad", "province": "Punjab", "crop": "wheat", "year": 2025,
          "season_tmax_mean": 29.57, "season_rain_mm": 63.93, "heat_days_40c": 22, "rain_anomaly": -19.59,
          "soil_ph": 8.02, "soil_oc": 7.18, "soil_clay": 20.99, "soil_sand": 34.26, "soil_nitrogen": 0.73,
          "prev_yield": 3.764, "prev2_yield": 3.659, "prev3_yield": 3.276}
WHEAT_RANGE = (0.5, 8.0)  # t/ha: a prediction outside this means the model is broken
HISTORY_FIELDS = ["time_utc", "from", "to", "image_tag", "model_version", "data_version", "git_commit"]
# A free Render service that has gone to sleep takes about a minute to answer; a request can take
# longer than that when the router and the colour behind it are both waking up.
TIMEOUT = 180


def other(color):
    return "green" if color == "blue" else "blue"


def tag_of(image):
    """'ghcr.io/owner/repo:v3.1' -> 'v3.1'."""
    name = image.rsplit("/", 1)[-1]
    return name.split(":", 1)[1] if ":" in name else "latest"


# ---------- Render API ----------

class RenderError(Exception):
    """A deploy on Render failed, or Render refused a request."""


class Render:
    """The few Render API calls a release needs (https://api-docs.render.com)."""

    API = "https://api.render.com/v1"
    FAILED = {"build_failed", "update_failed", "pre_deploy_failed", "canceled", "deactivated"}

    def __init__(self, api_key, services, client, poll_seconds=10, wait_seconds=900):
        self.services = services  # {"router": "srv-...", "blue": "srv-...", "green": "srv-..."}
        self.client = client
        self.headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        self.poll_seconds, self.wait_seconds = poll_seconds, wait_seconds

    def _call(self, method, path, **kw):
        r = self.client.request(method, f"{self.API}{path}", headers=self.headers, **kw)
        if r.status_code >= 400:
            raise RenderError(f"Render API {method} {path} answered {r.status_code}: {r.text[:200]}")
        return r.json() if r.content else {}

    def deploy(self, name, image=None):
        """Start a deploy of service `name` (router / blue / green); returns the deploy ID.
        With `image`, that image tag is deployed; without, the image in the service's settings."""
        sid = self.services[name]
        body = self._call("POST", f"/services/{sid}/deploys", json={"imageUrl": image} if image else {})
        if body.get("id"):
            return body["id"]
        # queued behind a deploy already running: take the newest deploy of the service
        latest = self._call("GET", f"/services/{sid}/deploys", params={"limit": 1})
        return (latest[0].get("deploy") or latest[0])["id"]

    def wait_live(self, name, deploy_id):
        """Wait until the deploy is live; RenderError if it fails or takes too long."""
        sid = self.services[name]
        waited = 0
        while True:
            body = self._call("GET", f"/services/{sid}/deploys/{deploy_id}")
            state = body.get("status")
            if state == "live":
                return
            if state in self.FAILED:
                raise RenderError(f"the deploy of {name} ended as '{state}' (see the {name} service's events on Render)")
            if waited >= self.wait_seconds:
                raise RenderError(f"the deploy of {name} was still '{state}' after {self.wait_seconds} s")
            time.sleep(self.poll_seconds)
            waited += self.poll_seconds

    def set_env(self, name, key, value):
        self._call("PUT", f"/services/{self.services[name]}/env-vars/{key}", json={"value": value})


def render_from_env(client):
    """A Render client if RENDER_API_KEY and the three service IDs are set, else None (local use)."""
    key = os.getenv("RENDER_API_KEY", "")
    services = {n: os.getenv(f"RENDER_{n.upper()}_ID", "") for n in ("router", "blue", "green")}
    if not key or not all(services.values()):
        return None
    return Render(key, services, client)


# ---------- checks ----------

def live_color(client, urls=URLS):
    """The colour the router is sending traffic to."""
    r = client.get(f"{urls['router']}/router/status")
    r.raise_for_status()
    return r.json()["active"]


def version_of(color, client, urls=URLS):
    try:
        r = client.get(f"{urls[color]}/version")
        return r.json() if r.status_code == 200 else {}
    except (httpx.HTTPError, ValueError):
        return {}


def check(color, client, urls=URLS, image_tag=None):
    """Problems found on one colour (empty list = ready to take traffic)."""
    base = urls[color]
    try:
        r = client.get(f"{base}/health")
        if r.status_code != 200 or r.json().get("status") != "ok":
            return [f"/health answered {r.status_code} {r.text[:100]}"]
        r = client.post(f"{base}/predict", json=SAMPLE)
        if r.status_code != 200:
            return [f"/predict answered {r.status_code} {r.text[:100]}"]
        y = r.json().get("predicted_yield_t_ha")
        if y is None or not WHEAT_RANGE[0] <= y <= WHEAT_RANGE[1]:
            return [f"/predict gave {y} t/ha for Faisalabad wheat, outside {WHEAT_RANGE}"]
    except httpx.HTTPError as e:
        return [f"not reachable at {base}: {e}"]
    if image_tag is not None:
        serving = version_of(color, client, urls).get("image_tag")
        if serving != image_tag:
            return [f"/version reports image {serving}, not the {image_tag} just deployed"]
    return []


def served_by(client, urls=URLS, tries=5, pause=1):
    """Which colour answers through the router (from the X-Deploy-Color header)."""
    for _ in range(tries):
        try:
            color = client.get(f"{urls['router']}/health").headers.get("X-Deploy-Color")
            if color:
                return color
        except httpx.HTTPError:
            pass
        time.sleep(pause)
    return None


# ---------- switch and release ----------

def actor():
    """Who this switch is for, for the audit trail: the GitHub user who started the workflow, or the
    person running the command (AUDIT_ACTOR overrides both)."""
    return os.getenv("AUDIT_ACTOR") or os.getenv("GITHUB_ACTOR") or getpass.getuser()


def _tell_router(color, client, urls, token):
    r = client.post(f"{urls['router']}/router/switch", json={"color": color},
                    headers={"X-Admin-Token": token, "X-Actor": actor()})
    return r.status_code == 200, f"{r.status_code} {r.text[:200]}"


def record(history_file, current, target, info):
    os.makedirs(os.path.dirname(history_file) or ".", exist_ok=True)
    new_file = not os.path.exists(history_file)
    with open(history_file, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(HISTORY_FIELDS)
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), current, target,
                    info.get("image_tag"), info.get("registered_version"), info.get("data_version"),
                    info.get("git_commit")])


def switch(target, client, urls=URLS, token="", history_file=HISTORY_FILE, render=None,
           verify_tries=5, image_tag=None):
    """Check `target`, switch the router to it, confirm through the router, and (on Render) save
    the live colour on the router service. Returns (ok, message)."""
    current = live_color(client, urls)
    if target == current:
        return True, f"{target} is already live; nothing to do"
    problems = check(target, client, urls, image_tag)
    if problems:
        return False, f"NOT switched: {target} failed its checks ({'; '.join(problems)}). {current} stays live."
    ok, answer = _tell_router(target, client, urls, token)
    if not ok:
        return False, f"NOT switched: the router refused ({answer}). {current} stays live."
    answered = served_by(client, urls, verify_tries)
    if answered != target:
        _tell_router(current, client, urls, token)
        return False, f"NOT switched: the router still answered from {answered}; {current} put back."
    saved = ""
    if render is not None:
        # The router keeps the colour in memory; Render wipes files on restart, so the colour is also
        # saved as ACTIVE_COLOR, and the router is redeployed so its next start reads it. Render keeps
        # the running router serving until the new one is up, so no request is dropped.
        render.set_env("router", "ACTIVE_COLOR", target)
        render.wait_live("router", render.deploy("router"))
        saved = " Saved on the router service (ACTIVE_COLOR), so a restart keeps it."
    record(history_file, current, target, version_of(target, client, urls))
    return True, (f"Switched: {current} -> {target}. All traffic now goes to {target}; "
                  f"{current} is still running, so rollback is one step.{saved}")


def release(image, client, render, urls=URLS, token="", history_file=HISTORY_FILE, check_tries=6, pause=20):
    """Deploy `image` to the idle colour on Render, check it, then switch. Returns (ok, message).
    The live colour keeps all traffic until the new version has passed every check."""
    current = live_color(client, urls)
    idle = other(current)
    tag = tag_of(image)
    print(f"{current} is live. Deploying {image} to {idle} (idle) ...", flush=True)
    try:
        render.wait_live(idle, render.deploy(idle, image))
    except RenderError as e:
        return False, f"NOT released: {e}. {current} stays live and was never touched."
    print(f"{idle} is running {tag}. Checking it ...", flush=True)
    problems = []
    for _ in range(check_tries):  # a new deploy can take a little while to answer
        problems = check(idle, client, urls, tag)
        if not problems:
            break
        time.sleep(pause)
    if problems:
        return False, (f"NOT released: {idle} runs {tag} but failed its checks ({'; '.join(problems)}). "
                       f"{current} stays live; {idle} gets no traffic.")
    return switch(idle, client, urls, token, history_file, render, image_tag=tag)


def live_tag(client, urls=URLS):
    """The image tag the live colour runs (e.g. retrain-3), or None if it cannot be found."""
    try:
        color = live_color(client, urls)
    except (httpx.HTTPError, ValueError, KeyError):
        return None
    return version_of(color, client, urls).get("image_tag") or None


def status(client, urls=URLS):
    lines = [f"Live colour: {live_color(client, urls)} (router at {urls['router']})"]
    for color in COLORS:
        problems = check(color, client, urls)
        info = version_of(color, client, urls)
        lines.append(f"  {color:5s} {'ready' if not problems else 'NOT ready: ' + '; '.join(problems)}"
                     f"  image {info.get('image_tag')}  model v{info.get('registered_version')}"
                     f"  data {info.get('data_version')}  code {info.get('git_commit')}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Blue-green release and switch for the crop yield API")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    sw = sub.add_parser("switch")
    sw.add_argument("color", choices=COLORS)
    sub.add_parser("rollback")
    sub.add_parser("live-tag")
    rel = sub.add_parser("release")
    rel.add_argument("image", help="image with its tag, e.g. ghcr.io/anis29017/crop-yieldmlops:v3.1")
    args = ap.parse_args(argv)
    token = os.getenv("ROUTER_ADMIN_TOKEN", "")
    with httpx.Client(timeout=TIMEOUT) as client:
        if args.command == "live-tag":
            tag = live_tag(client, URLS)
            print(tag or "", end="\n" if tag else "")
            return 0 if tag else 1
        if args.command == "status":
            text, ok = status(client), True
        else:
            render = render_from_env(client)
            if args.command == "release":
                if render is None:
                    print("release needs RENDER_API_KEY, RENDER_ROUTER_ID, RENDER_BLUE_ID and RENDER_GREEN_ID")
                    return 1
                ok, text = release(args.image, client, render, URLS, token)
            else:
                target = args.color if args.command == "switch" else other(live_color(client))
                ok, text = switch(target, client, URLS, token, render=render)
    print(text)
    summary = os.getenv("GITHUB_STEP_SUMMARY")  # in GitHub Actions: also shown on the run's page
    if summary:
        with open(summary, "a") as f:
            f.write(f"## Blue-green {args.command}\n\n```\n{text}\n```\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
