"""Tests for the blue-green router (src/router.py) and release (src/blue_green.py).

The router is tested as the real app. For the switch and the release, the two colours, the router
and the Render API are stand-ins (httpx MockTransport) that answer like the real ones; the real
run is the release workflow (.github/workflows/release.yml) and deploy/blue-green for Docker.
"""

import httpx
import pytest
from fastapi.testclient import TestClient

from src import blue_green as bg
from src import router

URLS = {"router": "http://router", "blue": "http://blue", "green": "http://green"}
TOKEN = "test-token"
IMAGE = "ghcr.io/anis29017/crop-yieldmlops"


class World:
    """Blue, green, the router and the Render API, as one fake network.

    broken    colours whose /predict fails (a broken model)
    failing   Render deploy status for the colours whose deploy fails (e.g. "update_failed")"""

    def __init__(self, live="blue", broken=(), failing=None, ignore_image=False):
        self.live = live
        self.broken = set(broken)
        self.failing = failing or {}
        self.ignore_image = ignore_image  # a deploy that does not really change the image
        self.tags = {"blue": "v3.0", "green": "v3.0"}
        self.env = {}          # environment variables set on the router service
        self.deploys = []      # (service, image) in the order Render was asked
        self.services = {"router": "srv-router", "blue": "srv-blue", "green": "srv-green"}

    def handler(self, request):
        host, path = request.url.host, request.url.path
        if host == "api.render.com":
            return self.render(request)
        if host == "router":
            if path == "/router/status":
                return httpx.Response(200, json={"active": self.live})
            if path == "/router/switch":
                if request.headers.get("X-Admin-Token") != TOKEN:
                    return httpx.Response(401, json={"detail": "wrong or missing X-Admin-Token"})
                self.live = httpx.Response(200, content=request.content).json()["color"]
                return httpx.Response(200, json={"active": self.live})
            host = self.live
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"}, headers={"X-Deploy-Color": host})
        if path == "/predict":
            if host in self.broken:
                return httpx.Response(503, text="model file missing")
            return httpx.Response(200, json={"predicted_yield_t_ha": 3.65})
        if path == "/version":
            return httpx.Response(200, json={"image_tag": self.tags[host], "registered_version": 2,
                                             "data_version": "a1b9813dc42f", "git_commit": "abc123"})
        return httpx.Response(404)

    def render(self, request):
        assert request.headers["Authorization"] == "Bearer rnd-key"
        parts = request.url.path.split("/")  # ['', 'v1', 'services', sid, ...]
        name = {v: k for k, v in self.services.items()}[parts[3]]
        if request.method == "POST" and parts[4] == "deploys":
            image = httpx.Response(200, content=request.content).json().get("imageUrl")
            self.deploys.append((name, image))
            if image and name in self.tags and not self.ignore_image:
                self.tags[name] = bg.tag_of(image)
            return httpx.Response(201, json={"id": f"dep-{len(self.deploys)}", "status": "created"})
        if request.method == "GET" and parts[4] == "deploys":
            return httpx.Response(200, json={"id": parts[5], "status": self.failing.get(name, "live")})
        if request.method == "PUT" and parts[4] == "env-vars":
            self.env[parts[5]] = httpx.Response(200, content=request.content).json()["value"]
            return httpx.Response(200, json={"key": parts[5], "value": self.env[parts[5]]})
        return httpx.Response(404)

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self.handler))

    def render_api(self, client):
        return bg.Render("rnd-key", self.services, client, poll_seconds=0)


# ---------- router ----------

@pytest.fixture
def live_router(tmp_path, monkeypatch):
    """The real router app, with fake upstreams and a token; yields (client, hosts seen, file)."""
    active = tmp_path / "active"
    seen = []

    def upstream(request):
        seen.append(request.url.host)
        return httpx.Response(200, json={"status": "ok"})

    monkeypatch.setattr(router, "ACTIVE_FILE", str(active))
    monkeypatch.setattr(router, "UPSTREAMS", {"blue": "http://blue", "green": "http://green"})
    monkeypatch.setenv("ROUTER_ADMIN_TOKEN", TOKEN)
    router.app.state.active = "blue"
    router.app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        yield TestClient(router.app), seen, active
    finally:
        router.app.state.client = None
        router.app.state.active = "blue"


def test_router_sends_traffic_to_the_live_colour_and_switches_without_a_restart(live_router):
    client, seen, active = live_router
    assert client.get("/health").headers["X-Deploy-Color"] == "blue"
    r = client.post("/router/switch", json={"color": "green"}, headers={"X-Admin-Token": TOKEN})
    assert r.json() == {"active": "green", "previous": "blue"}
    r = client.get("/health")
    assert r.headers["X-Deploy-Color"] == "green" and r.json() == {"status": "ok"}
    assert seen == ["blue", "green"]
    assert client.get("/router/status").json()["active"] == "green"
    assert active.read_text().strip() == "green"  # kept for the next start


def test_only_the_token_holder_can_switch(live_router, monkeypatch):
    client, _, _ = live_router
    assert client.post("/router/switch", json={"color": "green"}).status_code == 401
    assert client.post("/router/switch", json={"color": "green"}, headers={"X-Admin-Token": "guess"}).status_code == 401
    monkeypatch.delenv("ROUTER_ADMIN_TOKEN")
    r = client.post("/router/switch", json={"color": "green"}, headers={"X-Admin-Token": ""})
    assert r.status_code == 403  # no token on the router: switching is off
    assert client.post("/router/switch", json={"color": "purple"}, headers={"X-Admin-Token": TOKEN}).status_code == 422
    assert client.get("/router/status").json()["active"] == "blue"


def test_router_answers_are_readable_whatever_compression_the_caller_accepts(tmp_path, monkeypatch):
    """Render's front end tells the router it accepts brotli. If that were passed on, blue would
    answer in brotli, which httpx cannot unpack here, and the caller would get raw bytes."""
    asked = []

    def upstream(request):
        asked.append(request.headers.get("accept-encoding", ""))
        if "br" in asked[-1]:
            return httpx.Response(200, content=b"\x1b\x10\x00\xf8\xa5@\xc2", headers={"content-encoding": "br"})
        return httpx.Response(200, json={"status": "ok"})

    monkeypatch.setattr(router, "UPSTREAMS", {"blue": "http://blue", "green": "http://green"})
    router.app.state.active = "blue"
    router.app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        r = TestClient(router.app).get("/health", headers={"Accept-Encoding": "gzip, br"})
    finally:
        router.app.state.client = None
    assert "br" not in asked[0]
    assert r.json() == {"status": "ok"}


def test_router_starts_from_the_file_then_the_variable_then_blue(tmp_path):
    f = tmp_path / "active"
    assert router.starting_color(str(f), env="") == "blue"
    assert router.starting_color(str(f), env="green") == "green"     # Render: ACTIVE_COLOR
    assert router.starting_color("", env="green") == "green"         # no file configured
    f.write_text("blue\n")
    assert router.starting_color(str(f), env="green") == "blue"      # local: the file wins
    f.write_text("purple")
    assert router.starting_color(str(f), env="purple") == "blue"


# ---------- switch ----------

def test_switch_moves_traffic_after_the_checks_pass(tmp_path):
    w = World()
    history = str(tmp_path / "history.csv")
    ok, msg = bg.switch("green", w.client(), URLS, TOKEN, history, verify_tries=1)
    assert ok and w.live == "green" and "rollback is one step" in msg
    lines = open(history).read().splitlines()
    assert lines[0] == ",".join(bg.HISTORY_FIELDS) and ",blue,green,v3.0,2,a1b9813dc42f,abc123" in lines[1]


def test_a_broken_colour_never_gets_traffic(tmp_path):
    w = World(broken={"green"})
    ok, msg = bg.switch("green", w.client(), URLS, TOKEN, str(tmp_path / "h.csv"), verify_tries=1)
    assert not ok and "NOT switched" in msg and "/predict answered 503" in msg and w.live == "blue"


def test_without_the_token_nothing_switches(tmp_path):
    w = World()
    ok, msg = bg.switch("green", w.client(), URLS, "wrong", str(tmp_path / "h.csv"), verify_tries=1)
    assert not ok and "router refused (401" in msg and w.live == "blue"


def test_rollback_is_switching_back(tmp_path):
    w = World(live="green")
    ok, _ = bg.switch("blue", w.client(), URLS, TOKEN, str(tmp_path / "h.csv"), verify_tries=1)
    assert ok and w.live == "blue"


def test_switch_to_the_live_colour_does_nothing(tmp_path):
    ok, msg = bg.switch("blue", World().client(), URLS, TOKEN, str(tmp_path / "h.csv"))
    assert ok and "already live" in msg


def test_on_render_a_switch_is_saved_on_the_router_service(tmp_path):
    w = World()
    client = w.client()
    ok, msg = bg.switch("green", client, URLS, TOKEN, str(tmp_path / "h.csv"), w.render_api(client), verify_tries=1)
    assert ok and w.env == {"ACTIVE_COLOR": "green"}
    assert w.deploys == [("router", None)]  # redeployed with its own image, to read ACTIVE_COLOR


# ---------- release on Render ----------

def test_release_puts_the_new_version_on_the_idle_colour_then_switches(tmp_path):
    w = World()
    client = w.client()
    history = str(tmp_path / "history.csv")
    ok, msg = bg.release(f"{IMAGE}:v3.1", client, w.render_api(client), URLS, TOKEN, history, pause=0)
    assert ok, msg
    assert w.deploys == [("green", f"{IMAGE}:v3.1"), ("router", None)]
    assert w.live == "green" and w.tags == {"blue": "v3.0", "green": "v3.1"} and w.env == {"ACTIVE_COLOR": "green"}
    assert ",blue,green,v3.1," in open(history).read()


def test_the_next_release_goes_to_the_other_colour(tmp_path):
    w = World(live="green")
    client = w.client()
    ok, _ = bg.release(f"{IMAGE}:v3.2", client, w.render_api(client), URLS, TOKEN, str(tmp_path / "h.csv"), pause=0)
    assert ok and w.deploys[0] == ("blue", f"{IMAGE}:v3.2") and w.live == "blue"


def test_a_failed_deploy_leaves_the_live_colour_untouched(tmp_path):
    w = World(failing={"green": "update_failed"})
    client = w.client()
    ok, msg = bg.release(f"{IMAGE}:v3.1", client, w.render_api(client), URLS, TOKEN, str(tmp_path / "h.csv"), pause=0)
    assert not ok and "update_failed" in msg and "blue stays live" in msg
    assert w.live == "blue" and w.env == {} and w.deploys == [("green", f"{IMAGE}:v3.1")]


def test_a_new_version_that_fails_its_checks_gets_no_traffic(tmp_path):
    w = World(broken={"green"})
    client = w.client()
    ok, msg = bg.release(f"{IMAGE}:v3.1", client, w.render_api(client), URLS, TOKEN, str(tmp_path / "h.csv"),
                         check_tries=2, pause=0)
    assert not ok and "green gets no traffic" in msg and w.live == "blue" and w.env == {}


def test_the_idle_colour_must_really_run_the_new_image(tmp_path):
    w = World(ignore_image=True)  # Render says live, but green still runs v3.0
    client = w.client()
    ok, msg = bg.release(f"{IMAGE}:v3.1", client, w.render_api(client), URLS, TOKEN, str(tmp_path / "h.csv"),
                         check_tries=1, pause=0)
    assert not ok and "reports image v3.0, not the v3.1" in msg and w.live == "blue"


def test_waiting_for_a_deploy_follows_render_until_live(monkeypatch):
    states = iter(["build_in_progress", "update_in_progress", "live"])

    def handler(request):
        return httpx.Response(200, json={"id": "dep-1", "status": next(states)})

    api = bg.Render("k", {"blue": "srv-blue"}, httpx.Client(transport=httpx.MockTransport(handler)), poll_seconds=0)
    api.wait_live("blue", "dep-1")
    with pytest.raises(StopIteration):
        next(states)  # all three states were read


def test_image_tags():
    assert bg.tag_of(f"{IMAGE}:v3.1") == "v3.1"
    assert bg.tag_of("localhost:5000/crop") == "latest"
    assert bg.other("blue") == "green" and bg.other("green") == "blue"


def test_the_compose_file_is_valid_and_runs_blue_green_and_the_router():
    """deploy/blue-green/docker-compose.yml must parse and describe the three services (it was once
    replaced by an unrelated file, and once had a line YAML could not read)."""
    import yaml

    with open("deploy/blue-green/docker-compose.yml") as f:
        services = yaml.safe_load(f)["services"]
    assert set(services) == {"blue", "green", "router"}
    assert services["blue"]["environment"]["DEPLOY_COLOR"] == "blue"
    assert services["green"]["environment"]["DEPLOY_COLOR"] == "green"
    env = services["router"]["environment"]
    assert env["BLUE_URL"] == "http://blue:8000" and env["GREEN_URL"] == "http://green:8000"
    assert {"ROUTER_ADMIN_TOKEN", "RBAC_USERS", "SESSION_SECRET", "AUDIT_FILE"} <= set(env)


# ---------- a release keeps the live model ----------

def test_live_tag_is_the_image_the_live_colour_runs():
    w = World(live="green")
    w.tags["green"] = "retrain-3"
    assert bg.live_tag(w.client(), URLS) == "retrain-3"


def test_live_tag_is_none_when_the_router_cannot_be_reached():
    def down(request):
        raise httpx.ConnectError("asleep")

    assert bg.live_tag(httpx.Client(transport=httpx.MockTransport(down)), URLS) is None


def test_the_live_tag_command_prints_the_tag_or_fails(monkeypatch, capsys):
    w = World()
    w.tags["blue"] = "v2.6"
    monkeypatch.setattr(bg, "URLS", URLS)
    real_client = httpx.Client  # kept before it is replaced below; main() closes each client it gets
    monkeypatch.setattr(bg.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(w.handler)))
    assert bg.main(["live-tag"]) == 0 and capsys.readouterr().out == "v2.6\n"
    monkeypatch.setattr(bg, "live_tag", lambda client, urls=URLS: None)
    assert bg.main(["live-tag"]) == 1 and capsys.readouterr().out == ""


def test_the_release_workflow_ships_code_with_the_live_model():
    """A tag builds the new code with the model copied from the live image, checks the image serves
    exactly that model, and refuses to release (rather than retrain) if the live image is unknown."""
    import yaml

    with open(".github/workflows/release.yml") as f:
        steps = yaml.safe_load(f)["jobs"]["image"]["steps"]
    run = {s.get("name"): s.get("run", "") for s in steps}
    copy = run["Copy the model out of the live image"]
    assert "python -m src.blue_green live-tag" in copy and "exit 1" in copy
    assert "/app/models/model.pkl" in copy and "/app/models/best_run.json" in copy
    assert "FILE=Dockerfile.pretrained" in run["Build the image"]
    assert "the image does not serve the live model" in run["Check it starts and answers before it is pushed"]
    with open("Dockerfile.pretrained") as f:
        assert "COPY models/model.pkl models/best_run.json models/" in f.read()
    with open(".dockerignore") as f:
        ignore = f.read().split()
    assert "!models/model.pkl" in ignore and "!models/best_run.json" in ignore
