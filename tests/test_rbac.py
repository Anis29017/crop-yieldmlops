"""Tests for roles and sign-in (src/rbac.py) and the operations page on the router (src/admin.py).

The router is the real app. Blue, green and the Render API are stand-ins (httpx MockTransport)
that answer like the real ones; the users are made here with real password hashes.
"""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from src import admin, rbac, router

FAST = 1000  # PBKDF2 rounds for test users only, so the tests run fast; real users get rbac.ITERATIONS
PASSWORDS = {"vera": "viewer-pass-1", "omar": "operator-pass-1", "adeena": "admin-pass-12"}
USERS = {name: {"role": role, "password": rbac.hash_password(PASSWORDS[name], FAST)}
         for name, role in (("vera", "viewer"), ("omar", "operator"), ("adeena", "admin"))}


# ---------- rbac ----------

def test_passwords_are_stored_only_as_salted_hashes():
    a, b = rbac.hash_password("same password", FAST), rbac.hash_password("same password", FAST)
    assert a != b and "same password" not in a  # a new salt each time
    assert rbac.verify_password("same password", a) and not rbac.verify_password("other", a)
    assert not rbac.verify_password("x", "not a hash")


def test_each_role_may_do_only_its_own_actions():
    assert [r for r in rbac.ROLES if rbac.allowed(r, "view_status")] == ["viewer", "operator", "admin"]
    assert [r for r in rbac.ROLES if rbac.allowed(r, "run_checks")] == ["operator", "admin"]
    assert [r for r in rbac.ROLES if rbac.allowed(r, "switch")] == ["admin"]
    assert not rbac.allowed("guest", "view_status") and not rbac.allowed("admin", "delete everything")


def test_users_with_an_unknown_role_or_broken_json_are_ignored():
    raw = json.dumps({**USERS, "eve": {"role": "superuser", "password": USERS["vera"]["password"]}})
    assert set(rbac.users(raw)) == {"vera", "omar", "adeena"}
    assert rbac.users("{not json") == {} and rbac.users("") == {}


def test_sign_in_needs_the_right_name_and_password():
    assert rbac.authenticate("adeena", "admin-pass-12", USERS) == "admin"
    assert rbac.authenticate("adeena", "wrong", USERS) is None
    assert rbac.authenticate("nobody", "admin-pass-12", USERS) is None


def test_a_session_cannot_be_changed_made_up_or_used_after_it_expires():
    s = rbac.make_session("vera", "secret", now=1000)
    assert rbac.read_session(s, "secret", now=1001, table=USERS) == ("vera", "viewer")
    payload, sig = s.rsplit(".", 1)
    forged = rbac.make_session("adeena", "guessed-secret", now=1000)
    assert rbac.read_session(forged, "secret", now=1001, table=USERS) is None       # wrong secret
    assert rbac.read_session(payload + "." + "0" * 64, "secret", now=1001, table=USERS) is None
    assert rbac.read_session(s, "secret", now=1000 + 9 * 3600, table=USERS) is None  # after 8 hours
    assert rbac.read_session(s, "secret", now=1001, table={}) is None                # user removed


def test_a_role_change_applies_to_an_existing_session():
    s = rbac.make_session("vera", "secret", now=1000)
    promoted = {**USERS, "vera": {**USERS["vera"], "role": "operator"}}
    assert rbac.read_session(s, "secret", now=1001, table=promoted) == ("vera", "operator")


# ---------- the operations page ----------

class Upstreams:
    """Blue and green answering like the API; colours in `broken` fail /predict."""

    def __init__(self, broken=()):
        self.broken = set(broken)
        self.render = []  # Render API calls made (method, path, body)

    def handler(self, request):
        host, path = request.url.host, request.url.path
        if host == "api.render.com":
            self.render.append((request.method, path, request.content.decode()))
            return httpx.Response(201, json={"id": "dep-1", "status": "created"})
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/predict":
            if host in self.broken:
                return httpx.Response(503, text="model file missing")
            return httpx.Response(200, json={"predicted_yield_t_ha": 3.647})
        if path == "/version":
            return httpx.Response(200, json={"image_tag": "v2.2" if host == "green" else "v2.1",
                                             "model_type": "lightgbm", "registered_version": 1,
                                             "data_version": "a1b9813dc42f", "git_commit": "1cc9d23"})
        return httpx.Response(404)


@pytest.fixture
def site(monkeypatch):
    """The router with users, a session secret and fake upstreams. Yields (client, upstreams)."""
    ups = Upstreams()
    transport = httpx.MockTransport(ups.handler)
    real_client = httpx.Client
    monkeypatch.setattr(admin.httpx, "Client", lambda **kw: real_client(transport=transport))
    monkeypatch.setattr(router, "UPSTREAMS", {"blue": "http://blue", "green": "http://green"})
    monkeypatch.setattr(router, "ACTIVE_FILE", "")
    monkeypatch.setenv("RBAC_USERS", json.dumps(USERS))
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    for var in ("RENDER_API_KEY", "RENDER_ROUTER_ID"):
        monkeypatch.delenv(var, raising=False)
    router.app.state.active = "blue"
    router.app.state.client = httpx.AsyncClient(transport=transport)
    try:
        yield TestClient(router.app), ups
    finally:
        router.app.state.client = None
        router.app.state.active = "blue"


def sign_in(client, name):
    r = client.post("/admin/login", data={"username": name, "password": PASSWORDS[name]}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/admin"
    return r


def test_the_page_is_off_until_users_and_a_secret_are_set(site, monkeypatch):
    client, _ = site
    monkeypatch.delenv("SESSION_SECRET")
    assert "Operations page is off" in client.get("/admin").text


def test_without_signing_in_you_only_get_the_sign_in_form(site):
    client, _ = site
    r = client.get("/admin", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/admin/login"
    assert client.post("/admin/switch", data={"color": "green"}, follow_redirects=False).headers["location"] == "/admin/login"
    assert router.app.state.active == "blue"


def test_a_wrong_password_does_not_sign_in(site):
    client, _ = site
    r = client.post("/admin/login", data={"username": "adeena", "password": "nope"}, follow_redirects=False)
    assert "/admin/login?msg=" in r.headers["location"] and rbac.COOKIE not in r.cookies


def test_the_cookie_is_only_for_admin_pages_and_not_readable_by_scripts(site):
    client, _ = site
    cookie = sign_in(client, "vera").headers["set-cookie"]
    assert "Path=/admin" in cookie and "HttpOnly" in cookie and "SameSite=strict" in cookie


def test_a_viewer_sees_the_deployment_but_no_buttons_and_is_refused_if_it_tries(site):
    client, _ = site
    sign_in(client, "vera")
    page = client.get("/admin").text
    assert "Live colour: blue" in page and "v2.1" in page and "v2.2" in page and "a1b9813dc42f" in page
    assert "Check both colours" not in page and "Switch to green" not in page and "<h2>Users</h2>" not in page
    assert client.post("/admin/checks").status_code == 403
    assert client.post("/admin/switch", data={"color": "green"}).status_code == 403
    assert router.app.state.active == "blue"


def test_an_operator_can_run_the_checks_but_not_switch(site):
    client, ups = site
    ups.broken = {"green"}
    sign_in(client, "omar")
    page = client.get("/admin").text
    assert "Check both colours" in page and "Switch to green" not in page
    result = client.post("/admin/checks").text
    assert "blue: ready" in result and "green: NOT ready: /predict answered 503" in result
    assert client.post("/admin/switch", data={"color": "green"}).status_code == 403


def test_an_admin_switches_after_the_checks_and_can_roll_back(site):
    client, _ = site
    sign_in(client, "adeena")
    page = client.get("/admin").text
    assert "Switch to green" in page and "<h2>Users</h2>" in page and "omar" in page
    assert "pbkdf2" not in page  # password hashes are never shown
    r = client.post("/admin/switch", data={"color": "green"})
    assert "Switched: blue -&gt; green" in r.text and router.app.state.active == "green"
    assert client.get("/health").headers["X-Deploy-Color"] == "green"
    client.post("/admin/switch", data={"color": "blue"})  # the rollback
    assert router.app.state.active == "blue"


def test_a_colour_that_fails_its_checks_never_gets_traffic(site):
    client, ups = site
    ups.broken = {"green"}
    sign_in(client, "adeena")
    r = client.post("/admin/switch", data={"color": "green"})
    assert "NOT switched: green failed its checks" in r.text and router.app.state.active == "blue"


def test_on_render_a_switch_from_the_page_is_saved_on_the_router_service(site, monkeypatch):
    client, ups = site
    monkeypatch.setenv("RENDER_API_KEY", "rnd-key")
    monkeypatch.setenv("RENDER_ROUTER_ID", "srv-router")
    sign_in(client, "adeena")
    r = client.post("/admin/switch", data={"color": "green"})
    assert "Saved on Render" in r.text
    assert ups.render == [("PUT", "/v1/services/srv-router/env-vars/ACTIVE_COLOR", '{"value":"green"}'),
                          ("POST", "/v1/services/srv-router/deploys", "{}")]


def test_admin_pages_are_answered_by_the_router_and_forecasts_stay_open(site):
    client, _ = site
    assert "Sign in" in client.get("/admin/login").text           # not forwarded to blue
    r = client.get("/health")                                     # forwarded, no login needed
    assert r.status_code == 200 and r.headers["X-Deploy-Color"] == "blue"


def test_the_sign_in_cookie_is_never_passed_on_to_blue_or_green(site):
    client, ups = site
    seen = []

    def upstream(request):
        seen.append(request.headers.get("cookie"))
        return httpx.Response(200, json={"status": "ok"})

    router.app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    client.get("/health", headers={"Cookie": f"{rbac.COOKIE}=abc"})
    assert seen == [None]


def test_the_user_command_prints_an_entry_with_a_hash(monkeypatch, capsys):
    monkeypatch.setattr(rbac.getpass, "getpass", lambda prompt="": "a long password")
    assert rbac.main(["user", "saadan", "operator"]) == 0
    entry = json.loads(capsys.readouterr().out)
    assert entry["saadan"]["role"] == "operator" and rbac.verify_password("a long password", entry["saadan"]["password"])
