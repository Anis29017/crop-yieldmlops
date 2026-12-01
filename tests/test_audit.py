"""Tests for the audit trail (src/audit.py) and where it is written: the operations page, the
router's token switch and the release tool.

The local file store is tested directly; GitHub is a stand-in (httpx MockTransport) that answers
like the contents API. The operations page is the real router app (fixture from test_rbac).
"""

import base64
import json

import httpx
import pytest

from src import audit, blue_green, router
from tests.test_rbac import Upstreams, sign_in, site  # noqa: F401  (site is a fixture)


def local(tmp_path):
    return audit.LocalStore(str(tmp_path / "trail.jsonl"))


def write_three(store):
    for who, action in (("adeena", "sign in"), ("adeena", "switch"), ("vera", "switch")):
        assert audit.record(who, action, "ok", where=store)


# ---------- the chain ----------

def test_lines_are_chained_and_the_chain_verifies(tmp_path):
    s = local(tmp_path)
    write_three(s)
    lines = [json.loads(x) for x in s.read()[0].splitlines()]
    assert lines[0]["prev"] == audit.GENESIS
    assert [b["prev"] for b in lines[1:]] == [a["hash"] for a in lines[:-1]]
    assert audit.verify_text(s.read()[0]) == []


def test_a_changed_line_is_found(tmp_path):
    s = local(tmp_path)
    write_three(s)
    text = s.read()[0].replace('"actor": "vera"', '"actor": "adeena"')  # someone blames another person
    assert audit.verify_text(text) == ["line 3: its content was changed after it was written"]


def test_a_removed_or_moved_line_is_found(tmp_path):
    s = local(tmp_path)
    write_three(s)
    lines = s.read()[0].splitlines()
    assert "line 2: does not follow line 1" in audit.verify_text("\n".join([lines[0], lines[2]]))[0]
    assert audit.verify_text("\n".join([lines[1], lines[0], lines[2]]))


def test_a_record_that_cannot_be_written_never_stops_the_action(capsys):
    class Down:
        def read(self):
            raise httpx.ConnectError("GitHub is down")

    assert audit.record("adeena", "switch", "ok", where=Down()) is None
    assert "NOT RECORDED (GitHub is down)" in capsys.readouterr().err


# ---------- GitHub ----------

class FakeGitHub:
    """The contents API for one file on one branch; `conflicts` writes are refused as if someone
    else wrote first."""

    def __init__(self, branch_exists=False, conflicts=0):
        self.branch_exists, self.conflicts = branch_exists, conflicts
        self.text, self.sha, self.commits = None, None, []

    def handler(self, request):
        p = request.url.path.replace("/repos/owner/repo", "")
        assert request.headers["Authorization"] == "Bearer gh-token"
        if p == "/git/ref/heads/audit-log":
            return httpx.Response(200 if self.branch_exists else 404, json={"object": {"sha": "b1"}})
        if p == "":
            return httpx.Response(200, json={"default_branch": "main"})
        if p == "/git/ref/heads/main":
            return httpx.Response(200, json={"object": {"sha": "m1"}})
        if p == "/git/refs":
            self.branch_exists = True
            return httpx.Response(201, json={})
        if p == f"/contents/{audit.PATH}" and request.method == "GET":
            assert request.url.params["ref"] == "audit-log"
            if self.text is None:
                return httpx.Response(404)
            return httpx.Response(200, json={"content": base64.b64encode(self.text.encode()).decode(), "sha": self.sha})
        if p == f"/contents/{audit.PATH}" and request.method == "PUT":
            body = json.loads(request.content)
            if self.conflicts:
                self.conflicts -= 1
                self.sha = f"s{len(self.commits)}x"  # someone else's write moved the file on
                return httpx.Response(409)
            assert body["branch"] == "audit-log" and body.get("sha") == self.sha
            assert body["author"] == body["committer"] == audit.COMMIT_AUTHOR  # not the key owner's name
            self.text = base64.b64decode(body["content"]).decode()
            self.sha = f"s{len(self.commits) + 1}"
            self.commits.append(body["message"])
            return httpx.Response(200, json={})
        return httpx.Response(404)

    def store(self):
        return audit.GitHubStore("owner/repo", "gh-token", client=httpx.Client(transport=httpx.MockTransport(self.handler)))


def test_the_first_line_creates_the_audit_branch_and_file():
    gh = FakeGitHub()
    line = audit.record("adeena", "sign in", "ok", where=gh.store())
    assert line and gh.branch_exists and gh.commits == ["audit: adeena sign in  -> ok"]
    assert json.loads(gh.text)["actor"] == "adeena"


def test_each_line_is_a_commit_and_the_chain_holds_on_github():
    gh = FakeGitHub(branch_exists=True)
    write_three(gh.store())
    assert len(gh.commits) == 3 and audit.verify_text(gh.text) == []


def test_when_someone_else_writes_first_the_line_is_added_after_theirs():
    gh = FakeGitHub(branch_exists=True)
    audit.record("adeena", "sign in", "ok", where=gh.store())
    gh.conflicts = 1
    assert audit.record("vera", "sign in", "ok", where=gh.store())
    assert len(gh.text.splitlines()) == 2 and audit.verify_text(gh.text) == []


# ---------- where it is written ----------

def trail():
    lines, problems = audit.recent(100)
    assert problems == []
    return [(r["actor"], r["action"], r["result"]) for r in reversed(lines)]


def test_the_operations_page_records_sign_ins_refusals_and_switches(site):  # noqa: F811
    client, _ = site
    client.post("/admin/login", data={"username": "adeena", "password": "guess"})
    sign_in(client, "vera")
    client.post("/admin/switch", data={"color": "green"})          # a viewer may not
    client.post("/admin/logout")
    sign_in(client, "adeena")
    client.post("/admin/switch", data={"color": "green"})
    assert trail() == [("adeena", "sign in", "refused"), ("vera", "sign in", "ok"),
                       ("vera", "switch", "denied (403)"), ("vera", "sign out", "ok"),
                       ("adeena", "sign in", "ok"), ("adeena", "switch", "ok")]
    switch = audit.recent(1)[0][0]
    assert switch["target"] == "blue->green" and switch["role"] == "admin" and switch["source"] == "operations page"


def test_operators_and_admins_read_the_trail_on_the_page_viewers_do_not(site):  # noqa: F811
    client, _ = site
    sign_in(client, "vera")
    assert "Audit trail" not in client.get("/admin").text
    client.post("/admin/logout")
    sign_in(client, "omar")
    page = client.get("/admin").text
    assert "Audit trail (newest 15)" in page and "chain intact" in page and "omar" in page


def test_a_failed_audit_write_is_shown_on_the_page(site, monkeypatch):  # noqa: F811
    client, _ = site
    sign_in(client, "adeena")
    monkeypatch.setattr(audit, "record", lambda *a, **k: None)
    r = client.post("/admin/switch", data={"color": "green"})
    assert "Switched: blue -&gt; green" in r.text and "NOT written to the audit trail" in r.text


def test_the_router_token_switch_records_who_it_was_for(site, monkeypatch):  # noqa: F811
    client, _ = site
    monkeypatch.setenv("ROUTER_ADMIN_TOKEN", "tok")
    client.post("/router/switch", json={"color": "green"}, headers={"X-Admin-Token": "bad", "X-Actor": "mallory"})
    client.post("/router/switch", json={"color": "green"}, headers={"X-Admin-Token": "tok", "X-Actor": "Anis29017"})
    assert trail() == [("mallory", "switch", "refused (401)"), ("Anis29017", "switch", "ok")]
    assert audit.recent(1)[0][0]["source"] == "router token" and router.app.state.active == "green"


def test_the_release_tool_says_who_it_acts_for(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.headers.get("X-Actor"))
        return httpx.Response(200, json={})

    monkeypatch.setenv("GITHUB_ACTOR", "Anis29017")
    blue_green._tell_router("green", httpx.Client(transport=httpx.MockTransport(handler)), {"router": "http://r"}, "t")
    monkeypatch.setenv("AUDIT_ACTOR", "adeena")
    blue_green._tell_router("blue", httpx.Client(transport=httpx.MockTransport(handler)), {"router": "http://r"}, "t")
    assert seen == ["Anis29017", "adeena"]


def test_the_commands_record_show_and_verify(capsys):
    assert audit.main(["record", "--actor", "Anis29017", "--action", "release", "--result", "success",
                       "--target", "v2.3", "--source", "release workflow run 7"]) == 0
    assert audit.main(["show"]) == 0
    out = capsys.readouterr().out
    assert "Anis29017" in out and "v2.3" in out and "chain intact" in out
    assert audit.main(["verify"]) == 0


@pytest.mark.parametrize("bad", ["not json\n", '{"prev": "x", "hash": "y"}\n'])
def test_verify_fails_on_a_damaged_file(tmp_path, monkeypatch, bad):
    path = tmp_path / "damaged.jsonl"
    path.write_text(bad)
    monkeypatch.setenv("AUDIT_FILE", str(path))
    assert audit.main(["verify"]) == 1
