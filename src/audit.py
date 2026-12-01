"""Audit trail: who did what to the live service, and when, in a record that cannot be quietly changed.

Recorded (one line each):
  operations page (src/admin.py)  sign-ins (also failed ones), sign-outs, checks, switches, and
                                  every action a role was refused (403)
  router token (src/router.py)    switches through POST /router/switch, and refused tokens
  release workflow                each release / rollback / status run and how it ended
                                  (.github/workflows/release.yml)

Where: a file of JSON lines, audit/audit_log.jsonl, on its own branch of the repository
(audit-log), written through the GitHub API, so it survives restarts (Render wipes files) and
anyone with the repository can read it, with every line a commit. Without a GitHub token (local
runs and tests) the lines go to a local file instead (AUDIT_FILE).

Chained: every line holds the SHA-256 of the line before it ("prev") and of itself ("hash"), so
an edited, removed or reordered line breaks the chain from that point on. `verify` finds it.

A record that cannot be written never stops the action itself (an outage of GitHub must not stop a
rollback); the failure is printed to the service log and shown on the operations page.

Settings:
  AUDIT_GITHUB_TOKEN (or GITHUB_TOKEN in a workflow)   may write the repository's contents
  AUDIT_REPO (or GITHUB_REPOSITORY in a workflow)      e.g. Anis29017/crop-yieldmlops
  AUDIT_BRANCH                                         default audit-log
  AUDIT_FILE                                           local file, default deploy/blue-green/state/audit_log.jsonl

Commands:
  python -m src.audit show [-n 20]      the newest lines
  python -m src.audit verify            check the whole chain
  python -m src.audit record --actor A --action B --result C [--target T] [--detail D] [--source S]
"""

import argparse
import base64
import hashlib
import json
import os
import sys
import threading
from datetime import datetime, timezone

import httpx

PATH = "audit/audit_log.jsonl"
FIELDS = ["time_utc", "actor", "role", "source", "action", "target", "result", "detail", "ip"]
GENESIS = "0" * 64  # "prev" of the first line
# The name on every audit commit. Without it GitHub puts the name of whoever owns the key the
# router writes with (a team member), although the person who acted is the "actor" inside the line.
COMMIT_AUTHOR = {"name": "crop-yield audit", "email": "audit@crop-yield-mlops.invalid"}
_lock = threading.Lock()  # one write at a time from this process


def line_hash(prev, record):
    body = json.dumps({k: record.get(k, "") for k in FIELDS}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256((prev + body).encode()).hexdigest()


def chain(text, record):
    """`text` with `record` added as a new chained line."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    prev = json.loads(lines[-1])["hash"] if lines else GENESIS
    full = {k: record.get(k, "") for k in FIELDS}
    full["prev"], full["hash"] = prev, line_hash(prev, full)
    return "".join(ln + "\n" for ln in lines) + json.dumps(full, ensure_ascii=False) + "\n", full


def verify_text(text):
    """Problems in the chain (empty list = every line is as it was written, in its order)."""
    problems, prev = [], GENESIS
    for n, ln in enumerate((ln for ln in text.splitlines() if ln.strip()), start=1):
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError:
            problems.append(f"line {n}: not a JSON line")
            break
        if rec.get("prev") != prev:
            problems.append(f"line {n}: does not follow line {n - 1} (a line was removed, added or moved)")
        if rec.get("hash") != line_hash(rec.get("prev", ""), rec):
            problems.append(f"line {n}: its content was changed after it was written")
        prev = rec.get("hash", "")
    return problems


# ---------- where the lines are kept ----------

class LocalStore:
    def __init__(self, path):
        self.path = path

    def read(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                return f.read(), None
        except FileNotFoundError:
            return "", None

    def write(self, text, version, message):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(text)
        return True

    def where(self):
        return self.path


class GitHubStore:
    """The file on its own branch, through the GitHub contents API."""

    API = "https://api.github.com"

    def __init__(self, repo, token, branch="audit-log", client=None):
        self.repo, self.branch = repo, branch
        self.client = client or httpx.Client(timeout=30)
        self.headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                        "X-GitHub-Api-Version": "2022-11-28"}

    def _url(self, path):
        return f"{self.API}/repos/{self.repo}" + (f"/{path}" if path else "")

    def _ensure_branch(self):
        """Create the audit branch from the default branch the first time."""
        r = self.client.get(self._url(f"git/ref/heads/{self.branch}"), headers=self.headers)
        if r.status_code == 200:
            return
        default = self.client.get(self._url(""), headers=self.headers).json()["default_branch"]
        sha = self.client.get(self._url(f"git/ref/heads/{default}"), headers=self.headers).json()["object"]["sha"]
        made = self.client.post(self._url("git/refs"), headers=self.headers,
                                json={"ref": f"refs/heads/{self.branch}", "sha": sha})
        if made.status_code not in (201, 422):  # 422: made at the same moment by someone else
            made.raise_for_status()

    def read(self):
        r = self.client.get(self._url(f"contents/{PATH}"), headers=self.headers, params={"ref": self.branch})
        if r.status_code == 404:
            return "", None
        r.raise_for_status()
        body = r.json()
        return base64.b64decode(body["content"]).decode("utf-8"), body["sha"]

    def write(self, text, version, message):
        """False if the file changed since it was read (someone else wrote first): read again and retry."""
        payload = {"message": message, "branch": self.branch,
                   "content": base64.b64encode(text.encode("utf-8")).decode(),
                   "author": COMMIT_AUTHOR, "committer": COMMIT_AUTHOR}
        if version:
            payload["sha"] = version
        r = self.client.put(self._url(f"contents/{PATH}"), headers=self.headers, json=payload)
        if r.status_code in (409, 422):
            return False
        r.raise_for_status()
        return True

    def where(self):
        return f"github.com/{self.repo}/blob/{self.branch}/{PATH}"


def store():
    token = os.getenv("AUDIT_GITHUB_TOKEN") or os.getenv("GITHUB_TOKEN", "")
    repo = os.getenv("AUDIT_REPO") or os.getenv("GITHUB_REPOSITORY", "")
    if token and repo:
        return GitHubStore(repo, token, os.getenv("AUDIT_BRANCH", "audit-log"))
    return LocalStore(os.getenv("AUDIT_FILE", "deploy/blue-green/state/audit_log.jsonl"))


# ---------- writing and reading ----------

def record(actor, action, result, target="", detail="", role="", source="", ip="", where=None, tries=3):
    """Add one line. Returns the line written, or None if it could not be written (the reason is
    printed; the caller carries on)."""
    rec = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "actor": actor, "role": role,
           "source": source, "action": action, "target": target, "result": result, "detail": detail[:500],
           "ip": ip}
    s = where or store()
    try:
        with _lock:
            for _ in range(tries):
                text, version = s.read()
                if version is None and isinstance(s, GitHubStore) and not text:
                    s._ensure_branch()
                new_text, line = chain(text, rec)
                if s.write(new_text, version, f"audit: {actor} {action} {target} -> {result}"[:120]):
                    return line
        print(f"[audit] NOT RECORDED (someone else kept writing): {rec}", file=sys.stderr, flush=True)
    except (httpx.HTTPError, OSError, ValueError, KeyError) as e:
        print(f"[audit] NOT RECORDED ({e}): {rec}", file=sys.stderr, flush=True)
    return None


def recent(n=20, where=None):
    """The newest n lines, newest first, and whether the whole chain is intact.
    Returns (lines, problems); lines is None if the trail could not be read."""
    s = where or store()
    try:
        text, _ = s.read()
    except (httpx.HTTPError, OSError, ValueError, KeyError) as e:
        return None, [f"could not read the audit trail: {e}"]
    lines = []
    for ln in text.splitlines():
        try:
            lines.append(json.loads(ln))
        except json.JSONDecodeError:
            continue  # reported by verify_text
    return list(reversed(lines[-n:])), verify_text(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Audit trail: record, show and verify")
    sub = ap.add_subparsers(dest="command", required=True)
    show = sub.add_parser("show", help="the newest lines")
    show.add_argument("-n", type=int, default=20)
    sub.add_parser("verify", help="check the whole chain")
    rec = sub.add_parser("record", help="add one line (used by the release workflow)")
    for f in ("actor", "action", "result"):
        rec.add_argument(f"--{f}", required=True)
    for f in ("target", "detail", "role", "source"):
        rec.add_argument(f"--{f}", default="")
    args = ap.parse_args(argv)
    s = store()
    if args.command == "record":
        line = record(args.actor, args.action, args.result, args.target, args.detail, args.role, args.source, where=s)
        print(f"Recorded in {s.where()}" if line else "NOT recorded (see the message above)")
        return 0 if line else 1
    lines, problems = recent(args.n if args.command == "show" else 10**9, where=s)
    if lines is None:
        print(problems[0])
        return 1
    if args.command == "show":
        for r in lines:
            g = {k: str(r.get(k, "")) for k in FIELDS}
            print(f"{g['time_utc']}  {g['actor']:12s} {g['role']:9s} {g['action']:12s} {g['target']:8s} "
                  f"{g['result']}  {g['detail'][:80]}")
    print(f"{s.where()}: {'chain intact' if not problems else 'CHAIN BROKEN: ' + '; '.join(problems)}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
