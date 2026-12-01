"""Role-based access control (RBAC) for the operations page (src/admin.py, /admin on the router).

Forecasts stay open: /predict and /explain need no login. Operations need one, and what a person
may do depends on their role:

  role       may
  viewer     see which colour is live and what each colour runs (image, model, data, code)
  operator   the above, run the checks (/health and a real forecast) on both colours, and read the
             audit trail (src/audit.py)
  admin      the above, switch the live colour (this is also the rollback), and see the users

The rule is checked on the server for every request (allowed()), not only by hiding buttons.

Users live in the RBAC_USERS environment variable (on Render: a setting of the router service; a
file there would be wiped on every restart). It is JSON, one entry per person, with the password
stored only as a salted PBKDF2-SHA256 hash, never as the password itself:
  {"adeena": {"role": "admin", "password": "pbkdf2_sha256$600000$<salt>$<hash>"}, ...}

A signed-in person gets a cookie that says who they are and until when, signed with
SESSION_SECRET (HMAC-SHA256), so it cannot be changed or made up without the secret. The role is
looked up again on every request, so changing someone's role takes effect at once.

Commands:
  python -m src.rbac user NAME ROLE    asks for a password, prints the entry to add to RBAC_USERS
"""

import argparse
import base64
import getpass
import hashlib
import hmac
import json
import os
import secrets
import sys
import time

ROLES = ("viewer", "operator", "admin")
# action -> roles that may do it
PERMISSIONS = {
    "view_status": {"viewer", "operator", "admin"},
    "run_checks": {"operator", "admin"},
    "view_audit": {"operator", "admin"},
    "switch": {"admin"},
    "view_users": {"admin"},
}
ITERATIONS = 600_000         # PBKDF2-SHA256 rounds (the OWASP figure for this hash)
SESSION_HOURS = 8
COOKIE = "session"
# compared against when the user name is unknown, so a wrong name takes as long as a wrong password
_DUMMY = "pbkdf2_sha256$1000$00$" + "0" * 64


def allowed(role, action):
    return role in PERMISSIONS.get(action, set())


# ---------- passwords ----------

def hash_password(password, iterations=ITERATIONS, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), iterations).hex()
    return f"pbkdf2_sha256${iterations}${salt}${digest}"


def verify_password(password, stored):
    try:
        scheme, iterations, salt, digest = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        mine = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(iterations)).hex()
    except (ValueError, AttributeError):
        return False
    return hmac.compare_digest(mine, digest)


# ---------- users ----------

def users(raw=None):
    """{name: {"role", "password"}} from RBAC_USERS; entries with an unknown role are left out."""
    raw = os.getenv("RBAC_USERS", "") if raw is None else raw
    if not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return {name: u for name, u in data.items()
            if isinstance(u, dict) and u.get("role") in ROLES and isinstance(u.get("password"), str)}


def authenticate(name, password, table=None):
    """The user's role if the name and password are right, else None."""
    table = users() if table is None else table
    user = table.get(name)
    ok = verify_password(password, user["password"] if user else _DUMMY)
    return user["role"] if user and ok else None


# ---------- sessions ----------

def _secret():
    return os.getenv("SESSION_SECRET", "")


def _sign(payload, secret):
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()


def make_session(name, secret=None, now=None, hours=SESSION_HOURS):
    secret = secret or _secret()
    expires = int((now or time.time()) + hours * 3600)
    payload = base64.urlsafe_b64encode(json.dumps({"u": name, "exp": expires}).encode()).decode()
    return f"{payload}.{_sign(payload, secret)}"


def read_session(cookie, secret=None, now=None, table=None):
    """(name, role) for a valid, unexpired session of a user who still exists, else None."""
    secret = secret or _secret()
    if not cookie or not secret or "." not in cookie:
        return None
    payload, signature = cookie.rsplit(".", 1)
    if not hmac.compare_digest(_sign(payload, secret), signature):
        return None
    try:
        data = json.loads(base64.urlsafe_b64decode(payload.encode()))
    except ValueError:
        return None
    if data.get("exp", 0) < (now or time.time()):
        return None
    user = (users() if table is None else table).get(data.get("u"))
    return (data["u"], user["role"]) if user else None


def enabled():
    """The operations page works only when both users and the session secret are set."""
    return bool(users()) and bool(_secret())


def main(argv=None):
    ap = argparse.ArgumentParser(description="RBAC: make a user entry for RBAC_USERS")
    sub = ap.add_subparsers(dest="command", required=True)
    u = sub.add_parser("user", help="ask for a password and print the entry to add to RBAC_USERS")
    u.add_argument("name")
    u.add_argument("role", choices=ROLES)
    args = ap.parse_args(argv)
    password = getpass.getpass(f"Password for {args.name}: ")
    if password != getpass.getpass("Again: "):
        print("The two passwords differ; nothing printed.")
        return 1
    if len(password) < 10:
        print("Use at least 10 characters; nothing printed.")
        return 1
    print(json.dumps({args.name: {"role": args.role, "password": hash_password(password)}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
