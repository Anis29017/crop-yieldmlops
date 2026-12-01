"""Operations page on the router (/admin): sign in, see the deployment, and act by role (src/rbac.py).

  /admin            what is live, what each colour runs; buttons for what your role may do
  /admin/login      sign in (GET: the form, POST: check the name and password)
  /admin/logout     sign out
  /admin/checks     operator, admin: /health and a real forecast on both colours
  /admin/switch     admin: check the other colour, then send all traffic to it (also the rollback)

Every action checks the role on the server (rbac.allowed); a button that is not shown is also
refused if called directly (403). The switch uses the same checks as a release
(src/blue_green.check); on Render it also saves the live colour on the router service
(ACTIVE_COLOR, through the Render API) and restarts the router, so the new colour is kept.

Needs on the router: RBAC_USERS and SESSION_SECRET (without them the page says it is off);
on Render also RENDER_API_KEY and RENDER_ROUTER_ID, so a switch made here survives a restart.
The sign-in cookie is sent only to /admin paths, so it never reaches blue or green.

Every sign-in (also a failed one), sign-out, check, switch and refused action is added to the
audit trail (src/audit.py); operators and admins see its newest lines here.
"""

import html
import os
from urllib.parse import parse_qs, quote

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool

from src import audit, blue_green, rbac

routes = APIRouter()
COOKIE_PATH = "/admin"
ROLE_TEXT = {
    "viewer": "see which colour is live and what each colour runs",
    "operator": "the above, run the checks on both colours, and read the audit trail",
    "admin": "the above, switch the live colour (also the rollback), and see the users",
}

STYLE = """
body{font-family:system-ui,Arial,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;color:#111;background:#fff}
table{border-collapse:collapse;width:100%;margin:8px 0 16px}th,td{border:1px solid #999;padding:6px 8px;text-align:left}
th{background:#eee}button{padding:6px 14px;cursor:pointer}.msg{border:1px solid #333;padding:8px;margin:12px 0;white-space:pre-wrap;word-break:break-word}
h1{font-size:1.4em}h2{font-size:1.1em;margin-top:24px}label{display:block;margin:8px 0 2px}input{padding:4px;width:240px}
"""


def _router():
    from src import router  # imported here: src.router imports this module
    return router


def page(title, body):
    return HTMLResponse(f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
                        f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
                        f"<title>{html.escape(title)}</title><style>{STYLE}</style></head><body>{body}</body></html>")


def who(request):
    """(name, role) of the signed-in person, or None."""
    return rbac.read_session(request.cookies.get(rbac.COOKIE))


async def form(request):
    return {k: v[0] for k, v in parse_qs((await request.body()).decode()).items()}


def ip(request):
    """The caller's address (Render passes it in X-Forwarded-For)."""
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "")


async def log(request, actor, action, result, target="", detail="", role=""):
    """Add a line to the audit trail; returns "" or a warning for the page if it was not written."""
    line = await run_in_threadpool(audit.record, actor, action, result, target, detail, role,
                                   "operations page", ip(request))
    return "" if line else "\n(Warning: this was NOT written to the audit trail; see the router's log.)"


def back(msg=""):
    return RedirectResponse(f"/admin?msg={quote(msg)}" if msg else "/admin", status_code=303)


def off():
    return page("Operations page is off",
                "<h1>Operations page is off</h1><p>Set RBAC_USERS and SESSION_SECRET on the router to turn it on.</p>")


async def denied(request, me, action, what):
    """Refuse (403) and record the attempt: `action` is the audit name, `what` the words for the page."""
    name, role = me
    await log(request, name, action, "denied (403)", role=role, detail=f"role {role} may not {what}")
    r = page("Not allowed", f"<h1>Not allowed</h1><p>{html.escape(name)} ({html.escape(role)}) may not "
             f"{html.escape(what)}.</p><p><a href='/admin'>Back</a></p>")
    r.status_code = 403
    return r


# ---------- sign in / out ----------

@routes.get("/admin/login")
def login_form(msg: str = ""):
    if not rbac.enabled():
        return off()
    note = f"<p class='msg'>{html.escape(msg)}</p>" if msg else ""
    return page("Sign in", f"<h1>Crop yield API: operations</h1>{note}<form method='post' action='/admin/login'>"
                "<label for='u'>User name</label><input id='u' name='username' autocomplete='username' required>"
                "<label for='p'>Password</label><input id='p' name='password' type='password' "
                "autocomplete='current-password' required><p><button>Sign in</button></p></form>")


@routes.post("/admin/login")
async def login(request: Request):
    if not rbac.enabled():
        return off()
    f = await form(request)
    name = f.get("username", "")
    role = await run_in_threadpool(rbac.authenticate, name, f.get("password", ""))
    if role is None:
        await log(request, name[:64], "sign in", "refused", detail="wrong user name or password")
        return RedirectResponse(f"/admin/login?msg={quote('Wrong user name or password.')}", status_code=303)
    await log(request, name, "sign in", "ok", role=role)
    r = back()
    secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    r.set_cookie(rbac.COOKIE, rbac.make_session(name), max_age=rbac.SESSION_HOURS * 3600, path=COOKIE_PATH,
                 httponly=True, secure=secure, samesite="strict")
    return r


@routes.post("/admin/logout")
async def logout(request: Request):
    me = who(request)
    if me:
        await log(request, me[0], "sign out", "ok", role=me[1])
    r = RedirectResponse("/admin/login", status_code=303)
    r.delete_cookie(rbac.COOKIE, path=COOKIE_PATH)
    return r


# ---------- the page ----------

async def versions():
    """/version of both colours (empty if a colour does not answer)."""
    out = {}
    for color, base in _router().UPSTREAMS.items():
        try:
            r = await _router()._client().get(f"{base}/version")
            out[color] = r.json() if r.status_code == 200 else {}
        except (httpx.HTTPError, ValueError):
            out[color] = {}
    return out


@routes.get("/admin")
async def dashboard(request: Request, msg: str = ""):
    if not rbac.enabled():
        return off()
    me = who(request)
    if me is None:
        return RedirectResponse("/admin/login", status_code=303)
    name, role = me
    live = request.app.state.active
    info = await versions()
    rows = "".join(
        f"<tr><td>{c}{' (live)' if c == live else ''}</td><td>{html.escape(str(v.get('image_tag')))}</td>"
        f"<td>{html.escape(str(v.get('model_type')))} v{html.escape(str(v.get('registered_version')))}</td>"
        f"<td>{html.escape(str(v.get('data_version')))}</td><td>{html.escape(str(v.get('git_commit'))[:12])}</td></tr>"
        for c, v in info.items())
    body = ["<h1>Crop yield API: operations</h1>",
            f"<form method='post' action='/admin/logout'>Signed in as <b>{html.escape(name)}</b> ({role}) "
            f"<button>Sign out</button></form>"]
    if msg:
        body.append(f"<pre class='msg'>{html.escape(msg)}</pre>")
    body.append(f"<h2>Live colour: {live}</h2><table><tr><th>Colour</th><th>Image</th><th>Model</th>"
                f"<th>Data version</th><th>Code</th></tr>{rows}</table>")
    if rbac.allowed(role, "run_checks"):
        body.append("<form method='post' action='/admin/checks'><button>Check both colours</button> "
                    "/health and a real forecast (Faisalabad wheat 2025) on blue and green</form>")
    if rbac.allowed(role, "switch"):
        idle = blue_green.other(live)
        body.append(f"<h2>Switch</h2><form method='post' action='/admin/switch'><input type='hidden' name='color' "
                    f"value='{idle}'><button>Switch to {idle}</button> {idle} is checked first; if it fails, "
                    f"{live} stays live. Switching back is the rollback.</form>")
    if rbac.allowed(role, "view_users"):
        users = "".join(f"<tr><td>{html.escape(n)}</td><td>{u['role']}</td></tr>" for n, u in sorted(rbac.users().items()))
        body.append(f"<h2>Users</h2><table><tr><th>User</th><th>Role</th></tr>{users}</table>")
    if rbac.allowed(role, "view_audit"):
        body.append(await audit_section())
    roles = "".join(f"<tr><td>{r}</td><td>{ROLE_TEXT[r]}</td></tr>" for r in rbac.ROLES)
    body.append(f"<h2>Roles</h2><table><tr><th>Role</th><th>May</th></tr>{roles}</table>")
    return page("Operations", "".join(body))


async def audit_section(n=15):
    lines, problems = await run_in_threadpool(audit.recent, n)
    if lines is None:
        return f"<h2>Audit trail</h2><p class='msg'>{html.escape(problems[0])}</p>"
    state = "chain intact: no line changed, removed or moved" if not problems else "CHAIN BROKEN: " + "; ".join(problems)
    rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(r.get(k, '')))}</td>"
                         for k in ("time_utc", "actor", "role", "source", "action", "target", "result")) + "</tr>"
        for r in lines)
    return (f"<h2>Audit trail (newest {n})</h2><p>{html.escape(state)}. Kept in "
            f"{html.escape(audit.store().where())}</p><table><tr><th>Time (UTC)</th><th>Who</th><th>Role</th>"
            f"<th>From</th><th>Action</th><th>Target</th><th>Result</th></tr>{rows}</table>")


# ---------- actions ----------

def _upstream_urls():
    return dict(_router().UPSTREAMS)


def _checks():
    with httpx.Client(timeout=blue_green.TIMEOUT) as client:
        return {c: blue_green.check(c, client, _upstream_urls()) for c in blue_green.COLORS}


@routes.post("/admin/checks")
async def run_checks(request: Request):
    me = who(request)
    if me is None:
        return RedirectResponse("/admin/login", status_code=303)
    if not rbac.allowed(me[1], "run_checks"):
        return await denied(request, me, "checks", "run the checks")
    results = await run_in_threadpool(_checks)
    text = "\n".join(f"{c}: {'ready' if not p else 'NOT ready: ' + '; '.join(p)}" for c, p in results.items())
    result = "all ready" if not any(results.values()) else "problems found"
    return back(text + await log(request, me[0], "checks", result, "both", text.replace("\n", "; "), me[1]))


def save_on_render(color):
    """On Render: keep `color` as ACTIVE_COLOR on the router service and restart the router, so a
    restart keeps it (files there are wiped). Returns a note for the page."""
    key, sid = os.getenv("RENDER_API_KEY", ""), os.getenv("RENDER_ROUTER_ID", "")
    if not key or not sid:
        return "Not saved on Render (RENDER_API_KEY / RENDER_ROUTER_ID not set on the router)."
    with httpx.Client(timeout=60) as client:
        api = blue_green.Render(key, {"router": sid}, client)
        api.set_env("router", "ACTIVE_COLOR", color)
        api.deploy("router")  # not waited for: this router keeps serving until the new one is up
    return "Saved on Render (ACTIVE_COLOR); the router restarts with it in about a minute."


def _switch(target):
    """Check `target`, then make it live. Returns the message for the page."""
    r = _router()
    with httpx.Client(timeout=blue_green.TIMEOUT) as client:
        problems = blue_green.check(target, client, _upstream_urls())
    live = r.app.state.active
    if problems:
        return f"NOT switched: {target} failed its checks ({'; '.join(problems)}). {live} stays live."
    r.set_active(target)
    try:
        saved = save_on_render(target)
    except (blue_green.RenderError, httpx.HTTPError) as e:
        saved = f"Switched here, but saving on Render failed ({e}); a restart would go back to the saved colour."
    return f"Switched: {live} -> {target}. All traffic now goes to {target}. {saved}"


@routes.post("/admin/switch")
async def switch(request: Request):
    me = who(request)
    if me is None:
        return RedirectResponse("/admin/login", status_code=303)
    if not rbac.allowed(me[1], "switch"):
        return await denied(request, me, "switch", "switch the live colour")
    target = (await form(request)).get("color")
    if target not in blue_green.COLORS:
        return back("Unknown colour.")
    if target == request.app.state.active:
        return back(f"{target} is already live; nothing to do.")
    live = request.app.state.active
    msg = await run_in_threadpool(_switch, target)
    result = "ok" if msg.startswith("Switched") else "refused"
    return back(msg + await log(request, me[0], "switch", result, f"{live}->{target}", msg, me[1]))
