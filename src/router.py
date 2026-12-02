"""Blue-green router: one public address in front of two copies of the API.

  client --> router --> blue  (one image tag, e.g. ghcr.io/anis29017/crop-yieldmlops:v3.0)
                    \\-> green (another tag, e.g. ...:v3.1)

Every request goes to the LIVE colour. The router keeps the live colour in memory and changes it
only through POST /router/switch, which needs the secret token in ROUTER_ADMIN_TOKEN (sent as the
X-Admin-Token header). src/blue_green.py calls it, after checking the new colour works. A switch
takes effect at once, without restarting anything and without dropping requests; rolling back is
switching to the old colour again, which is still running.

Where the live colour is kept, so a restart does not lose it:
  locally (deploy/blue-green)  the file in ACTIVE_FILE, on a Docker volume; the router writes it
                               on every switch and reads it when it starts
  on Render                    files are wiped when a free service restarts or sleeps, so the
                               router starts from the ACTIVE_COLOR environment variable;
                               src/blue_green.py sets that variable through the Render API after
                               every switch
If neither is set, blue is live.

Every response carries X-Deploy-Color, so you can see which colour answered.
GET /router/status shows the live colour and the address of each colour.

Run (inside deploy/blue-green/docker-compose.yml, or as the router service on Render):
  uvicorn src.router:app --host 0.0.0.0 --port 8000
"""

import hmac
import os
from typing import Literal

import httpx
from fastapi import FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel

from src import admin, audit

COLORS = ("blue", "green")
DEFAULT_COLOR = "blue"
ACTIVE_FILE = os.getenv("ACTIVE_FILE", "")  # empty on Render: there the colour comes from ACTIVE_COLOR
UPSTREAMS = {
    "blue": os.getenv("BLUE_URL", "http://localhost:8001").rstrip("/"),
    "green": os.getenv("GREEN_URL", "http://localhost:8002").rstrip("/"),
}
# A free Render service that has gone to sleep takes about a minute to answer its first request.
UPSTREAM_TIMEOUT = 120
# headers that describe one connection, not the content: not passed on
# (date and server too: the router's own server adds them, so they would appear twice)
HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade",
               "proxy-authorization", "proxy-authenticate", "host", "content-length", "content-encoding",
               "date", "server"}
# Not passed on to blue or green either: the caller's list of compressions it accepts. httpx
# sends its own list (only what it can unpack) and hands the router the unpacked answer. Passed
# on, Render's front end asks for brotli, which httpx cannot unpack here, and the caller gets
# compressed bytes with no label saying so (curl: "Binary output can mess up your terminal").
REQUEST_ONLY = {"accept-encoding"}
# The sign-in cookie of the operations page (src/admin.py) is sent only to /admin paths; any other
# cookie is not passed on either: blue and green use none.
REQUEST_ONLY |= {"cookie"}


def starting_color(path=None, env=None):
    """The live colour when the router starts: the file if it holds a colour, then the
    ACTIVE_COLOR variable, then blue."""
    path = ACTIVE_FILE if path is None else path
    if path:
        try:
            with open(path) as f:
                color = f.read().strip()
            if color in COLORS:
                return color
        except OSError:
            pass
    color = (os.getenv("ACTIVE_COLOR", "") if env is None else env).strip()
    return color if color in COLORS else DEFAULT_COLOR


def save_color(color, path):
    """Write in one step (temporary file + rename), so a half-written file is never read."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(color + "\n")
    os.replace(tmp, path)


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)  # /docs etc. come from the live colour
app.state.active = starting_color()
app.state.client = None  # created on first use; tests put a client with a fake transport here


def _client():
    if app.state.client is None:
        app.state.client = httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT)
    return app.state.client


class SwitchRequest(BaseModel):
    color: Literal["blue", "green"]


@app.get("/router/status")
def status():
    return {"active": app.state.active, "upstreams": UPSTREAMS,
            "kept_in": ACTIVE_FILE or "ACTIVE_COLOR environment variable"}


@app.post("/router/switch")
def switch(body: SwitchRequest, request: Request, x_admin_token: str = Header(default=""),
           x_actor: str = Header(default="")):
    """Send all traffic to body.color. Only for whoever holds ROUTER_ADMIN_TOKEN; the checks on the
    new colour are done by src/blue_green.py before it calls this. Recorded in the audit trail
    (src/audit.py) with X-Actor, the person the caller says it acts for (the release workflow sends
    the GitHub user who started it), also when the token is refused."""
    actor = (x_actor or "unknown")[:64]
    ip = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    token = os.getenv("ROUTER_ADMIN_TOKEN", "")
    if not token:
        raise HTTPException(status_code=403, detail="switching is turned off: ROUTER_ADMIN_TOKEN is not set on the router")
    previous = app.state.active
    if not hmac.compare_digest(x_admin_token.encode(), token.encode()):
        audit.record(actor, "switch", "refused (401)", f"{previous}->{body.color}", "wrong or missing X-Admin-Token",
                     source="router token", ip=ip)
        raise HTTPException(status_code=401, detail="wrong or missing X-Admin-Token")
    set_active(body.color)
    audit.record(actor, "switch", "ok", f"{previous}->{body.color}", source="router token", ip=ip)
    return {"active": body.color, "previous": previous}


def set_active(color):
    """Send all traffic to `color` from the next request on (and keep it in ACTIVE_FILE if set).
    The token endpoint above and the operations page (src/admin.py) both switch through here."""
    app.state.active = color
    if ACTIVE_FILE:
        save_color(color, ACTIVE_FILE)


# The operations page (/admin), with sign-in and roles: added before the catch-all below, which
# would otherwise send /admin to blue or green.
app.include_router(admin.routes)


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
async def proxy(path: str, request: Request):
    color = app.state.active
    url = f"{UPSTREAMS[color]}/{path}"
    headers = {}
    client_accept_encoding = None
    for k, v in request.headers.items():
        k_lower = k.lower()
        if k_lower in HOP_HEADERS | REQUEST_ONLY:
            continue
        if k_lower == "accept-encoding":
            client_accept_encoding = v
            continue
        headers[k] = v

    if client_accept_encoding is not None:
        encodings = [e.strip() for e in client_accept_encoding.split(",")]
        encodings = [e for e in encodings if e.lower() not in ("br", "zstd")]
        if encodings:
            headers["accept-encoding"] = ", ".join(encodings)
    else:
        headers["accept-encoding"] = "gzip, deflate"

    try:
        upstream = await _client().request(request.method, url, params=request.query_params,
                                           content=await request.body(), headers=headers)
    except httpx.HTTPError as e:
        return Response(f"{color} is not reachable: {e}", status_code=502, headers={"X-Deploy-Color": color})
    out = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP_HEADERS}
    out["X-Deploy-Color"] = color
    return Response(upstream.content, status_code=upstream.status_code, headers=out)