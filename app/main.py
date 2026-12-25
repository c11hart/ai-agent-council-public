from __future__ import annotations

import errno
import ipaddress
import os
import socket
import sys
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app import db
from app.api.routes import router
from app.auth import launch
from app.auth.adapters import build_auth_adapters
from app.auth.vault import CredentialVault, VaultError
from app.config import get_settings
from app.council import CouncilOrchestrator
from app.serialization import safe_json

APP_DIR = Path(__file__).resolve().parent

# This personal API has no LAN authentication. Accept only loopback hostnames.
ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
# uvicorn's exit status when the server cannot start.
_STARTUP_FAILURE = 3
# Errors that mean this machine has no such loopback family (IPv6 turned off),
# so no other account can listen there either.
_FAMILY_MISSING = frozenset(
    {errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT}
)
# The notice for launchers other than main() is printed once per process.
_launch_announced = False


def _require_loopback(host: str) -> None:
    if host.lower() == "localhost":
        return
    try:
        if ipaddress.ip_address(host).is_loopback:
            return
    except ValueError:
        pass
    raise ValueError(
        "HOST must be a loopback address (127.0.0.1, ::1, or localhost); this API has no authentication for LAN access."
    )


def _announce_other_launcher() -> None:
    """Under another launcher, such as the uvicorn command, the app is built
    before that launcher binds its port, and the port it binds is unknown here.
    A link printed now could name a port another account holds, so it is not."""
    global _launch_announced
    if not _launch_announced:
        _launch_announced = True
        print(
            "AI Agent Council: started without `python -m app.main`, so no launch "
            "link is printed. Open the address this server listens on, such as "
            "http://127.0.0.1:8000 and not localhost, followed by /#token= and the "
            f"token in {launch.DATA_DIR / launch.TOKEN_FILE}.",
            flush=True,
        )


def _listen_addresses(host: str) -> list[str]:
    """The addresses to bind for HOST, the configured one first.

    `localhost` reaches ::1 before 127.0.0.1 in browsers and curl. A server
    on only one loopback family would leave the other free for another
    account's listener, which would then receive whatever the owner opens at
    `localhost`, including the launch link. So 127.0.0.1, ::1 and localhost
    all hold both families.
    """
    if host.lower() == "localhost":
        return ["127.0.0.1", "::1"]
    address = str(ipaddress.ip_address(host))
    if address == "127.0.0.1":
        return [address, "::1"]
    if address == "::1":
        return [address, "127.0.0.1"]
    return [address]


class _BindError(Exception):
    pass


def _answers(address: str, port: int) -> bool:
    """Whether a process already accepts connections at this address."""
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.settimeout(1)
            probe.connect((address, port))
    except OSError:
        return False
    return True


def _bind_listeners(host: str, port: int, backlog: int = 2048) -> list[socket.socket]:
    """Bind and listen on every address for HOST before the link is printed.

    A second loopback family that this machine lacks is skipped; one that is
    already in use is an error, like the configured address itself. macOS lets
    these addresses be bound over the same user's listener on all interfaces,
    which would then answer here again once the council stops, so an address
    that already answers counts as in use.
    """
    sockets: list[socket.socket] = []
    try:
        for index, address in enumerate(_listen_addresses(host)):
            family = socket.AF_INET6 if ":" in address else socket.AF_INET
            sock = None
            try:
                if port and _answers(address, port):
                    raise OSError(errno.EADDRINUSE, os.strerror(errno.EADDRINUSE))
                sock = socket.socket(family, socket.SOCK_STREAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if family == socket.AF_INET6:
                    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                sock.bind((address, port))
                sock.listen(backlog)
            except OSError as exc:
                if sock is not None:
                    sock.close()
                if index and exc.errno in _FAMILY_MISSING:
                    continue
                reason = (
                    " `localhost` reaches this address too, so the council does not "
                    "start while another process listens there."
                    if index
                    else ""
                )
                raise _BindError(
                    "AI Agent Council: cannot listen on "
                    f"{launch.origin(address, port)}: {exc}.{reason} "
                    "Stop that process or choose another COUNCIL_PORT. No launch link "
                    "was printed."
                ) from exc
            # Port 0 picks a free port; the other family must use the same one.
            port = sock.getsockname()[1]
            # Kept open across the reloader's spawn of each server process.
            sock.set_inheritable(True)
            sockets.append(sock)
    except BaseException:
        for sock in sockets:
            sock.close()
        raise
    return sockets


def _served_app() -> FastAPI:
    """The factory main() serves; main() prints the launch link itself."""
    return create_app(announce=False)


def _launch_session(request, app: FastAPI) -> Response | None:
    """Require the launch token on everything but the page shell and assets."""
    path = request.url.path
    # The shell and assets hold no data; the page takes the token from the
    # launch link and signs every API call with it, after a challenge that
    # reveals nothing without the token. Google's redirect to the callback
    # cannot carry it, but needs the single-use OAuth state that only an
    # authorized /auth/google/start creates.
    if (
        path.startswith("/static/")
        or (path in {"/", launch.CHALLENGE_PATH} and request.method == "GET")
        or path == "/auth/google/callback"
    ):
        return None
    authorization = request.headers.get("authorization")
    token = app.state.launch_token
    candidate = launch.bearer_token(authorization)
    if candidate is not None:
        # Scripts send the token itself.
        if launch.token_matches(candidate, token):
            return None
    elif (credentials := launch.challenge_credentials(authorization)) is not None:
        # The page signs each request instead.
        host = launch.served_host(request)
        verdict = (
            app.state.launch_challenges.check(
                token,
                credentials,
                request.method,
                launch.request_target(request.scope),
                host,
            )
            if host
            else launch.Challenges.INVALID
        )
        if verdict == launch.Challenges.OK:
            return None
        if verdict == launch.Challenges.STALE:
            return JSONResponse(
                {"detail": launch.CHALLENGE_STALE, "challenge_stale": True},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
    return JSONResponse(
        {"detail": launch.LAUNCH_REQUIRED, "auth_required": True},
        status_code=401,
        headers={"WWW-Authenticate": "Bearer"},
    )


def create_app(
    vault: CredentialVault | None = None, *, announce: bool = True
) -> FastAPI:
    settings = get_settings()
    _require_loopback(settings.host)
    db.ensure_schema()  # create the deliberation-history table if absent
    app = FastAPI(title="AI Agent Council", version="0.1.0")
    app.state.vault = vault or CredentialVault()
    app.state.auth_adapters = build_auth_adapters()
    app.state.orchestrator = CouncilOrchestrator(vault=app.state.vault)
    app.state.templates = Jinja2Templates(directory=str(APP_DIR / "templates"))
    app.state.launch_token = launch.load_or_create_launch_token()
    app.state.launch_challenges = launch.Challenges()
    # Only main() binds both addresses that `localhost` reaches.
    app.state.holds_localhost = not announce
    if announce:
        _announce_other_launcher()

    @app.exception_handler(VaultError)
    async def vault_error_handler(request, exc):
        return JSONResponse({"detail": str(exc), "vault_error": True}, status_code=503)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request, exc):
        # A missing field can make FastAPI echo the entire request, including
        # the key. Drop credential inputs and raw bodies before jsonable_encoder
        # tries to decode them: text/plain need not be valid UTF-8.
        # Use the matched route so an ASGI root path cannot hide the prefix.
        route_path = getattr(request.scope.get("route"), "path", request.url.path)
        credentials = route_path.startswith("/api/connections/")
        errors = [
            {key: error[key] for key in ("type", "loc", "msg")}
            if credentials or isinstance(error.get("input"), bytes)
            else error
            for error in exc.errors()
        ]
        detail = safe_json(jsonable_encoder(errors), diagnostic=True)
        return JSONResponse({"detail": detail}, status_code=422)

    @app.middleware("http")
    async def block_foreign_origin(request, call_next):
        host = request.headers.get("host", "")
        try:
            parsed = urlsplit("http://" + host)
            hostname = parsed.hostname
            valid_host = hostname in ALLOWED_HOSTS or hostname == settings.host
            if (
                parsed.username
                or parsed.password
                or parsed.path
                or parsed.query
                or parsed.fragment
            ):
                valid_host = False
            _ = parsed.port  # also reject malformed/out-of-range ports
        except ValueError:
            valid_host = False
        response = None
        if not valid_host:
            response = JSONResponse({"detail": "Invalid host header"}, status_code=400)
        origin = request.headers.get("origin")
        if response is None and request.method not in _SAFE_METHODS:
            same_origin = origin in {f"http://{host}", f"https://{host}"}
            if (origin and not same_origin) or request.headers.get(
                "sec-fetch-site"
            ) == "cross-site":
                response = JSONResponse(
                    {"detail": "Cross-origin request rejected"}, status_code=403
                )
        # Other local accounts reach loopback too, and send no Origin.
        if response is None:
            response = _launch_session(request, app)
        if response is None:
            response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'"
        )
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
    app.include_router(router)
    return app


def main() -> None:
    import uvicorn
    from uvicorn.supervisors import ChangeReload

    settings = get_settings()
    _require_loopback(settings.host)
    # The port is bound before the app is built and the link printed: uvicorn
    # builds the app first and binds afterwards, so a link printed by the app
    # could send the token to another account already listening on the port.
    try:
        sockets = _bind_listeners(settings.host, settings.port)
    except _BindError as exc:
        print(exc, file=sys.stderr, flush=True)
        sys.exit(_STARTUP_FAILURE)
    port = sockets[0].getsockname()[1]
    # Factory form, so importing this module (tests, tooling) never creates the
    # vault/DB as a side effect; with RELOAD each server process builds its own.
    config = uvicorn.Config(
        "app.main:_served_app",
        factory=True,
        host=settings.host,
        port=port,
        reload=settings.reload,
    )
    server = uvicorn.Server(config)
    try:
        if not config.should_reload:
            config.load()  # build the app first, so a failed start prints no link
        listening = " and ".join(
            launch.origin(*sock.getsockname()[:2]) for sock in sockets
        )
        print(f"AI Agent Council: listening on {listening}", flush=True)
        token = launch.load_or_create_launch_token()
        print(
            f"AI Agent Council: open {launch.launch_url(settings.host, port, token)}",
            flush=True,
        )
        if config.should_reload:
            ChangeReload(config, target=server.run, sockets=sockets).run()
        else:
            server.run(sockets=sockets)
    except KeyboardInterrupt:
        pass
    finally:
        for sock in sockets:
            sock.close()
    if not server.started and not config.should_reload:
        sys.exit(_STARTUP_FAILURE)


if __name__ == "__main__":
    main()
