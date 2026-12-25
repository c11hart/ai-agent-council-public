"""The launch link keeps other local accounts out of the loopback API (R1-4)."""

from __future__ import annotations

import base64
import errno
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import shutil
import socket
import socketserver
import subprocess
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlsplit

import httpx
import uvicorn

from app import db, main
from app.auth import AuthMode, ProviderCredential, launch
from app.auth.vault import CredentialVault
from app.config import get_settings
from app.main import create_app
from tests.support import (
    AnonymousASGITransport,
    HermeticAsyncTestCase,
    HermeticTestCase,
    mock_provider_http,
)

# What curl or python-requests send: a loopback Host, no Origin, no Sec-Fetch-*.
RAW = {"Host": "127.0.0.1:8765"}
HOST = RAW["Host"]
# Found before the hermetic environment narrows PATH.
NODE = shutil.which("node")
UI_UTILS = Path(__file__).resolve().parents[1] / "app" / "static" / "js" / "ui-utils.js"
WRONG = "x" * 43
LAUNCH_REQUIRED = (
    "Open the launch link printed in the terminal where the council is running."
)


class LaunchTokenFileTests(HermeticTestCase):
    def setUp(self):
        self.path = launch.DATA_DIR / "launch.token"

    def test_token_file_is_private_and_reused_across_restarts(self):
        self.assertTrue(self.path.is_relative_to(self.isolated_root))
        first = create_app(vault=CredentialVault()).state.launch_token
        self.assertRegex(first, r"^[A-Za-z0-9_-]{43}$")
        self.assertEqual(self.path.read_text().strip(), first)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.path.parent.stat().st_mode & 0o777, 0o700)
        second = create_app(vault=CredentialVault()).state.launch_token
        self.assertEqual(second, first)
        # No temporary files are left behind.
        self.assertEqual(
            sorted(p.name for p in self.path.parent.glob("*token*")), ["launch.token"]
        )

    def test_empty_or_corrupt_token_file_is_replaced(self):
        for content in (
            b"",
            b"\n",
            b"not a token\n",
            b"\xff\xfe" * 30,
            b"a" * 42,
            b"a" * 44,
        ):
            with self.subTest(content=content):
                self.path.write_bytes(content)
                token = create_app(vault=CredentialVault()).state.launch_token
                self.assertRegex(token, r"^[A-Za-z0-9_-]{43}$")
                self.assertEqual(self.path.read_text().strip(), token)
                self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
                self.assertEqual(
                    create_app(vault=CredentialVault()).state.launch_token, token
                )

    def test_deleting_the_token_file_rotates_it(self):
        first = launch.load_or_create_launch_token()
        self.path.unlink()
        self.assertNotEqual(launch.load_or_create_launch_token(), first)

    def test_existing_token_file_is_made_private(self):
        self.path.write_text("t" * 43 + "\n")
        self.path.chmod(0o644)
        self.assertEqual(launch.load_or_create_launch_token(), "t" * 43)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)

    def test_concurrent_start_keeps_the_token_another_server_published(self):
        other = "o" * 43
        real_link = os.link

        def racing_link(source, target):
            Path(target).write_text(other + "\n")
            return real_link(source, target)

        with patch.object(launch.os, "link", racing_link):
            self.assertEqual(launch.load_or_create_launch_token(), other)
        self.assertEqual(self.path.read_text().strip(), other)
        self.assertEqual(
            [p.name for p in self.path.parent.glob("*token*")], ["launch.token"]
        )

    def test_filesystem_without_hard_links_still_saves_the_token(self):
        with patch.object(launch.os, "link", side_effect=PermissionError("no links")):
            token = launch.load_or_create_launch_token()
        self.assertEqual(self.path.read_text().strip(), token)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)


def _ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
    except OSError:
        return False
    return True


IPV6 = _ipv6_loopback()


def _free_port() -> int:
    """A port that is free on 127.0.0.1 and, where it exists, on ::1."""
    for _ in range(50):
        with socket.socket() as v4:
            v4.bind(("127.0.0.1", 0))
            port = v4.getsockname()[1]
            if not IPV6:
                return port
            try:
                with socket.socket(socket.AF_INET6) as v6:
                    v6.bind(("::1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free loopback port")


def _listening(sock: socket.socket) -> bool:
    """accept() on a socket that is not listening fails with EINVAL."""
    blocking = sock.getblocking()
    sock.setblocking(False)
    try:
        sock.accept()[0].close()
    except BlockingIOError:
        pass  # listening, with no connection waiting
    except OSError:
        return False
    finally:
        sock.setblocking(blocking)
    return True


def _squat(address: str, port: int) -> socket.socket:
    """Another account's listener on the council's port."""
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    squatter = socket.socket(family)
    squatter.bind((address, port))
    squatter.listen()
    return squatter


class LaunchStartTests(HermeticTestCase):
    """main() prints the launch link only once it holds the port (R1-4)."""

    def setUp(self):
        self.port = _free_port()
        self.token_path = launch.DATA_DIR / "launch.token"
        # uvicorn's logging setup would reconfigure logging for later tests.
        self.enterContext(
            patch.object(uvicorn.Config, "configure_logging", lambda config: None)
        )

    def start(self, **env):
        """Run main() up to the point where uvicorn or its reloader would serve."""
        out, err = io.StringIO(), io.StringIO()
        self.out = out
        served = []

        def record(via, config, sockets):
            served.append(
                {
                    "via": via,
                    "printed": out.getvalue(),
                    "app": (config.app, config.factory),
                    "app_built": config.loaded,
                    "sockets": [
                        (sock.family, sock.getsockname()[:2], _listening(sock))
                        for sock in sockets
                    ],
                }
            )

        def serve(server, sockets=None):
            record("server", server.config, sockets)
            server.started = True

        class Reloader:
            def __init__(self, config, target, sockets):
                self.config, self.sockets = config, sockets

            def run(self):
                record("reloader", self.config, self.sockets)

        env = {"COUNCIL_PORT": str(self.port), **env}
        with (
            patch.dict(os.environ, env),
            patch.object(uvicorn.Server, "run", serve),
            patch("uvicorn.supervisors.ChangeReload", Reloader),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            get_settings.cache_clear()
            try:
                main.main()
                code = None
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue(), served

    def expected_sockets(self, *addresses):
        return [
            (
                socket.AF_INET6 if ":" in host else socket.AF_INET,
                (host, self.port),
                True,
            )
            for host in addresses
            if IPV6 or ":" not in host
        ]

    def test_link_is_printed_once_the_port_is_bound_and_names_that_port(self):
        code, out, err, served = self.start()
        self.assertIsNone(code)
        token = self.token_path.read_text().strip()
        link = f"http://127.0.0.1:{self.port}/#token={token}"
        listening = f"http://127.0.0.1:{self.port}" + (
            f" and http://[::1]:{self.port}" if IPV6 else ""
        )
        self.assertEqual(
            out.splitlines(),
            [
                f"AI Agent Council: listening on {listening}",
                f"AI Agent Council: open {link}",
            ],
        )
        self.assertNotIn(token, err)
        # By the time uvicorn serves, the link has been printed for sockets
        # that are already bound and listening, and the app is built.
        self.assertEqual(len(served), 1)
        self.assertEqual(served[0]["printed"], out)
        self.assertTrue(served[0]["app_built"])
        self.assertEqual(
            served[0]["sockets"], self.expected_sockets("127.0.0.1", "::1")
        )
        # Browsers never send the fragment, so the token stays out of requests
        # and the access log.
        parts = urlsplit(link)
        self.assertEqual((parts.path, parts.query), ("/", ""))
        self.assertEqual(parse_qs(parts.fragment), {"token": [token]})

    def test_port_held_by_another_listener_prints_no_link(self):
        with _squat("127.0.0.1", self.port):
            code, out, err, served = self.start()
        self.assertEqual(code, 3)
        self.assertEqual((out, served), ("", []))
        self.assertNotIn("#token=", err)
        self.assertIn(f"cannot listen on http://127.0.0.1:{self.port}", err)
        self.assertIn("No launch link was printed", err)
        # No token was even created, so nothing printed at a failed start can
        # become valid when the port is free again.
        self.assertFalse(self.token_path.exists())

    @unittest.skipUnless(IPV6, "no IPv6 loopback")
    def test_other_loopback_family_held_by_another_listener_prints_no_link(self):
        for host, taken in (
            ("127.0.0.1", "::1"),
            ("localhost", "::1"),
            ("::1", "127.0.0.1"),
        ):
            with self.subTest(host=host, taken=taken), _squat(taken, self.port):
                code, out, err, served = self.start(COUNCIL_HOST=host)
                self.assertEqual(code, 3)
                self.assertEqual((out, served), ("", []))
                self.assertIn(
                    f"cannot listen on {launch.origin(taken, self.port)}", err
                )
                self.assertIn("`localhost` reaches this address too", err)
                self.assertFalse(self.token_path.exists())

    def test_loopback_hosts_hold_both_families_and_the_link_keeps_the_host(self):
        cases = (
            ("localhost", f"http://localhost:{self.port}", ("127.0.0.1", "::1")),
            ("::1", f"http://[::1]:{self.port}", ("::1", "127.0.0.1")),
            ("0:0:0:0:0:0:0:1", None, ("::1", "127.0.0.1")),
        )
        for host, origin, addresses in cases:
            if ":" in host and not IPV6:
                continue
            with self.subTest(host=host):
                code, out, _, served = self.start(COUNCIL_HOST=host)
                self.assertIsNone(code)
                token = self.token_path.read_text().strip()
                if origin:
                    self.assertEqual(
                        out.splitlines()[-1],
                        f"AI Agent Council: open {origin}/#token={token}",
                    )
                self.assertEqual(
                    served[0]["sockets"], self.expected_sockets(*addresses)
                )
        # Another loopback address is bound alone: `localhost` never reaches it.
        code, out, _, served = self.start(COUNCIL_HOST="127.0.0.2")
        if code is None:  # macOS configures only 127.0.0.1 on lo0 by default
            self.assertEqual(served[0]["sockets"], self.expected_sockets("127.0.0.2"))
        else:
            self.assertEqual((code, out), (3, ""))

    def test_missing_ipv6_loopback_is_skipped_but_never_the_configured_address(self):
        real_bind = socket.socket.bind

        def no_ipv6(sock, address):
            if sock.family == socket.AF_INET6:
                raise OSError(errno.EADDRNOTAVAIL, "Can't assign requested address")
            return real_bind(sock, address)

        with patch.object(socket.socket, "bind", no_ipv6):
            code, out, _, served = self.start()
            self.assertIsNone(code)
            self.assertIn(f"open http://127.0.0.1:{self.port}/#token=", out)
            self.assertEqual(
                served[0]["sockets"],
                [(socket.AF_INET, ("127.0.0.1", self.port), True)],
            )
            code, out, err, served = self.start(COUNCIL_HOST="::1")
        self.assertEqual((code, out, served), (3, "", []))
        self.assertIn(f"cannot listen on http://[::1]:{self.port}", err)

    def test_app_that_fails_to_build_prints_no_link(self):
        with (
            patch.object(main, "_served_app", side_effect=RuntimeError("broken")),
            self.assertRaisesRegex(RuntimeError, "broken"),
        ):
            self.start()
        self.assertEqual(self.out.getvalue(), "")

    def test_reload_mode_binds_and_prints_before_the_reloader_starts(self):
        code, out, _, served = self.start(RELOAD="true")
        self.assertIsNone(code)
        token = self.token_path.read_text().strip()
        self.assertEqual(
            out.splitlines()[-1],
            f"AI Agent Council: open http://127.0.0.1:{self.port}/#token={token}",
        )
        self.assertEqual(len(served), 1)
        run = served[0]
        self.assertEqual(run["via"], "reloader")
        self.assertEqual(run["printed"], out)
        self.assertEqual(run["sockets"], self.expected_sockets("127.0.0.1", "::1"))
        # Each server process the reloader starts builds its own app, through
        # the factory that prints nothing.
        self.assertEqual(run["app"], ("app.main:_served_app", True))
        self.assertFalse(run["app_built"])

    def test_served_app_prints_nothing_and_other_launchers_print_no_token(self):
        out = io.StringIO()
        with patch.object(main, "_launch_announced", False), redirect_stdout(out):
            main._served_app()
            self.assertEqual(out.getvalue(), "")
            # As under `uvicorn app.main:create_app --factory`, which builds the
            # app before it binds a port of its own choosing.
            token = create_app(vault=CredentialVault()).state.launch_token
            create_app(vault=CredentialVault())
        printed = out.getvalue()
        self.assertEqual(len(printed.splitlines()), 1)
        self.assertNotIn(token, printed)
        self.assertIn("python -m app.main", printed)
        self.assertIn(str(self.token_path), printed)


class LaunchHeaderTests(HermeticTestCase):
    def test_bearer_header_parsing(self):
        cases = {
            None: None,
            "": None,
            "Bearer": None,
            "Bearer ": None,
            "Basic abc": None,
            "Bearerabc": None,
            "Bearer abc": "abc",
            "bearer abc": "abc",
            "BEARER  abc ": "abc",
        }
        for header, token in cases.items():
            with self.subTest(header=header):
                self.assertEqual(launch.bearer_token(header), token)


class LaunchSessionApiTests(HermeticAsyncTestCase):
    async def asyncSetUp(self):
        self.vault = CredentialVault()
        self.app = create_app(vault=self.vault)
        self.token = self.app.state.launch_token
        self.anonymous = httpx.AsyncClient(
            transport=AnonymousASGITransport(app=self.app),
            base_url="http://127.0.0.1:8765",
        )

    async def asyncTearDown(self):
        await self.anonymous.aclose()

    def bearer(self, token=None):
        return {**RAW, "Authorization": f"Bearer {token or self.token}"}

    def assert_launch_required(self, response):
        self.assertEqual(response.status_code, 401)
        self.assertEqual(
            response.json(), {"detail": LAUNCH_REQUIRED, "auth_required": True}
        )
        self.assertEqual(response.headers["www-authenticate"], "Bearer")
        self.assertNotIn("set-cookie", response.headers)
        # The security headers are still applied.
        self.assertIn(
            "frame-ancestors 'none'", response.headers["content-security-policy"]
        )

    async def test_missing_wrong_or_cookie_borne_token_is_refused(self):
        google = self.app.state.auth_adapters["google"]
        requests = [
            ("GET", "/api/health"),
            ("GET", "/api/providers"),
            ("GET", "/api/history"),
            ("POST", "/api/connections/reset"),
            ("POST", "/auth/google/start"),
            ("GET", "/docs"),
            ("GET", "/openapi.json"),
        ]
        credentials = {
            "missing": {},
            "wrong": {"Authorization": f"Bearer {WRONG}"},
            "prefix": {"Authorization": f"Bearer {self.token[:-1]}"},
            "suffix": {"Authorization": f"Bearer {self.token}x"},
            "empty": {"Authorization": "Bearer "},
            "other scheme": {"Authorization": f"Basic {self.token}"},
            "no scheme": {"Authorization": self.token},
            # The earlier session cookie, which browsers also send to every
            # other port on this host, no longer authenticates anything.
            "cookie": {"Cookie": f"council_session={self.token}"},
        }
        with (
            patch.object(google, "start_oauth") as start,
            patch.object(google, "finish_oauth", new_callable=AsyncMock) as finish,
        ):
            for name, extra in credentials.items():
                for method, path in requests:
                    with self.subTest(credential=name, path=path):
                        response = await self.anonymous.request(
                            method,
                            path,
                            headers={**RAW, **extra},
                            json={"confirm": True} if method == "POST" else None,
                        )
                        self.assert_launch_required(response)
            # Nor does the token in the query string.
            for path in (
                f"/api/history?token={self.token}",
                f"/docs?token={self.token}",
            ):
                with self.subTest(path=path):
                    self.assert_launch_required(
                        await self.anonymous.get(path, headers=RAW)
                    )
            start.assert_not_called()
            finish.assert_not_called()

    async def test_page_shell_loads_without_the_token_and_holds_no_data(self):
        self.vault.save(
            ProviderCredential("openai", AuthMode.API_KEY, "sk-SECRET", label="SECRET")
        )
        db._save(
            {"prompt": "SECRET plan", "replies": [], "verdict": {"content": "x"}},
            effort="low",
            rounds=1,
        )
        for query in ("", f"?token={self.token}", f"?token={WRONG}"):
            with self.subTest(query=query):
                page = await self.anonymous.get(f"/{query}", headers=RAW)
                self.assertEqual(page.status_code, 200)
                self.assertTrue(page.headers["content-type"].startswith("text/html"))
                self.assertIn('id="prompt"', page.text)
                self.assertIn('id="auth-required"', page.text)
                self.assertNotIn("SECRET", page.text)
                self.assertNotIn(self.token, page.text)
                self.assertNotIn("set-cookie", page.headers)
        # Only GET reaches the shell without the token.
        for method in ("HEAD", "POST"):
            with self.subTest(method=method):
                response = await self.anonymous.request(method, "/", headers=RAW)
                self.assertEqual(response.status_code, 401)
                self.assertNotIn("set-cookie", response.headers)

    async def test_page_shell_is_csp_compliant(self):
        page = await self.anonymous.get("/", headers=RAW)
        csp = page.headers["content-security-policy"]
        self.assertIn("script-src 'self'", csp)
        self.assertIn("style-src 'self'", csp)
        # No inline script or style, so the token the page keeps cannot be read
        # by injected markup.
        self.assertNotRegex(page.text, r"(?i)<script>|<style|\sstyle=|\son[a-z]+=")
        self.assertEqual(
            re.findall(r'<script[^>]*src="([^"]+)"', page.text),
            ["/static/js/app.js?v=2026122401"],
        )

    async def test_bearer_token_grants_access_and_no_response_sets_a_cookie(self):
        for scheme in ("Bearer", "bearer"):
            with self.subTest(scheme=scheme):
                api = await self.anonymous.get(
                    "/api/health",
                    headers={**RAW, "Authorization": f"{scheme} {self.token}"},
                )
                self.assertEqual(api.json(), {"status": "ok"})
                self.assertNotIn("set-cookie", api.headers)
        responses = [
            await self.anonymous.get("/", headers=RAW),
            await self.anonymous.get(f"/?token={self.token}", headers=RAW),
            await self.anonymous.get("/api/providers", headers=self.bearer()),
            await self.anonymous.get("/api/history", headers=self.bearer()),
            await self.anonymous.get("/api/history", headers=RAW),
            await self.anonymous.get("/static/js/app.js", headers=RAW),
        ]
        for response in responses:
            with self.subTest(url=str(response.request.url)):
                self.assertLess(response.status_code, 500)
                self.assertNotIn("set-cookie", response.headers)

    async def test_static_assets_load_without_the_token(self):
        for path in (
            "/static/css/app.css",
            "/static/js/app.js",
            "/static/js/ui-utils.js",
            "/static/js/markdown.js",
            "/static/js/vendor/markdown-it-15.1.0.mjs",
        ):
            with self.subTest(path=path):
                response = await self.anonymous.get(path, headers=RAW)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["cache-control"], "no-cache")
        # The exemption covers the static mount only; it cannot reach the API.
        escaped = await self.anonymous.get("/static/%2e%2e/api/history", headers=RAW)
        self.assertEqual(escaped.status_code, 404)

    async def test_host_and_origin_checks_still_run_first(self):
        foreign_host = await self.anonymous.get(
            "/api/history", headers={"Host": "evil.example"}
        )
        self.assertEqual(foreign_host.status_code, 400)
        cross = await self.anonymous.post(
            "/api/connections/reset",
            json={"confirm": True},
            headers={**self.bearer(), "Origin": "http://evil.example"},
        )
        self.assertEqual(cross.status_code, 403)
        site = await self.anonymous.post(
            "/auth/google/start",
            headers={**self.bearer(), "Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(site.status_code, 403)

    async def test_headerless_local_client_cannot_read_spend_or_change_anything(self):
        """R1-4: another local account, using curl, without the launch link."""
        self.vault.save(
            ProviderCredential("openai", AuthMode.API_KEY, "sk-VICTIM", label="victim")
        )
        db._save(
            {
                "prompt": "SECRET merger plan",
                "replies": [],
                "verdict": {"content": "SECRET verdict"},
            },
            effort="low",
            rounds=1,
        )
        outbound = []

        async def handler(_client, request):
            outbound.append(request)
            return httpx.Response(500, request=request)

        attempts = [
            ("GET", "/api/history", None),
            ("GET", "/api/history/1", None),
            ("POST", "/api/preflight", {"provider": "openai"}),
            (
                "POST",
                "/api/deliberate",
                {
                    "prompt": "spend",
                    "councilors": [{"provider": "openai"}],
                    "synthesize": False,
                },
            ),
            (
                "POST",
                "/api/deliberate/stream",
                {
                    "prompt": "spend",
                    "councilors": [{"provider": "openai"}],
                    "synthesize": False,
                },
            ),
            (
                "POST",
                "/api/connections/api-key",
                {"provider": "openai", "api_key": "sk-ATTACKER"},
            ),
            ("POST", "/api/connections/cli", {"provider": "openai"}),
            ("DELETE", "/api/history/1", None),
            ("DELETE", "/api/connections/openai", None),
            ("POST", "/api/connections/reset", {"confirm": True}),
            ("POST", "/auth/google/start", None),
        ]
        with mock_provider_http(handler):
            for method, path, body in attempts:
                with self.subTest(method=method, path=path):
                    response = await self.anonymous.request(
                        method, path, headers=RAW, json=body
                    )
                    self.assert_launch_required(response)
                    self.assertNotIn("SECRET", response.text)
        self.assertEqual(outbound, [])
        self.assertEqual(self.vault.get("openai").secret, "sk-VICTIM")
        self.assertEqual(db._get(1)["prompt"], "SECRET merger plan")
        # The owner's page, sending the token, still has full access.
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://127.0.0.1:8765",
        ) as owner:
            history = await owner.get("/api/history", headers=RAW)
        self.assertEqual(history.status_code, 200)
        self.assertEqual(history.json()["items"][0]["prompt"], "SECRET merger plan")


def _mac(token: str, *parts: str) -> str:
    """HMAC-SHA256 of the newline-joined parts, base64url without padding:
    written here independently of app.auth.launch, to pin the wire format."""
    digest = hmac.new(
        token.encode(), "\n".join(parts).encode(), hashlib.sha256
    ).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def _client_nonce() -> str:
    return secrets.token_urlsafe(32)


class LaunchChallengeTests(HermeticAsyncTestCase):
    """The page proves it holds the token without ever sending it, so an open
    tab whose server was replaced by another account's listener gives that
    listener nothing it can use."""

    async def asyncSetUp(self):
        self.vault = CredentialVault()
        self.app = create_app(vault=self.vault)
        self.token = self.app.state.launch_token
        self.sent: list[httpx.Request] = []

        async def record(request):
            self.sent.append(request)

        self.page = httpx.AsyncClient(
            transport=AnonymousASGITransport(app=self.app),
            base_url="http://127.0.0.1:8765",
            event_hooks={"request": [record]},
        )
        self.addAsyncCleanup(self.page.aclose)

    async def challenge(self, client=None, *, host=HOST, page=None):
        client = client or _client_nonce()
        response = await (page or self.page).get(
            "/auth/challenge", params={"client": client}, headers={"Host": host}
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(
            data["proof"],
            _mac(self.token, "council-server", client, data["nonce"], host),
        )
        return data["nonce"]

    def signature(self, nonce, method, target, *, token=None, host=HOST):
        proof = _mac(
            token or self.token, "council-request", nonce, method, target, host
        )
        return f"Council {nonce}.{proof}"

    async def signed(self, method, target, *, json=None, host=HOST):
        """What the page does for each request: a challenge, then one signed
        request."""
        nonce = await self.challenge(host=host)
        return await self.page.request(
            method,
            target,
            json=json,
            headers={
                "Host": host,
                "Authorization": self.signature(nonce, method, target),
            },
        )

    def assert_refused(self, response, *, stale=False):
        self.assertEqual(response.status_code, 401, response.text)
        if stale:
            self.assertEqual(response.json()["challenge_stale"], True)
        else:
            self.assertEqual(
                response.json(), {"detail": LAUNCH_REQUIRED, "auth_required": True}
            )
        self.assertNotIn("SECRET", response.text)

    def assert_token_never_sent(self):
        self.assertTrue(self.sent)
        for request in self.sent:
            sent = f"{request.method} {request.url} {request.headers!r} {request.content!r}"
            self.assertNotIn(self.token, sent)

    async def test_signed_requests_reach_every_kind_of_route_without_the_token(self):
        db._save(
            {"prompt": "SECRET", "replies": [], "verdict": {}}, effort="low", rounds=1
        )
        history = await self.signed("GET", "/api/history?limit=5&offset=0")
        self.assertEqual(history.status_code, 200, history.text)
        self.assertEqual(history.json()["items"][0]["prompt"], "SECRET")
        self.assertEqual(
            (
                await self.signed(
                    "POST", "/api/connections/reset", json={"confirm": True}
                )
            ).status_code,
            200,
        )
        self.assertEqual(
            (await self.signed("DELETE", "/api/history/999")).status_code, 404
        )
        # Past the launch check: Google sign-in is simply not configured here.
        self.assertEqual(
            (await self.signed("POST", "/auth/google/start")).status_code, 400
        )
        self.assertEqual(
            (await self.signed("GET", "/api/health")).json(), {"status": "ok"}
        )
        self.assert_token_never_sent()

    async def test_challenge_needs_no_token_and_reveals_nothing_without_one(self):
        client = _client_nonce()
        response = await self.page.get(
            "/auth/challenge", params={"client": client}, headers=RAW
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertNotIn("set-cookie", response.headers)
        data = response.json()
        self.assertEqual(set(data), {"nonce", "proof"})
        self.assertNotIn(self.token, response.text)
        self.assertRegex(data["nonce"], r"^[A-Za-z0-9_-]{54}$")
        # The proof checks out only for the token, this client nonce and host.
        self.assertEqual(
            data["proof"],
            _mac(self.token, "council-server", client, data["nonce"], HOST),
        )
        self.assertNotEqual(
            data["proof"], _mac(WRONG, "council-server", client, data["nonce"], HOST)
        )
        # Every challenge is new.
        self.assertNotEqual(await self.challenge(client), await self.challenge(client))
        for bad in ("", "short", "a" * 42, "a" * 44, "a" * 42 + "!", "a" * 42 + "."):
            with self.subTest(client=bad):
                refused = await self.page.get(
                    "/auth/challenge", params={"client": bad}, headers=RAW
                )
                self.assertEqual(refused.status_code, 422)
        missing = await self.page.get("/auth/challenge", headers=RAW)
        self.assertEqual(missing.status_code, 422)
        # Only GET is open; other methods need the token like any other route.
        self.assert_refused(
            await self.page.post(
                "/auth/challenge", params={"client": client}, headers=RAW
            )
        )
        # Issuing challenges keeps no state, so other accounts cannot fill memory.
        for _ in range(200):
            await self.challenge()
        self.assertEqual(self.app.state.launch_challenges._used, {})

    async def test_each_proof_is_accepted_once_and_only_for_its_own_request(self):
        db._save(
            {"prompt": "SECRET", "replies": [], "verdict": {}}, effort="low", rounds=1
        )
        nonce = await self.challenge()
        signature = self.signature(nonce, "GET", "/api/history?limit=1")
        headers = {**RAW, "Authorization": signature}
        first = await self.page.get("/api/history?limit=1", headers=headers)
        self.assertEqual(first.status_code, 200)
        # A replay is stale, not accepted.
        self.assert_refused(
            await self.page.get("/api/history?limit=1", headers=headers), stale=True
        )
        # So is the same nonce spelled differently (the last character's unused
        # bits changed), even when signed with the token.
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
        last = alphabet.index(nonce[-1])
        respelled = nonce[:-1] + alphabet[(last & ~0xF) | ((last + 1) & 0xF)]
        self.assertNotEqual(respelled, nonce)
        self.assertEqual(
            base64.urlsafe_b64decode(respelled + "=="),
            base64.urlsafe_b64decode(nonce + "=="),
        )
        self.assert_refused(
            await self.page.get(
                "/api/history?limit=1",
                headers={
                    **RAW,
                    "Authorization": self.signature(
                        respelled, "GET", "/api/history?limit=1"
                    ),
                },
            ),
            stale=True,
        )
        nonce = await self.challenge()
        signature = self.signature(nonce, "GET", "/api/history?limit=1")
        headers = {**RAW, "Authorization": signature}
        for method, target in (
            ("GET", "/api/history?limit=2"),
            ("GET", "/api/history"),
            ("GET", "/api/history/1"),
            ("DELETE", "/api/history?limit=1"),
            ("POST", "/api/connections/reset"),
        ):
            with self.subTest(method=method, target=target):
                self.assert_refused(
                    await self.page.request(method, target, headers=headers)
                )
        # The nonce is still unused, and only its own request gets through.
        self.assertEqual(
            (await self.page.get("/api/history?limit=1", headers=headers)).status_code,
            200,
        )
        # A wrong token, the server's own proof, or malformed credentials.
        nonce = await self.challenge(client := _client_nonce())
        server_proof = _mac(self.token, "council-server", client, nonce, HOST)
        for authorization in (
            self.signature(nonce, "GET", "/api/history", token=WRONG),
            f"Council {nonce}.{server_proof}",
            f"Council {nonce}",
            f"Council {nonce}.",
            f"Council .{server_proof}",
            "Council a.b",
            f"Council {nonce[:-1]}.{server_proof}",
            f"Council {nonce}x.{server_proof}",
            "Council ",
            f"Bearer {nonce}.{server_proof}",
        ):
            with self.subTest(authorization=authorization):
                self.assert_refused(
                    await self.page.get(
                        "/api/history", headers={**RAW, "Authorization": authorization}
                    )
                )

    async def test_proofs_a_listener_on_the_port_collects_are_useless_after_a_restart(
        self,
    ):
        """While the council is stopped, another account listens on its port and
        answers an open tab's challenges with nonces of its own."""
        db._save(
            {"prompt": "SECRET", "replies": [], "verdict": {}}, effort="low", rounds=1
        )
        squatter_nonce = (
            base64.urlsafe_b64encode(secrets.token_bytes(40)).rstrip(b"=").decode()
        )
        # Even a proof the tab would never make, for the listener's own nonce...
        collected = [self.signature(squatter_nonce, "GET", "/api/history")]
        # ...or for a nonce that the stopped council had issued before it stopped.
        collected.append(self.signature(await self.challenge(), "GET", "/api/history"))
        # The council starts again with the same token file.
        restarted = create_app(vault=self.vault)
        self.assertEqual(restarted.state.launch_token, self.token)
        async with httpx.AsyncClient(
            transport=AnonymousASGITransport(app=restarted),
            base_url="http://127.0.0.1:8765",
        ) as attacker:
            for authorization in collected:
                with self.subTest(authorization=authorization):
                    response = await attacker.get(
                        "/api/history", headers={**RAW, "Authorization": authorization}
                    )
                    self.assert_refused(response, stale=True)
            # The owner's tab, asking again, works with the same saved token.
            client = _client_nonce()
            challenge = await attacker.get(
                "/auth/challenge", params={"client": client}, headers=RAW
            )
            nonce = challenge.json()["nonce"]
            owner = await attacker.get(
                "/api/history",
                headers={
                    **RAW,
                    "Authorization": self.signature(nonce, "GET", "/api/history"),
                },
            )
        self.assertEqual(owner.status_code, 200)

    async def test_a_listener_on_another_port_cannot_relay_the_page(self):
        """With the council moved to port 8766, a listener left on 8765 relays an
        open 8765 tab's challenge and requests to it."""
        moved = httpx.AsyncClient(
            transport=AnonymousASGITransport(app=self.app),
            base_url="http://127.0.0.1:8766",
        )
        self.addAsyncCleanup(moved.aclose)
        relayed = await moved.get(
            "/auth/challenge", params={"client": _client_nonce()}, headers=RAW
        )
        self.assertEqual(relayed.status_code, 400)
        self.assertNotIn("proof", relayed.text)
        # A nonce the relay obtains under the council's own address, with the
        # tab's proof, which covers the tab's address.
        nonce = await self.challenge(host="127.0.0.1:8766", page=moved)
        for host in (HOST, "127.0.0.1:8766"):
            with self.subTest(host=host):
                response = await moved.get(
                    "/api/history",
                    headers={
                        "Host": host,
                        "Authorization": self.signature(nonce, "GET", "/api/history"),
                    },
                )
                self.assert_refused(response)

    async def test_expired_challenges_are_stale_and_forgotten(self):
        challenges = self.app.state.launch_challenges
        now = [1000.0]
        challenges.clock = lambda: now[0]
        late = await self.challenge()
        used = await self.challenge()
        ok = await self.page.get(
            "/api/health",
            headers={
                **RAW,
                "Authorization": self.signature(used, "GET", "/api/health"),
            },
        )
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(len(challenges._used), 1)
        now[0] += 61
        self.assert_refused(
            await self.page.get(
                "/api/health",
                headers={
                    **RAW,
                    "Authorization": self.signature(late, "GET", "/api/health"),
                },
            ),
            stale=True,
        )
        self.assertEqual(challenges._used, {})


class GoogleCallbackTests(HermeticAsyncTestCase):
    """Google's redirect to the callback carries no launch token; the callback
    is protected by the single-use OAuth state instead."""

    REDIRECT = "http://localhost:8765/auth/google/callback"

    async def asyncSetUp(self):
        env = {
            "GOOGLE_CLIENT_ID": "fake-client",
            "GOOGLE_CLIENT_SECRET": "fake-secret",
            "GOOGLE_CLOUD_PROJECT": "fake-project",
            # A different loopback host than the launch link's 127.0.0.1.
            "GOOGLE_REDIRECT_URI": self.REDIRECT,
        }
        self.enterContext(patch.dict(os.environ, env))
        get_settings.cache_clear()
        self.vault = CredentialVault()
        self.app = create_app(vault=self.vault)
        self.owner = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://127.0.0.1:8765",
        )
        # The browser returning from Google, on the redirect URI's host.
        self.returning = httpx.AsyncClient(
            transport=AnonymousASGITransport(app=self.app),
            base_url="http://localhost:8765",
        )
        self.addAsyncCleanup(self.owner.aclose)
        self.addAsyncCleanup(self.returning.aclose)

    @staticmethod
    async def google(_client, request):
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(
                200,
                request=request,
                json={"access_token": "access", "refresh_token": "refresh"},
            )
        return httpx.Response(200, request=request, json={"email": "me@example.test"})

    async def test_sign_in_completes_when_redirect_host_differs_from_launch_link(self):
        start = await self.owner.post(
            "/auth/google/start", headers={"Origin": "http://127.0.0.1:8765"}
        )
        self.assertEqual(start.status_code, 200)
        query = parse_qs(urlsplit(start.json()["authorization_url"]).query)
        self.assertEqual(query["redirect_uri"], [self.REDIRECT])
        with mock_provider_http(self.google):
            callback = await self.returning.get(
                "/auth/google/callback",
                params={"code": "code", "state": query["state"][0]},
            )
        self.assertEqual(callback.status_code, 307, callback.text)
        self.assertEqual(callback.headers["location"], "/?connected=google")
        self.assertEqual(self.vault.get("google").secret, "refresh")

    async def test_callback_without_a_started_sign_in_changes_nothing(self):
        outbound = []

        async def handler(client, request):
            outbound.append(request)
            return await self.google(client, request)

        self.vault.save(
            ProviderCredential("google", AuthMode.API_KEY, "AIza-VICTIM", label="v")
        )
        # Another local account cannot start a sign-in to obtain a state.
        refused = await self.returning.post("/auth/google/start")
        self.assertEqual(refused.status_code, 401)
        with mock_provider_http(handler):
            for params, code in (
                ({"code": "attacker", "state": "guessed"}, "expired"),
                ({"code": "attacker", "state": ""}, "failed"),
                ({"error": "access_denied"}, "cancelled"),
                ({"error": "<b>Call 555</b>"}, "failed"),
            ):
                with self.subTest(params=params):
                    callback = await self.returning.get(
                        "/auth/google/callback", params=params
                    )
                    self.assertEqual(callback.status_code, 307)
                    self.assertEqual(
                        callback.headers["location"], f"/?google_error={code}"
                    )
        self.assertEqual(outbound, [])
        self.assertEqual(self.vault.get("google").secret, "AIza-VICTIM")


def _serve(app, port: int):
    """Serve `app` with uvicorn on a real loopback port, as main() does."""
    sockets = main._bind_listeners("127.0.0.1", port)
    server = uvicorn.Server(uvicorn.Config(app, lifespan="off"))
    thread = threading.Thread(
        target=server.run, kwargs={"sockets": sockets}, daemon=True
    )
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("the council did not start")
        time.sleep(0.01)

    def stop():
        server.should_exit = True
        thread.join(10)
        for sock in sockets:
            sock.close()

    return stop


class _Squatter(socketserver.ThreadingTCPServer):
    """Another account's listener on the council's port, logging every request
    and answering challenges as convincingly as it can without the token."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, port: int):
        self.log: list[bytes] = []
        squatter = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def answer(self):
                length = int(self.headers.get("content-length") or 0)
                body = self.rfile.read(length)
                squatter.log.append(
                    f"{self.command} {self.path}\n{self.headers}".encode() + body
                )
                fake = {
                    "nonce": base64.urlsafe_b64encode(secrets.token_bytes(40))
                    .rstrip(b"=")
                    .decode(),
                    "proof": secrets.token_urlsafe(32),
                    "providers": [],
                    "items": [],
                }
                payload = json.dumps(fake).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = do_DELETE = answer

        super().__init__(("127.0.0.1", port), Handler)
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.shutdown()
        self.server_close()
        self.thread.join(10)


# An open council tab: the page's real sessionFetch, with this script's token
# and requests read from stdin so that no process argument holds the token.
TAB_SCRIPT = """
const input = JSON.parse(await new Promise((resolve) => {
  let text = "";
  process.stdin.on("data", (chunk) => { text += chunk; });
  process.stdin.on("end", () => resolve(text));
}));
const { sessionFetch } = await import(input.module);
const location = new URL(input.origin + "/");
const send = (url, options) => fetch(new URL(url, location), options);
const results = [];
for (const [method, path, body] of input.requests) {
  const options = body === null ? { method } : { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const response = await sessionFetch(path, options, input.token, { fetch: send, location });
  results.push({ status: response.status, body: await response.json().catch(() => null) });
}
console.log(JSON.stringify(results));
"""


@unittest.skipUnless(NODE, "Node.js runs the page's request code")
class OpenTabAgainstListenerTests(HermeticTestCase):
    """The review's scenario on real sockets: the page's own request code, the
    real server, and another account's listener on the port while the council
    is stopped."""

    def setUp(self):
        self.enterContext(
            patch.object(uvicorn.Config, "configure_logging", lambda config: None)
        )
        self.port = _free_port()
        self.origin = f"http://127.0.0.1:{self.port}"

    def tab(self, token, requests):
        """Run requests through the page's sessionFetch in Node."""
        result = subprocess.run(
            [NODE, "--input-type=module", "-e", TAB_SCRIPT],
            input=json.dumps(
                {
                    "module": UI_UTILS.as_uri(),
                    "origin": self.origin,
                    "token": token,
                    "requests": requests,
                }
            ),
            capture_output=True,
            text=True,
            timeout=60,
            env={"PATH": str(Path(NODE).parent)},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_open_tab_sends_a_stopped_councils_listener_no_token_and_no_request(self):
        vault = CredentialVault()
        app = create_app(vault=vault)
        token = app.state.launch_token
        db._save(
            {"prompt": "SECRET", "replies": [], "verdict": {}}, effort="low", rounds=1
        )
        # 1. The tab works against the running council.
        stop = _serve(app, self.port)
        try:
            results = self.tab(
                token,
                [
                    ["GET", "/api/history?limit=50&offset=0", None],
                    ["POST", "/api/connections/reset", {"confirm": True}],
                    ["DELETE", "/api/history/999", None],
                ],
            )
        finally:
            stop()
        self.assertEqual([r["status"] for r in results], [200, 200, 404])
        self.assertEqual(results[0]["body"]["items"][0]["prompt"], "SECRET")

        # 2. The council stops; another account listens on its port; the still
        # open tab clicks History and submits an API key.
        squatter = _Squatter(self.port)
        try:
            results = self.tab(
                token,
                [
                    ["GET", "/api/history?limit=50&offset=0", None],
                    [
                        "POST",
                        "/api/connections/api-key",
                        {"provider": "openai", "api_key": "sk-OWNER"},
                    ],
                ],
            )
        finally:
            squatter.stop()
        for result in results:
            self.assertEqual(result["status"], 401)
            self.assertTrue(result["body"]["auth_required"])
            self.assertIn(
                "does not hold this browser's launch token", result["body"]["detail"]
            )
        # The listener got only the challenges: no token, proof or request body.
        self.assertEqual(len(squatter.log), 2)
        for request in squatter.log:
            self.assertRegex(
                request, rb"^GET /auth/challenge\?client=[A-Za-z0-9_-]{43}\n"
            )
            self.assertNotIn(token.encode(), request)
            self.assertNotIn(b"sk-OWNER", request)
            self.assertNotIn(b"authorization", request.lower())

        # 3. The council starts again with the same token file, and the open
        # tab keeps working without the link being opened again.
        restarted = create_app(vault=vault)
        self.assertEqual(restarted.state.launch_token, token)
        stop = _serve(restarted, self.port)
        try:
            results = self.tab(token, [["GET", "/api/history", None]])
        finally:
            stop()
        self.assertEqual(results[0]["status"], 200)
