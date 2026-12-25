"""Hermetic test fixtures: no developer configuration, data, login or network."""

from __future__ import annotations

import os
import socket
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import httpx


def _deny_network(*args, **kwargs):
    raise AssertionError(
        "Real network access is forbidden in tests; install a mock transport"
    )


class AnonymousASGITransport(httpx.ASGITransport):
    """A client that never opened the launch link, such as another local user."""

    launch_session = False


def _with_launch_session(handle):
    """ASGI test clients send the app's launch token as a bearer header, as a
    script does, unless a test sends its own Authorization header or uses
    AnonymousASGITransport. The page signs each request instead; tests of that
    are in test_launch_session."""

    async def handle_async_request(transport, request):
        token = getattr(getattr(transport.app, "state", None), "launch_token", None)
        if (
            token
            and getattr(transport, "launch_session", True)
            and "authorization" not in request.headers
        ):
            request.headers["authorization"] = f"Bearer {token}"
        return await handle(transport, request)

    return handle_async_request


class _IsolatedEnvironment:
    def run(self, result=None):
        # Wrap setUp/asyncSetUp and cleanup as well as the test body. Every test
        # gets a fresh config cache, fake HOME, pricing folder, DB and vault.
        from app import config, db, main, pricing
        from app.auth import launch, vault
        from app.providers import cli_runner

        with (
            tempfile.TemporaryDirectory(prefix="council-test-") as temp,
            ExitStack() as stack,
        ):
            root = Path(temp)
            self.isolated_root = root
            data = root / "data"
            data.mkdir(mode=0o700)
            home = root / "home"
            home.mkdir(mode=0o700)
            # The inherited TMPDIR is a sibling of HOME, so code that wrongly
            # follows it is distinguishable from the per-user cache folder.
            tmp = root / "tmp"
            tmp.mkdir(mode=0o700)
            stack.enter_context(
                patch.dict(
                    os.environ,
                    {
                        "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin",
                        "HOME": str(home),
                        "TMPDIR": str(tmp),
                        "LANG": "C.UTF-8",
                        "VAULT_PATH": str(data / "credentials.vault"),
                        "VAULT_KEY_PATH": str(data / "vault.key"),
                        "COUNCIL_DB_PATH": str(data / "council.db"),
                    },
                    clear=True,
                )
            )
            # tempfile caches its directory on first use (including the call
            # above); forget it so tempfile follows the patched TMPDIR too.
            stack.enter_context(patch.object(tempfile, "tempdir", None))
            stack.enter_context(
                patch.dict(config.Settings.model_config, {"env_file": None})
            )
            # Modules that import DATA_DIR by name keep their own reference.
            for module in (config, db, pricing, vault, launch):
                stack.enter_context(patch.object(module, "DATA_DIR", data))
            # Test clients hold the launch token, and
            # create_app's notice for other launchers stays out of the output.
            stack.enter_context(
                patch.object(
                    httpx.ASGITransport,
                    "handle_async_request",
                    _with_launch_session(httpx.ASGITransport.handle_async_request),
                )
            )
            stack.enter_context(patch.object(main, "_launch_announced", True))
            # Connecting is blocked below, so nothing is found listening.
            stack.enter_context(patch.object(main, "_answers", lambda *_: False))
            if hasattr(cli_runner, "_SCRATCH"):
                stack.enter_context(
                    patch.object(cli_runner, "_SCRATCH", data / "cli-scratch")
                )
            # The isolated root sits in the system temp folder, world-writable
            # /tmp on Linux CI. Only folders inside the root, which tests
            # create, count as shared ancestors of CLI workspaces.
            shared_ancestor = cli_runner._shared_ancestor

            def shared_ancestor_in_root(path: Path) -> Path | None:
                found = shared_ancestor(path)
                return found if found and found.is_relative_to(root.resolve()) else None

            stack.enter_context(
                patch.object(cli_runner, "_shared_ancestor", shared_ancestor_in_root)
            )
            config.get_settings.cache_clear()
            stack.callback(config.get_settings.cache_clear)
            # CWD is isolated too: relative files and subprocess config cannot
            # pick up project files. Test imports use the absolute repo path.
            previous_cwd = Path.cwd()
            os.chdir(root)
            stack.callback(os.chdir, previous_cwd)
            original_connect = socket.socket.connect
            original_connect_ex = socket.socket.connect_ex

            def guarded_connect(sock, address):
                if sock.family in (socket.AF_INET, socket.AF_INET6):
                    return _deny_network()
                return original_connect(sock, address)

            def guarded_connect_ex(sock, address):
                if sock.family in (socket.AF_INET, socket.AF_INET6):
                    return _deny_network()
                return original_connect_ex(sock, address)

            stack.enter_context(patch.object(socket.socket, "connect", guarded_connect))
            stack.enter_context(
                patch.object(socket.socket, "connect_ex", guarded_connect_ex)
            )
            stack.enter_context(patch.object(socket, "getaddrinfo", _deny_network))
            stack.enter_context(
                patch.object(socket, "create_connection", _deny_network)
            )
            return super().run(result)


class HermeticTestCase(_IsolatedEnvironment, unittest.TestCase):
    pass


class HermeticAsyncTestCase(_IsolatedEnvironment, unittest.IsolatedAsyncioTestCase):
    pass


def cli_workspace_base(home: Path) -> Path:
    """Where CLI workspaces must live for this HOME (XDG_CACHE_HOME unset)."""
    cache = home / "Library" / "Caches" if sys.platform == "darwin" else home / ".cache"
    return cache / "ai-agent-council" / "cli-work"


def sign_in_codex() -> Path:
    """A fake Codex login in the test's HOME, which subscription mode needs."""
    login = Path.home() / ".codex" / "auth.json"
    login.parent.mkdir(mode=0o700, exist_ok=True)
    login.write_text('{"fake": "login"}')
    login.chmod(0o600)
    return login


@contextmanager
def mock_provider_http(handler):
    """Inject a transport into SDK HTTP clients, including SDK subclasses.

    The handler keeps the old (client, request) signature to keep fixtures
    readable. No HTTPX send method is patched; HTTP serialization and streaming
    go through the SDK's real transport stack.
    """
    original = httpx.AsyncClient.__init__
    clients = []

    async def respond(request):
        response = await handler(None, request)
        # Messages.stream() expects actual SSE framing, including final usage.
        if "anthropic.com" in str(request.url) and not response.headers.get(
            "content-type", ""
        ).startswith("text/event-stream"):
            import json

            if (
                json.loads(request.content).get("stream")
                and response.status_code == 200
            ):
                body = response.json()
                events = [
                    (
                        "message_start",
                        {
                            "type": "message_start",
                            "message": {
                                **body,
                                "content": [],
                                "stop_reason": None,
                                "usage": {
                                    "input_tokens": body["usage"]["input_tokens"],
                                    "output_tokens": 0,
                                },
                            },
                        },
                    )
                ]
                for index, block in enumerate(body.get("content", [])):
                    events.extend(
                        [
                            (
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": index,
                                    "content_block": block,
                                },
                            ),
                            (
                                "content_block_stop",
                                {"type": "content_block_stop", "index": index},
                            ),
                        ]
                    )
                events.extend(
                    [
                        (
                            "message_delta",
                            {
                                "type": "message_delta",
                                "delta": {
                                    "stop_reason": body.get("stop_reason", "end_turn"),
                                    "stop_sequence": None,
                                },
                                "usage": {
                                    "output_tokens": body["usage"]["output_tokens"]
                                },
                            },
                        ),
                        ("message_stop", {"type": "message_stop"}),
                    ]
                )
                content = "".join(
                    f"event: {kind}\ndata: {json.dumps(value)}\n\n"
                    for kind, value in events
                )
                response = httpx.Response(
                    200,
                    request=request,
                    headers={"content-type": "text/event-stream"},
                    content=content,
                )
        return response

    def init(client, *args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(respond)
        kwargs["trust_env"] = False
        original(client, *args, **kwargs)
        clients.append(client)

    with patch.object(httpx.AsyncClient, "__init__", init):
        yield clients
