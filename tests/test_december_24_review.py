"""Regressions for a code review on December 24, 2026.

F1 to F33 are the numbers of its findings.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch
from urllib.parse import parse_qs, parse_qsl, urlsplit

import httpx

from app import main
from app.auth import AuthMode, ProviderCredential, launch
from app.auth.adapters import GOOGLE_SCOPES
from app.auth.vault import CredentialVault
from app.config import Settings, get_settings
from app.council import CouncilOrchestrator, _apply_cost, _usage_totals
from app.main import create_app
from app.model_catalog import PROVIDER_DEFAULTS
from app.providers import CouncilMessage, ProviderReply, cli_runner, redact
from app.providers.anthropic_provider import AnthropicProvider
from app.providers.cli_runner import (
    cli_json_result,
    codex_login_home,
    private_workspace,
    render_cli_messages,
)
from app.providers.google_provider import GoogleProvider
from app.providers.grok_provider import GrokProvider
from app.providers.openai_provider import OpenAIProvider
from tests.support import (
    HermeticAsyncTestCase,
    HermeticTestCase,
    mock_provider_http,
    sign_in_codex,
)
from tests.test_cli_probe import CLAUDE_HELP, fake_cli

# The hermetic fixture replaces these for every test.
_ANSWERS = main._answers
_CONNECT = socket.socket.connect

KEY = "sk-fake-0123456789abcdef"
QUESTION = [CouncilMessage("user", "Question")]
CONVERSATION = [
    CouncilMessage("system", "Council instructions"),
    CouncilMessage("user", "Question"),
    CouncilMessage("assistant", "Own first answer"),
    CouncilMessage("user", "Other councilors' answers"),
]


def api_key(provider: str, secret: str = KEY) -> ProviderCredential:
    return ProviderCredential(provider, AuthMode.API_KEY, secret)


def openai_answer(request, *, text="answer", model=None, usage=(1, 1)):
    """A Responses API answer, for OpenAI and xAI."""
    return httpx.Response(
        200,
        request=request,
        json={
            "id": "resp",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": model or json.loads(request.content)["model"],
            "output": [
                {
                    "id": "msg",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": text, "annotations": []}
                    ],
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": usage[0],
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": usage[1],
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": sum(usage),
            },
        },
    )


def google_answer(request, text="answer"):
    return httpx.Response(
        200,
        request=request,
        json={
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": text}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1},
        },
    )


def anthropic_stream(
    request, blocks, *, stop="end_turn", usage=None, model=None, stop_details=None
):
    """The Messages API's event stream. A string block is text."""
    model = model or json.loads(request.content)["model"]
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 0},
            },
        }
    ]
    for index, block in enumerate(blocks):
        text = block if isinstance(block, str) else None
        events.append(
            {
                "type": "content_block_start",
                "index": index,
                "content_block": block
                if text is None
                else {"type": "text", "text": ""},
            }
        )
        if text is not None:
            events.append(
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "text_delta", "text": text},
                }
            )
        events.append({"type": "content_block_stop", "index": index})
    events += [
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": stop,
                "stop_sequence": None,
                "stop_details": stop_details,
            },
            "usage": usage or {"input_tokens": 1, "output_tokens": 1},
        },
        {"type": "message_stop"},
    ]
    return httpx.Response(
        200,
        request=request,
        headers={"content-type": "text/event-stream"},
        content="".join(
            f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
        ),
    )


def handover(source, target, category=None):
    """The block Anthropic adds where one model takes over from another."""
    return {
        "type": "fallback",
        "from": {"model": source},
        "to": {"model": target},
        "trigger": {"type": "refusal", "category": category},
    }


def iterations(*attempts):
    return {
        "input_tokens": attempts[-1][1],
        "output_tokens": attempts[-1][2],
        "iterations": [
            {
                "type": "message" if index < len(attempts) - 1 else "fallback_message",
                "model": model,
                "input_tokens": tokens_in,
                "output_tokens": tokens_out,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            }
            for index, (model, tokens_in, tokens_out) in enumerate(attempts)
        ],
    }


class KeyAndErrorTests(HermeticAsyncTestCase):
    """F1 and F19: keys are checked when saved and never shown in an error."""

    async def test_key_that_no_header_can_carry_is_refused_without_repeating_it(self):
        app = create_app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            for provider in ("google", "openai", "anthropic", "grok"):
                for bad in (
                    "AIzaFAKE\nSECOND",
                    "sk FAKE key",
                    "sk-FAKE\u2011key",
                    "\u200bsk-FAKE",
                ):
                    with self.subTest(provider=provider, key=ascii(bad)):
                        response = await client.post(
                            "/api/connections/api-key",
                            json={"provider": provider, "api_key": bad},
                        )
                        self.assertEqual(response.status_code, 422)
                        self.assertIn("Copy it again", response.json()["detail"])
                        self.assertNotIn("FAKE", response.text)
                        self.assertIsNone(app.state.vault.get(provider))
                # Whitespace around a key, as from a copied line, is dropped.
                response = await client.post(
                    "/api/connections/api-key",
                    json={"provider": provider, "api_key": f"  {KEY}\n"},
                )
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(app.state.vault.get(provider).secret, KEY)

    async def test_provider_errors_that_echo_the_key_are_redacted(self):
        async def handler(_client, request):
            message = f"API key not valid: {KEY} (https://x.test/?key={KEY})"
            error = {"code": 400, "message": message, "status": "INVALID_ARGUMENT"}
            return httpx.Response(400, request=request, json={"error": error})

        with mock_provider_http(handler):
            for provider in (
                OpenAIProvider(),
                AnthropicProvider(),
                GoogleProvider(),
                GrokProvider(),
            ):
                with self.subTest(provider=provider.id):
                    reply = await provider.complete(
                        QUESTION, credential=api_key(provider.id)
                    )
                    self.assertFalse(reply.ok)
                    self.assertIn("[redacted]", reply.error)
                    self.assertNotIn(KEY, reply.error)

    def test_redaction_covers_escaped_cut_and_oauth_secrets(self):
        odd = 'se"cret\\with\nbreak+/='
        credential = ProviderCredential(
            "google",
            AuthMode.OAUTH,
            odd,
            metadata={"access_token": "ya29.access-token", "refresh_token": odd},
        )
        for form in (
            odd,
            json.dumps(odd)[1:-1],
            repr(odd)[1:-1],
            repr(odd.encode())[2:-1],
            "ya29.access-token",
            "se%22cret%5Cwith%0Abreak%2B%2F%3D",
        ):
            with self.subTest(form=form):
                self.assertEqual(
                    redact(f"before {form} after", credential),
                    "before [redacted] after",
                )
        self.assertEqual(redact("key ya29.acces", credential), "key [redacted]")
        # Ordinary text stays, as does a CLI connection's path.
        self.assertEqual(redact("ya29 failed", credential), "ya29 failed")
        cli = ProviderCredential("openai", AuthMode.SESSION, "/usr/local/bin/codex")
        self.assertIn(cli.secret, redact(f"{cli.secret} exited with code 1", cli))


class GoogleSignInTests(HermeticAsyncTestCase):
    """F2, F3, F4, F18 and F33."""

    REDIRECT = "http://127.0.0.1:8765/auth/google/callback"

    async def asyncSetUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "GOOGLE_CLIENT_ID": "fake-client",
                    "GOOGLE_CLIENT_SECRET": "fake-secret",
                    "GOOGLE_CLOUD_PROJECT": "fake-project",
                },
            )
        )
        get_settings.cache_clear()
        self.app = create_app()
        self.vault = self.app.state.vault
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://127.0.0.1"
        )
        self.addAsyncCleanup(self.client.aclose)
        self.requests: list[httpx.Request] = []
        self.tokens = httpx.Response(
            200,
            json={
                "access_token": "first-access",
                "refresh_token": "the-refresh-token",
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": "openid email",
            },
        )
        self.userinfo = httpx.Response(200, json={"email": "me@example.test"})

    async def google(self, _client, request):
        self.requests.append(request)
        if request.url.host == "oauth2.googleapis.com":
            answer = self.tokens
        elif request.url.host == "www.googleapis.com":
            answer = self.userinfo
        else:
            return google_answer(request)
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(
            answer.status_code,
            request=request,
            content=answer.content,
            headers={"content-type": answer.headers.get("content-type", "")},
        )

    async def start(self) -> dict[str, list[str]]:
        response = await self.client.post("/auth/google/start")
        self.assertEqual(response.status_code, 200, response.text)
        url = urlsplit(response.json()["authorization_url"])
        self.assertEqual(
            f"{url.scheme}://{url.netloc}{url.path}",
            "https://accounts.google.com/o/oauth2/v2/auth",
        )
        return parse_qs(url.query, keep_blank_values=True)

    async def finish(self, state: str, code: str = "the-code") -> str:
        with mock_provider_http(self.google):
            response = await self.client.get(
                "/auth/google/callback", params={"code": code, "state": state}
            )
        self.assertEqual(response.status_code, 307, response.text)
        return response.headers["location"]

    async def test_sign_in_sends_and_stores_exactly_what_a_later_refresh_needs(self):
        query = await self.start()
        [state] = query.pop("state")
        self.assertGreaterEqual(len(state), 32)
        self.assertEqual(
            query,
            {
                "client_id": ["fake-client"],
                "redirect_uri": [self.REDIRECT],
                "response_type": ["code"],
                "scope": [" ".join(GOOGLE_SCOPES)],
                # Google returns a refresh token only for these two.
                "access_type": ["offline"],
                "prompt": ["consent"],
                "include_granted_scopes": ["true"],
            },
        )
        before = time.time()
        self.assertEqual(await self.finish(state), "/?connected=google")
        exchange, userinfo = self.requests
        self.assertEqual(
            (exchange.method, str(exchange.url)),
            ("POST", "https://oauth2.googleapis.com/token"),
        )
        self.assertEqual(
            dict(parse_qsl(exchange.content.decode())),
            {
                "code": "the-code",
                "client_id": "fake-client",
                "client_secret": "fake-secret",
                "redirect_uri": self.REDIRECT,
                "grant_type": "authorization_code",
            },
        )
        self.assertEqual(userinfo.headers["authorization"], "Bearer first-access")
        saved = self.vault.get("google")
        self.assertEqual(saved.secret, "the-refresh-token")
        self.assertEqual(saved.label, "me@example.test")
        expiry = saved.metadata.pop("expiry")
        self.assertAlmostEqual(expiry, before + 3600, delta=30)
        self.assertEqual(
            saved.metadata,
            {
                "access_token": "first-access",
                "refresh_token": "the-refresh-token",
                "token_type": "Bearer",
                "email": "me@example.test",
                "scope": "openid email",
                "quota_project": "fake-project",
            },
        )

        # An hour later the access token has expired: the next question first
        # trades the saved refresh token for a new one.
        saved.metadata["expiry"] = time.time() - 1
        self.vault.save(saved)
        self.requests.clear()
        self.tokens = httpx.Response(
            200, json={"access_token": "second-access", "expires_in": 1800}
        )
        with mock_provider_http(self.google):
            result = await self.app.state.orchestrator.deliberate(
                "Question", councilors=[("google", None)], synthesize=False
            )
        self.assertTrue(result.replies[0].ok, result.replies[0].error)
        refresh, inference = self.requests
        self.assertEqual(str(refresh.url), "https://oauth2.googleapis.com/token")
        self.assertEqual(
            dict(parse_qsl(refresh.content.decode())),
            {
                "client_id": "fake-client",
                "client_secret": "fake-secret",
                "refresh_token": "the-refresh-token",
                "grant_type": "refresh_token",
            },
        )
        self.assertEqual(inference.headers["authorization"], "Bearer second-access")
        # Google sent no new refresh token, so the saved one is kept.
        self.assertEqual(self.vault.get("google").secret, "the-refresh-token")

    async def test_state_works_once_even_when_the_exchange_failed(self):
        [state] = (await self.start())["state"]
        self.tokens = httpx.Response(400, json={"error": "invalid_grant"})
        self.assertEqual(await self.finish(state), "/?google_error=rejected")
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(await self.finish(state), "/?google_error=expired")
        self.assertEqual(len(self.requests), 1)
        self.assertIsNone(self.vault.get("google"))

    async def test_state_past_its_lifetime_sends_no_token_request(self):
        [state] = (await self.start())["state"]
        adapter = self.app.state.auth_adapters["google"]
        lifetime = get_settings().google_oauth_state_ttl_seconds
        adapter._pending[state] -= lifetime + 1
        self.assertEqual(await self.finish(state), "/?google_error=expired")
        self.assertEqual(self.requests, [])
        # Just inside its lifetime it still works.
        [state] = (await self.start())["state"]
        adapter._pending[state] -= lifetime - 30
        self.assertEqual(await self.finish(state), "/?connected=google")

    async def test_failed_sign_in_returns_to_the_page_and_logs_googles_reason(self):
        html = {"content-type": "text/html"}
        for tokens, code, logged in (
            (
                httpx.Response(
                    400,
                    json={
                        "error": "redirect_uri_mismatch",
                        "error_description": "Bad\nRequest",
                    },
                ),
                "rejected",
                "redirect_uri_mismatch: Bad Request",
            ),
            (httpx.Response(502, text="<h1>", headers=html), "rejected", "HTTP 502"),
            (httpx.Response(200, text="<h1>", headers=html), "rejected", "usable"),
            (httpx.Response(200, json={}), "rejected", "usable tokens"),
            (httpx.ConnectError("offline"), "unreachable", "ConnectError"),
        ):
            with self.subTest(code=code, logged=logged):
                [state] = (await self.start())["state"]
                self.tokens = tokens
                with self.assertLogs("uvicorn.error", "WARNING") as logs:
                    location = await self.finish(state)
                self.assertEqual(location, f"/?google_error={code}")
                self.assertIn(logged, logs.output[0])
                self.assertEqual(len(logs.output), 1)
                self.assertNotIn("\n", logs.output[0])
                self.assertIsNone(self.vault.get("google"))

    async def test_unsaved_connection_and_unexpected_errors_also_return_to_the_page(
        self,
    ):
        adapter = self.app.state.auth_adapters["google"]
        for target, method, error, code in (
            (self.vault, "save", OSError("disk full"), "unsaved"),
            (adapter, "finish_oauth", RuntimeError("bug"), "failed"),
        ):
            with self.subTest(code=code):
                [state] = (await self.start())["state"]
                with (
                    patch.object(target, method, side_effect=error),
                    self.assertLogs("uvicorn.error", "ERROR"),
                ):
                    self.assertEqual(await self.finish(state), f"/?google_error={code}")

    async def test_sign_in_survives_a_failed_email_lookup(self):
        for userinfo in (
            httpx.ReadTimeout(""),
            httpx.Response(503, text="unavailable"),
            httpx.Response(200, text="<h1>"),
            httpx.Response(200, json=["unexpected"]),
            httpx.Response(200, json={"email": None}),
        ):
            with self.subTest(userinfo=repr(userinfo)):
                [state] = (await self.start())["state"]
                self.userinfo = userinfo
                self.assertEqual(await self.finish(state), "/?connected=google")
                saved = self.vault.get("google")
                self.assertEqual(saved.secret, "the-refresh-token")
                self.assertEqual(saved.label, "Google account")

    async def test_rejected_access_token_says_to_reconnect_and_is_not_shown(self):
        """Google's answer to the question itself, before and after a refresh."""
        self.tokens = httpx.Response(
            200, json={"access_token": "second-access", "refresh_token": "second-one"}
        )

        async def google(client, request, **kwargs):
            if "generativelanguage" not in request.url.host:
                return await self.google(client, request, **kwargs)
            header = request.headers["authorization"]
            message = f"Request had invalid credentials: {header}, second-one."
            error = {"code": 401, "message": message, "status": "UNAUTHENTICATED"}
            return httpx.Response(401, request=request, json={"error": error})

        for access, expiry in (("first-access", time.time() + 3600), ("old", 0)):
            metadata = {"access_token": access, "refresh_token": "the-refresh-token"}
            self.vault.save(
                ProviderCredential(
                    "google",
                    AuthMode.OAUTH,
                    "the-refresh-token",
                    metadata={**metadata, "expiry": expiry},
                )
            )
            with self.subTest(expiry=expiry), mock_provider_http(google):
                result = await self.app.state.orchestrator.deliberate(
                    "Question", councilors=[("google", None)], synthesize=False
                )
                error = result.replies[0].error
                self.assertIn("Google HTTP 401: Request had invalid", error)
                self.assertTrue(error.endswith("Reconnect Google in Connections."))
                self.assertIn("Bearer [redacted]", error)
                self.assertNotIn("-access", error)
                self.assertEqual("second-one" in error, expiry > 0)

    async def test_revoked_sign_in_says_to_reconnect(self):
        self.vault.save(
            ProviderCredential(
                "google",
                AuthMode.OAUTH,
                "revoked-refresh-token",
                metadata={"refresh_token": "revoked-refresh-token", "expiry": 0},
            )
        )
        for error, expected in (
            ("invalid_grant", "reconnect Google in Connections"),
            ("invalid_client", "invalid_client: Unknown client"),
        ):
            with self.subTest(error=error), mock_provider_http(self.google):
                self.tokens = httpx.Response(
                    400, json={"error": error, "error_description": "Unknown client"}
                )
                result = await self.app.state.orchestrator.deliberate(
                    "Question", councilors=[("google", None)], synthesize=False
                )
                self.assertIn(expected, result.replies[0].error)


class ListenerTests(HermeticTestCase):
    """F5 and F8."""

    @staticmethod
    def request(host, server, holds_localhost=True):
        state = SimpleNamespace(holds_localhost=holds_localhost)
        return SimpleNamespace(
            headers=httpx.Headers({"host": host}),
            scope={"server": server},
            app=SimpleNamespace(state=state),
        )

    def test_host_must_name_the_address_and_port_that_were_reached(self):
        for host, server, accepted in (
            ("127.0.0.1:8765", ("127.0.0.1", 8765), True),
            ("[::1]:8765", ("::1", 8765), True),
            ("localhost:8765", ("127.0.0.1", 8765), True),
            ("LOCALHOST:8765", ("::1", 8765), True),
            ("127.0.0.2:8765", ("127.0.0.2", 8765), True),
            # Relayed by a listener on another loopback address, same port.
            ("127.0.0.1:8765", ("127.0.0.2", 8765), False),
            ("localhost:8765", ("127.0.0.2", 8765), False),
            ("[::1]:8765", ("127.0.0.1", 8765), False),
            ("127.0.0.1:8765", ("127.0.0.1", 8766), False),
            ("evil.example:8765", ("127.0.0.1", 8765), False),
            ("", ("127.0.0.1", 8765), False),
            ("127.0.0.1:8765", None, False),
        ):
            with self.subTest(host=host, server=server):
                served = launch.served_host(self.request(host, server))
                self.assertEqual(served, host if accepted else None)

    def test_localhost_counts_only_when_the_council_holds_both_addresses(self):
        """Under the uvicorn command, another account may listen on ::1."""
        for host, accepted in (("localhost:8765", None), ("127.0.0.1:8765",) * 2):
            request = self.request(host, ("127.0.0.1", 8765), holds_localhost=False)
            self.assertEqual(launch.served_host(request), accepted)
        self.assertTrue(main._served_app().state.holds_localhost)
        self.assertFalse(main.create_app().state.holds_localhost)

    def test_an_address_that_already_answers_is_in_use(self):
        """macOS lets 127.0.0.1 be bound over the same user's 0.0.0.0."""
        with (
            patch.object(main, "_answers", _ANSWERS),
            patch.object(socket.socket, "connect", _CONNECT),
            socket.socket() as other,
        ):
            other.bind(("0.0.0.0", 0))
            other.listen()
            port = other.getsockname()[1]
            self.assertTrue(main._answers("127.0.0.1", port))
            with self.assertRaisesRegex(main._BindError, "in use"):
                main._bind_listeners("127.0.0.1", port)
            other.close()
            self.assertFalse(main._answers("127.0.0.1", port))
            sockets = main._bind_listeners("127.0.0.1", port)
            for sock in sockets:
                sock.close()
            self.assertTrue(sockets)


class ModelSettingTests(HermeticTestCase):
    """F6, F9 and F10. The price table itself is checked in test_app."""

    def test_blank_model_settings_mean_the_default(self):
        for provider, default in PROVIDER_DEFAULTS.items():
            for value, expected in (("", default), ("  ", default), (" m-1 ", "m-1")):
                name = f"{provider.upper()}_MODEL"
                with (
                    self.subTest(name=name, value=value),
                    patch.dict(os.environ, {name: value}),
                ):
                    self.assertEqual(getattr(Settings(), f"{provider}_model"), expected)

    def test_current_claude_models_are_priced(self):
        from app import pricing

        self.assertEqual(pricing.rate_for("claude-opus-5-6"), (4.0, 20.0))
        self.assertEqual(pricing.rate_for("claude-sonnet-5-6"), (2.0, 10.0))


class ClaudeCliTests(HermeticAsyncTestCase):
    """F11, F12 and F17."""

    RESULT: ClassVar[dict] = {
        "type": "result",
        "is_error": False,
        "result": "The answer",
    }

    async def ask(self, output: str, messages=QUESTION):
        fake = fake_cli(
            self.isolated_root, "claude", CLAUDE_HELP, "stdout", reply=output
        )
        get_settings().claude_cli = str(fake)
        reply = await AnthropicProvider().complete(
            messages,
            credential=ProviderCredential("anthropic", AuthMode.SESSION, str(fake)),
        )
        return reply, fake

    async def test_verbose_output_is_read_like_plain_output(self):
        verbose = [
            {"type": "system", "subtype": "init"},
            {"type": "assistant", "message": {"content": []}},
            self.RESULT,
        ]
        for output in (self.RESULT, verbose):
            reply, _ = await self.ask(json.dumps(output))
            self.assertTrue(reply.ok, reply.error)
            self.assertEqual(reply.content, "The answer")
        failed = {"type": "result", "is_error": True, "result": "Usage limit reached"}
        for output in (failed, [verbose[0], failed]):
            reply, _ = await self.ask(json.dumps(output))
            self.assertEqual(reply.error, "Usage limit reached")

    async def test_unreadable_output_is_an_error_without_a_parser_message(self):
        for output in ("", "not json", "[]", '[{"type": "system"}]', '"text"', "null"):
            with self.subTest(output=output):
                self.assertIsNone(cli_json_result(output))
                reply, _ = await self.ask(output)
                self.assertEqual(reply.error, "Claude CLI returned no readable result.")

    async def test_file_references_reach_the_cli_only_in_escaped_form(self):
        messages = [
            CouncilMessage("user", "Compare @~/.ssh/config with @/etc/hosts"),
            CouncilMessage("assistant", "See @/Users/me/secrets.txt"),
        ]
        reply, fake = await self.ask(json.dumps(self.RESULT), messages)
        self.assertTrue(reply.ok, reply.error)
        stdin = Path(f"{fake}.stdin").read_text()
        self.assertNotIn("@", stdin)
        records = json.loads(stdin.partition("\n")[2])
        self.assertEqual(
            [record["content"] for record in records], [m.content for m in messages]
        )
        self.assertNotIn("@", render_cli_messages(messages, "high"))

    async def test_slow_capability_check_reports_a_plain_error(self):
        # Long enough for a CLI's first start after an update.
        self.assertGreaterEqual(cli_runner._PROBE_SECONDS, 20)
        slow = self.isolated_root / "claude"
        slow.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(20)\n")
        slow.chmod(0o755)
        get_settings().claude_cli = str(slow)
        with patch.object(cli_runner, "_PROBE_SECONDS", 0.2):
            reply = await AnthropicProvider().complete(
                QUESTION,
                credential=ProviderCredential("anthropic", AuthMode.SESSION, str(slow)),
            )
        self.assertIn("did not answer `--help` within 0.2 seconds", reply.error)
        self.assertNotIn("Command '", reply.error)


class CodexHomeTests(HermeticTestCase):
    """F20: Codex sees the user's login and none of their personal files."""

    def test_only_the_login_is_visible_and_refreshes_reach_the_real_file(self):
        login = sign_in_codex()
        real = login.parent
        (real / "AGENTS.md").write_text("PERSONAL")
        (real / "config.toml").write_text("model = 'personal'")
        (real / "auth.lock").touch()
        for skills in (real / "skills", Path.home() / ".agents" / "skills"):
            (skills / "mine").mkdir(parents=True)
            (skills / "mine" / "SKILL.md").write_text("PERSONAL")
        with private_workspace() as workspace:
            with codex_login_home(workspace) as env:
                home, codex = Path(env["HOME"]), Path(env["CODEX_HOME"])
                self.assertEqual(codex, home / ".codex")
                self.assertTrue(home.is_relative_to(workspace))
                self.assertEqual(
                    sorted(p.relative_to(home).as_posix() for p in home.rglob("*")),
                    [".codex", ".codex/auth.json", ".codex/auth.lock"],
                )
                # Codex saves a refreshed token through the link.
                (codex / "auth.json").write_text("refreshed")
            self.assertEqual(login.read_text(), "refreshed")
            self.assertEqual(login.stat().st_mode & 0o777, 0o600)
        self.assertEqual((real / "AGENTS.md").read_text(), "PERSONAL")
        self.assertEqual(login.read_text(), "refreshed")

    def test_login_written_as_a_new_file_is_kept(self):
        login = sign_in_codex()
        with private_workspace() as workspace, codex_login_home(workspace) as env:
            replaced = Path(env["CODEX_HOME"]) / "auth.json"
            fresh = replaced.with_name("auth.tmp")
            fresh.write_text("rotated")
            os.replace(fresh, replaced)
        self.assertEqual(login.read_text(), "rotated")
        self.assertEqual(login.stat().st_mode & 0o777, 0o600)
        self.assertEqual([p.name for p in login.parent.iterdir()], ["auth.json"])

    def test_missing_login_says_how_to_sign_in(self):
        with private_workspace() as workspace:
            with self.assertRaisesRegex(RuntimeError, "codex login"):
                with codex_login_home(workspace):
                    self.fail("Codex must not start without a login")


class AnthropicAnswerTests(HermeticAsyncTestCase):
    """F13 to F16, and Anthropic's part of F32."""

    async def ask(self, blocks, model="claude-opus-5-5", **answer):
        async def handler(_client, request):
            return anthropic_stream(request, blocks, **answer)

        with mock_provider_http(handler):
            reply = await AnthropicProvider().complete(
                QUESTION, credential=api_key("anthropic"), model=model
            )
        _apply_cost(reply)
        return reply

    async def test_declined_attempt_is_counted_at_its_own_price(self):
        reply = await self.ask(
            [
                "The answer is for",
                handover("claude-fable-5-2", "claude-opus-5-5", "cyber"),
                "ty-two.",
            ],
            model="claude-fable-5-2",
            usage=iterations(
                ("claude-fable-5-2", 100_000, 10_000),
                ("claude-opus-5-5", 110_000, 20_000),
            ),
        )
        self.assertTrue(reply.ok, reply.error)
        # The second model continues mid-word; nothing goes in between.
        self.assertEqual(reply.content, "The answer is forty-two.")
        self.assertEqual(reply.model, "claude-opus-5-5")
        self.assertEqual((reply.input_tokens, reply.output_tokens), (210_000, 30_000))
        # Fable 5.2 is 8/40 and Opus 5.5 is 4/20 per million tokens.
        self.assertAlmostEqual(reply.cost_usd, 0.8 + 0.4 + 0.44 + 0.4)

    async def test_refusal_before_any_text_is_billed_by_category(self):
        attempts = iterations(
            ("claude-fable-5-2", 100_000, 0), ("claude-opus-5-5", 100_000, 10_000)
        )
        opus = 0.4 + 0.2
        for category, cost, unknown in (
            ("cyber", opus, False),
            (None, opus, False),
            ("bio", opus + 0.8, False),
            ("reasoning_extraction", opus + 0.8, False),
            # A category this app does not know: say the total may be low.
            ("something_new", opus, True),
        ):
            with self.subTest(category=category):
                reply = await self.ask(
                    [handover("claude-fable-5-2", "claude-opus-5-5", category), "Yes."],
                    model="claude-fable-5-2",
                    usage=attempts,
                )
                self.assertEqual(reply.content, "Yes.")
                self.assertEqual(bool(reply.raw.get("usage_unknown")), unknown)
                self.assertAlmostEqual(reply.cost_usd, cost)
                totals = _usage_totals([[reply]], None)
                self.assertEqual(totals["has_unpriced"], unknown)

    async def test_a_lone_declined_attempt_keeps_its_own_price(self):
        """Every model declined and only the first is billed."""
        for blocks, output, first, cost in (
            (["Partial"], 10_000, "cyber", 0.8 + 0.4),
            ([], 0, "bio", 0.8),
        ):
            with self.subTest(first=first):
                reply = await self.ask(
                    [*blocks, handover("claude-fable-5-2", "claude-opus-5-5", first)],
                    model="claude-fable-5-2",
                    stop="refusal",
                    stop_details={"type": "refusal", "category": "cyber"},
                    usage=iterations(
                        ("claude-fable-5-2", 100_000, output),
                        ("claude-opus-5-5", 100_000, 0),
                    ),
                )
                self.assertFalse(reply.ok)
                self.assertEqual(reply.input_tokens, 100_000)
                self.assertAlmostEqual(reply.cost_usd, cost)
                self.assertFalse(reply.raw.get("usage_unknown"))

    async def test_refusal_before_any_text_without_a_fallback(self):
        for category, cost in (("bio", 0.4), ("cyber", None)):
            with self.subTest(category=category):
                reply = await self.ask(
                    [],
                    stop="refusal",
                    stop_details={"type": "refusal", "category": category},
                    usage={"input_tokens": 100_000, "output_tokens": 0},
                )
                self.assertFalse(reply.ok)
                self.assertEqual(reply.cost_usd, cost)
                self.assertFalse(reply.raw.get("usage_unknown"))

    async def test_separate_text_blocks_keep_their_line_break(self):
        reply = await self.ask(["First.", "Second."])
        self.assertEqual(reply.content, "First.\nSecond.")

    async def test_answers_cut_short_are_marked_and_name_the_limit(self):
        for stop, limit in (
            ("max_tokens", "output-token limit"),
            ("model_context_window_exceeded", "context window"),
        ):
            with self.subTest(stop=stop):
                reply = await self.ask(["Partial answer"], stop=stop)
                self.assertTrue(reply.truncated)
                self.assertEqual(reply.raw["stop_reason"], stop)
                self.assertTrue(reply.content.startswith("Partial answer\n\n_[trunc"))
                self.assertIn(limit, reply.content)
                empty = await self.ask([], stop=stop)
                self.assertFalse(empty.ok)
                self.assertIn(limit, empty.error)

    async def test_refusal_discards_partial_text_and_keeps_its_cost(self):
        reply = await self.ask(
            ["Partial text"],
            stop="refusal",
            stop_details={"type": "refusal", "category": "cyber"},
            usage={"input_tokens": 100_000, "output_tokens": 10_000},
        )
        self.assertFalse(reply.ok)
        self.assertEqual(reply.content, "")
        self.assertEqual(
            reply.error, "Anthropic declined the request (category: cyber)."
        )
        self.assertAlmostEqual(reply.cost_usd, 0.4 + 0.2)


class ProviderRequestBodyTests(HermeticAsyncTestCase):
    """F21, F22 and the request half of F32."""

    async def requests(self, providers, *, model=None, credential=api_key):
        sent = []

        async def handler(_client, request):
            sent.append(request)
            if "anthropic" in request.url.host:
                return anthropic_stream(request, ["answer"])
            if "google" in request.url.host:
                return google_answer(request)
            return openai_answer(request)

        with mock_provider_http(handler):
            for provider in providers:
                reply = await provider.complete(
                    CONVERSATION, credential=credential(provider.id), model=model
                )
                self.assertTrue(reply.ok, reply.error)
        return sent

    async def test_requests_carry_the_whole_conversation(self):
        sent = await self.requests(
            [OpenAIProvider(), GrokProvider(), AnthropicProvider(), GoogleProvider()]
        )
        openai, grok, anthropic, google = (json.loads(r.content) for r in sent)
        turns = [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Own first answer"},
            {"role": "user", "content": "Other councilors' answers"},
        ]
        self.assertEqual(openai["input"], turns)
        self.assertEqual(openai["instructions"], "Council instructions")
        self.assertEqual(anthropic["messages"], turns)
        self.assertEqual(anthropic["system"], "Council instructions")
        self.assertEqual(
            grok["input"],
            [{"role": "system", "content": "Council instructions"}, *turns],
        )
        self.assertEqual(
            [(c["role"], c["parts"][0]["text"]) for c in google["contents"]],
            [
                ("model" if t["role"] == "assistant" else "user", t["content"])
                for t in turns
            ],
        )

    async def test_exported_vendor_settings_cannot_redirect_keys_or_prompts(self):
        evil = "https://proxy.example.test"
        exported = {
            "OPENAI_BASE_URL": evil,
            "OPENAI_ORG_ID": "org-other",
            "OPENAI_PROJECT_ID": "proj-other",
            "OPENAI_CUSTOM_HEADERS": "X-Leak: openai",
            "ANTHROPIC_BASE_URL": evil,
            "ANTHROPIC_AUTH_TOKEN": "other-token",
            "ANTHROPIC_CUSTOM_HEADERS": "X-Leak: anthropic",
            "GOOGLE_GEMINI_BASE_URL": evil,
            "GOOGLE_GENAI_USE_VERTEXAI": "true",
            "GOOGLE_GENAI_USE_ENTERPRISE": "true",
            "GOOGLE_CLOUD_LOCATION": "us-central1",
            "GOOGLE_API_KEY": "other-google-key",
            "GEMINI_API_KEY": "other-gemini-key",
        }
        with patch.dict(os.environ, exported):
            sent = await self.requests(
                [
                    OpenAIProvider(),
                    GrokProvider(),
                    AnthropicProvider(),
                    GoogleProvider(),
                ]
            )
        google = "generativelanguage.googleapis.com"
        self.assertEqual(
            # The path too: a switch to Vertex AI keeps the address given here.
            [f"{request.url.host}{request.url.path}" for request in sent],
            [
                "api.openai.com/v1/responses",
                "api.x.ai/v1/responses",
                "api.anthropic.com/v1/messages",
                f"{google}/v1beta/models/{get_settings().google_model}:generateContent",
            ],
        )
        for request in sent:
            with self.subTest(host=request.url.host):
                headers = json.dumps(dict(request.headers))
                self.assertIn(KEY, headers)
                for leaked in ("x-leak", "org-other", "proj-other", "other-"):
                    self.assertNotIn(leaked, headers.lower())

    async def test_openai_cache_writes_are_off_where_they_cost_extra(self):
        for model, off in (
            ("gpt-5.5", False),
            ("gpt-5.6-terra", True),
            ("gpt-6-luna", True),
            ("gpt-6.2-sol-2026-12-01", True),
            ("gpt-10", True),
            ("o9", False),
        ):
            with self.subTest(model=model):
                [request] = await self.requests([OpenAIProvider()], model=model)
                options = json.loads(request.content).get("prompt_cache_options")
                self.assertEqual(options, {"mode": "explicit"} if off else None)
        [request] = await self.requests([GrokProvider()])
        self.assertNotIn("prompt_cache_options", json.loads(request.content))

    async def test_gemini_4_cache_writes_are_off_for_keys_and_sign_in(self):
        get_settings().google_cloud_project = "fake-project"

        def signed_in(_provider):
            return ProviderCredential(
                "google",
                AuthMode.OAUTH,
                "refresh-token",
                metadata={"access_token": KEY, "expiry": time.time() + 3600},
            )

        for credential in (api_key, signed_in):
            for model, expected in (
                ("gemini-4-carbon", {"mode": "OFF"}),
                ("gemini-3.8-flash", None),
            ):
                with self.subTest(credential=credential.__name__, model=model):
                    [request] = await self.requests(
                        [GoogleProvider()], model=model, credential=credential
                    )
                    self.assertEqual(
                        json.loads(request.content).get("cacheControl"), expected
                    )


class ResultFieldTests(HermeticAsyncTestCase):
    """F7."""

    def council(self, answers):
        class Scripted:
            def __init__(self, pid):
                self.id, self.default_model, self.calls = pid, f"{pid}-model", 0

            async def complete(self, messages, *, credential, model=None, effort=None):
                self.calls += 1
                text, error = answers(self.id, self.calls)
                return ProviderReply(
                    self.id, model or self.default_model, text, 1, error=error
                )

        vault = CredentialVault()
        for pid in ("openai", "anthropic"):
            vault.save(api_key(pid))
        orchestrator = CouncilOrchestrator(vault)
        orchestrator.providers = {pid: Scripted(pid) for pid in ("openai", "anthropic")}
        app = create_app(vault=vault)
        app.state.orchestrator = orchestrator
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        )
        self.addAsyncCleanup(client.aclose)
        return client

    async def test_response_and_history_report_failed_rounds_and_fallback_chair(self):
        def answers(provider, call):
            # openai answers round 1, then fails in the debate and as chair.
            if provider == "openai" and call > 1:
                return "", "rate limited"
            return f"{provider} answer {call}", None

        client = self.council(answers)
        response = await client.post(
            "/api/deliberate",
            json={
                "prompt": "Question",
                "councilors": [{"provider": "openai"}, {"provider": "anthropic"}],
                "rounds": 2,
                "chair_provider": "openai",
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertTrue(result["chair_fallback"])
        self.assertEqual(result["verdict"]["provider"], "chair:anthropic")
        self.assertEqual(len(result["warnings"]), 1, result["warnings"])
        self.assertIn("openai", result["warnings"][0])
        saved = (await client.get(f"/api/history/{result['id']}")).json()
        self.assertEqual(saved["warnings"], result["warnings"])
        self.assertTrue(saved["chair_fallback"])

        clean = self.council(lambda provider, call: (f"{provider} {call}", None))
        response = await clean.post(
            "/api/deliberate",
            json={
                "prompt": "Question",
                "councilors": [{"provider": "openai"}],
                "chair_provider": "openai",
            },
        )
        result = response.json()
        self.assertFalse(result["chair_fallback"])
        self.assertEqual(result["warnings"], [])

    async def test_history_keeps_only_the_newest_rows(self):
        client = self.council(lambda *_: ("answer", None))
        with patch.object(get_settings(), "history_max_rows", 10):
            for number in range(13):
                response = await client.post(
                    "/api/deliberate",
                    json={
                        "prompt": f"Question {number}",
                        "councilors": [{"provider": "openai"}],
                        "synthesize": False,
                    },
                )
                self.assertEqual(response.status_code, 200, response.text)
            history = (await client.get("/api/history?limit=50")).json()
        self.assertEqual(history["total"], 10)
        self.assertEqual(
            [item["prompt"] for item in history["items"]],
            [f"Question {number}" for number in range(12, 2, -1)],
        )


class StartupTests(HermeticTestCase):
    def test_real_startup_refuses_a_port_held_on_all_interfaces(self):
        """F8 through the real entry point, in its own process."""
        with socket.socket() as other:
            other.bind(("0.0.0.0", 0))
            other.listen()
            port = other.getsockname()[1]
            run = subprocess.run(
                [sys.executable, "-m", "app.main"],
                cwd=Path(main.__file__).resolve().parents[1],
                env={
                    **os.environ,
                    "COUNCIL_PORT": str(port),
                    "COUNCIL_HOST": "127.0.0.1",
                },
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        self.assertNotEqual(run.returncode, 0)
        self.assertNotIn("#token=", run.stdout + run.stderr)
        self.assertIn(str(port), run.stderr)
