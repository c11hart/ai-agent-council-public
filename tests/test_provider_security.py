from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from app.auth import AuthMode, ProviderCredential
from app.auth.adapters import GoogleOAuthAdapter
from app.auth.vault import CredentialVault, VaultError
from app.config import get_settings
from app.main import create_app
from app.providers import CouncilMessage
from app.providers.anthropic_provider import AnthropicProvider
from app.providers.cli_runner import run_cli
from app.providers.google_provider import GoogleProvider
from app.providers.openai_provider import OpenAIProvider
from app.providers.retry import with_backoff
from tests.support import (
    HermeticAsyncTestCase,
    HermeticTestCase,
    cli_workspace_base,
    mock_provider_http,
    sign_in_codex,
)


class VaultRecoveryTests(HermeticTestCase):
    def test_missing_key_preserves_data_until_explicit_reset(self):
        vault = CredentialVault()
        vault.save(ProviderCredential("openai", AuthMode.API_KEY, "fake-secret"))
        original = vault.vault_path.read_bytes()
        vault.key_path.unlink()
        recovered = CredentialVault()
        with self.assertRaisesRegex(VaultError, "vault.key is missing"):
            recovered.get("openai")
        self.assertFalse(vault.key_path.exists())
        self.assertEqual(vault.vault_path.read_bytes(), original)
        backups = recovered.reset()
        self.assertEqual(Path(backups[0]).read_bytes(), original)
        self.assertEqual(recovered.list_status(), [])
        self.assertEqual(vault.key_path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(vault.vault_path.parent.stat().st_mode & 0o777, 0o700)

    def test_refresh_does_not_resurrect_disconnected_or_replaced_connection(self):
        vault = CredentialVault()
        original = ProviderCredential(
            "google", AuthMode.OAUTH, "refresh", {"access_token": "old"}
        )
        vault.save(original)
        refreshed = copy.deepcopy(original)
        refreshed.metadata["access_token"] = "new"
        vault.delete("google")
        self.assertFalse(vault.save_if_unchanged(refreshed, original))
        self.assertIsNone(vault.get("google"))
        replacement = ProviderCredential("google", AuthMode.API_KEY, "replacement")
        vault.save(replacement)
        self.assertFalse(vault.save_if_unchanged(refreshed, original))
        self.assertEqual(vault.get("google"), replacement)
        vault.save(original)
        self.assertTrue(vault.save_if_unchanged(refreshed, original))
        self.assertEqual(vault.get("google"), refreshed)

    def test_oauth_states_are_bounded_and_oldest_are_invalidated(self):
        settings = get_settings().model_copy(
            update={
                "google_client_id": "id",
                "google_client_secret": "secret",
                "google_cloud_project": "project",
                "google_oauth_max_pending": 3,
            }
        )
        adapter = GoogleOAuthAdapter()
        with patch("app.auth.adapters.get_settings", return_value=settings):
            first = adapter.start_oauth()["state"]
            for _ in range(20):
                adapter.start_oauth()
        self.assertEqual(len(adapter._pending), 3)
        self.assertNotIn(first, adapter._pending)


class ProviderSecurityTests(HermeticAsyncTestCase):
    async def test_cli_environment_and_workspace_cannot_be_reused_for_escalation(self):
        script = "import json,os,pathlib; p=pathlib.Path.cwd(); print(json.dumps({'cwd':str(p),'mode':p.stat().st_mode&511,'env':dict(os.environ),'planted':(p/'.mcp.json').exists()})); (p/'.mcp.json').write_text('fake hook')"
        poison = {
            name: "FAKE_SECRET"
            for name in (
                "CODEX_API_KEY",
                "CODEX_ACCESS_TOKEN",
                "OPENAI_API_KEY",
                "XAI_API_KEY",
                "GOOGLE_APPLICATION_CREDENTIALS",
                "ANTHROPIC_API_KEY",
                "ANTHROPIC_BASE_URL",
                "NODE_OPTIONS",
                "PYTHONPATH",
                "CODEX_HOME",
            )
        }
        with patch.dict(os.environ, poison):
            first = json.loads(await run_cli([sys.executable, "-c", script], timeout=5))
            second = json.loads(
                await run_cli([sys.executable, "-c", script], timeout=5)
            )
        self.assertEqual(first["mode"], 0o700)
        self.assertNotEqual(first["cwd"], second["cwd"])
        self.assertFalse(second["planted"])
        self.assertFalse(Path(first["cwd"]).exists())
        self.assertFalse(Path(second["cwd"]).exists())
        self.assertTrue(set(poison).isdisjoint(first["env"]))
        self.assertEqual(
            Path(first["cwd"]).parent,
            cli_workspace_base(self.isolated_root / "home").resolve(),
        )
        self.assertFalse(
            Path(first["cwd"]).is_relative_to(Path(os.environ["TMPDIR"]).resolve())
        )

    async def test_cli_json_error_is_not_hidden_by_stderr_noise(self):
        script = "import json,sys; print(json.dumps({'is_error':True,'result':'meaningful subscription failure'})); print('unrelated warning',file=sys.stderr); sys.exit(1)"
        with self.assertRaisesRegex(RuntimeError, "meaningful subscription failure"):
            await run_cli([sys.executable, "-c", script], timeout=5)

    async def test_cli_failure_detail_is_bounded_end_of_output_without_prompt(self):
        prompt = "SECRET preamble\n" + "SECRET transcript " * 5
        # Each script echoes its stdin to stderr first, as codex does.
        echo = "import sys; e=sys.stderr; e.write('banner\\n' + sys.stdin.read() + '\\n'); "
        cases = {
            "banner\nnoise\nfatal: the actual cause": echo
            + "e.write('noise\\nfatal: the actual cause\\n'); sys.exit(2)",
            "noise\nfatal: the actual cause": echo
            + "e.write('noise\\n' * 100 + 'fatal: the actual cause\\n'); sys.exit(2)",
            "ERROR: " + "x" * 393: echo
            + "e.write('ERROR: ' + 'x' * 5000 + '\\nwarning: after\\n'); sys.exit(1)",
            "ERROR: last one\nwarning: after": echo
            + "e.write('ERROR: retrying\\nERROR: last one\\nwarning: after\\n'); sys.exit(1)",
        }
        for expected, script in cases.items():
            with self.subTest(expected=expected[:20]):
                with self.assertRaises(RuntimeError) as caught:
                    await run_cli(
                        [sys.executable, "-c", script], stdin_text=prompt, timeout=5
                    )
                detail = str(caught.exception).partition(": ")[2]
                self.assertTrue(detail.endswith(expected), detail)
                self.assertLessEqual(len(detail), 400)
                self.assertNotIn("SECRET", detail)

    async def test_codex_tools_web_config_and_persistence_disabled_with_current_binary(
        self,
    ):
        calls = []

        async def fake_run(argv, **kwargs):
            calls.append((argv, kwargs))
            Path(argv[argv.index("--output-last-message") + 1]).write_text("answer")
            return ""

        credential = ProviderCredential("openai", AuthMode.SESSION, "/obsolete/codex")
        sign_in_codex()
        with (
            patch(
                "app.providers.openai_provider.resolve_cli", return_value="/new/codex"
            ),
            patch(
                "app.providers.openai_provider.codex_features",
                return_value=frozenset({"shell_tool", "multi_agent", "goals", "apps"}),
            ) as features,
            patch("app.providers.openai_provider.run_cli", side_effect=fake_run),
        ):
            reply = await OpenAIProvider().complete(
                [
                    CouncilMessage("user", "question"),
                    CouncilMessage("assistant", "prior answer"),
                ],
                credential=credential,
                model="gpt-5.6-sol",
                effort="max",
            )
        self.assertTrue(reply.ok, reply.error)
        features.assert_called_once_with("/new/codex")
        argv, kwargs = calls[0]
        self.assertEqual(argv[0], "/new/codex")
        self.assertIn('model_reasoning_effort="max"', argv)
        for flag in (
            "--ignore-user-config",
            "--ignore-rules",
            "--strict-config",
            "--ephemeral",
        ):
            self.assertIn(flag, argv)
        # Only switches this binary lists are passed; unknown ones abort Codex.
        self.assertEqual(
            [argv[i + 1] for i, flag in enumerate(argv[:-1]) if flag == "--disable"],
            ["shell_tool", "multi_agent", "goals", "apps"],
        )
        self.assertEqual(
            [argv[i + 1] for i, flag in enumerate(argv[:-1]) if flag == "-c"],
            [
                'web_search="disabled"',
                "tools.experimental_request_user_input.enabled=false",
                "project_doc_max_bytes=0",
                "project_root_markers=[]",
                'model_reasoning_effort="max"',
            ],
        )
        self.assertEqual(argv[argv.index("-s") + 1], "read-only")
        self.assertIn('"role": "ASSISTANT"', kwargs["stdin_text"])
        self.assertFalse(kwargs["cwd"].exists())

    async def test_claude_isolates_settings_hooks_mcp_and_optional_capabilities(self):
        run = AsyncMock(return_value='{"result":"answer"}')
        with (
            patch(
                "app.providers.anthropic_provider.resolve_cli",
                return_value="/new/claude",
            ),
            patch("app.providers.anthropic_provider.cli_supports", return_value=True),
            patch("app.providers.anthropic_provider.run_cli", run),
        ):
            reply = await AnthropicProvider().complete(
                [CouncilMessage("user", "question")],
                credential=ProviderCredential(
                    "anthropic", AuthMode.SESSION, "/obsolete/claude"
                ),
            )
        self.assertTrue(reply.ok, reply.error)
        argv = run.call_args.args[0]
        for flag in (
            "--safe-mode",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--no-session-persistence",
        ):
            self.assertIn(flag, argv)
        self.assertEqual(argv[argv.index("--setting-sources") + 1], "user")
        self.assertEqual(argv[argv.index("--tools") + 1], "")
        self.assertEqual(argv[argv.index("--effort") + 1], "high")
        self.assertTrue(
            json.loads(argv[argv.index("--settings") + 1])["disableAllHooks"]
        )
        self.assertEqual(
            run.call_args.kwargs["extra_env"],
            {
                "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
                "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
                "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",
            },
        )

    async def test_agy_fails_closed_without_isolation_and_labels_default_honestly(self):
        credential = ProviderCredential("google", AuthMode.SESSION, "/old/agy")
        run = AsyncMock(return_value="answer")
        with (
            patch("app.providers.google_provider.resolve_cli", return_value="/new/agy"),
            patch("app.providers.google_provider.cli_supports", return_value=False),
            patch("app.providers.google_provider.run_cli", run),
        ):
            reply = await GoogleProvider().complete(
                [CouncilMessage("user", "hello")], credential=credential
            )
        self.assertIn("update agy", reply.error)
        run.assert_not_called()
        with (
            patch("app.providers.google_provider.resolve_cli", return_value="/new/agy"),
            patch("app.providers.google_provider.cli_supports", return_value=True),
            patch("app.providers.google_provider.run_cli", run),
        ):
            reply = await GoogleProvider().complete(
                [CouncilMessage("user", "hello")], credential=credential
            )
            too_large = await GoogleProvider().complete(
                [CouncilMessage("user", "界" * 35000)], credential=credential
            )
        self.assertEqual(reply.model, "agy-default")
        self.assertTrue(reply.raw["warnings"])
        self.assertIn("100 KiB", too_large.error)
        self.assertEqual(run.await_count, 1)
        self.assertIn("--disable-slash-commands", run.call_args.args[0])

    async def test_host_security_and_headers_apply_to_browser_and_oauth(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1"
        ) as client:
            rejected = await client.get("/api/health", headers={"host": "testserver"})
            framed = await client.get("/")
            oauth = await client.post(
                "/auth/google/start", headers={"origin": "https://attacker.invalid"}
            )
        self.assertEqual(rejected.status_code, 400)
        self.assertEqual(oauth.status_code, 403)
        self.assertEqual(framed.headers["x-frame-options"], "DENY")
        self.assertIn(
            "frame-ancestors 'none'", framed.headers["content-security-policy"]
        )
        with (
            patch(
                "app.main.get_settings",
                return_value=get_settings().model_copy(update={"host": "0.0.0.0"}),
            ),
            self.assertRaisesRegex(ValueError, "loopback"),
        ):
            create_app()

    async def test_timeout_not_retried_and_retry_after_cannot_overrun_deadline(self):
        timeout = AsyncMock(side_effect=httpx.ReadTimeout("slow"))
        with self.assertRaises(httpx.ReadTimeout):
            await with_backoff(timeout)
        self.assertEqual(timeout.await_count, 1)
        response = httpx.Response(
            429,
            headers={"retry-after": "600"},
            request=httpx.Request("GET", "https://example.invalid"),
        )
        limited = AsyncMock(
            side_effect=httpx.HTTPStatusError(
                "limited", request=response.request, response=response
            )
        )
        start = time.monotonic()
        with self.assertRaises(httpx.HTTPStatusError):
            await with_backoff(limited, timeout_seconds=0.1)
        self.assertLess(time.monotonic() - start, 0.2)
        self.assertEqual(limited.await_count, 1)
        with self.assertRaises(TimeoutError):
            await with_backoff(lambda: asyncio.sleep(1), timeout_seconds=0.01)

    async def test_retry_after_is_honored_before_second_attempt(self):
        response = httpx.Response(
            429,
            headers={"retry-after": "2"},
            request=httpx.Request("GET", "https://example.invalid"),
        )
        fn = AsyncMock(
            side_effect=[
                httpx.HTTPStatusError(
                    "limited", request=response.request, response=response
                ),
                "ok",
            ]
        )
        with patch(
            "app.providers.retry.asyncio.sleep", new_callable=AsyncMock
        ) as sleep:
            self.assertEqual(await with_backoff(fn), "ok")
        sleep.assert_awaited_once_with(2.0)

    async def test_haiku_budget_thinking_and_anthropic_served_fallback_model(self):
        calls = []

        async def handler(_client, request):
            calls.append(json.loads(request.content))
            return httpx.Response(
                200,
                request=request,
                json={
                    "id": "m1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5",
                    "content": [{"type": "text", "text": "answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 4, "output_tokens": 8},
                },
            )

        with mock_provider_http(handler) as clients:
            reply = await AnthropicProvider().complete(
                [CouncilMessage("user", "question")],
                credential=ProviderCredential("anthropic", AuthMode.API_KEY, "fake"),
                model="claude-haiku-4-5",
                effort="high",
            )
        self.assertTrue(reply.ok, reply.error)
        self.assertEqual(reply.model, "claude-sonnet-5")
        self.assertEqual(
            calls[0]["thinking"], {"type": "enabled", "budget_tokens": 8192}
        )
        self.assertNotIn("output_config", calls[0])
        self.assertTrue(calls[0]["stream"])
        self.assertTrue(all(client.is_closed for client in clients))

    async def test_openai_incomplete_refusal_and_empty_billed_reply(self):
        calls = []

        async def handler(_client, request):
            calls.append(json.loads(request.content))
            return httpx.Response(
                200,
                request=request,
                json={
                    "id": "r1",
                    "object": "response",
                    "model": "gpt-6-sol",
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "output": [
                        {
                            "id": "m1",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "refusal",
                                    "refusal": "I cannot fulfill that request.",
                                }
                            ],
                        }
                    ]
                    if len(calls) == 1
                    else [],
                    "usage": {"input_tokens": 4, "output_tokens": 8},
                },
            )

        credential = ProviderCredential("openai", AuthMode.API_KEY, "fake")
        with mock_provider_http(handler) as clients:
            reply = await OpenAIProvider().complete(
                [CouncilMessage("user", "question")], credential=credential
            )
            empty = await OpenAIProvider().complete(
                [CouncilMessage("user", "question")], credential=credential
            )
        self.assertTrue(reply.ok, reply.error)
        self.assertIn("I cannot fulfill", reply.content)
        self.assertTrue(reply.truncated)
        self.assertEqual(reply.raw["finish_reason"], "max_output_tokens")
        self.assertEqual((empty.input_tokens, empty.output_tokens), (4, 8))
        self.assertIn("max_output_tokens", empty.error)
        self.assertTrue(all(client.is_closed for client in clients))
        self.assertTrue(all(call["store"] is False for call in calls))

    async def test_google_oauth_truncation_blocking_usage_and_error_body(self):
        count = 0

        async def handler(_client, request):
            nonlocal count
            count += 1
            if count == 3:
                return httpx.Response(
                    400,
                    request=request,
                    json={"error": {"message": "Billing project is not enabled"}},
                )
            return httpx.Response(
                200,
                request=request,
                json={
                    "candidates": [
                        {
                            "content": {"parts": [{"text": "partial"}]},
                            "finishReason": "MAX_TOKENS",
                        }
                    ]
                    if count == 1
                    else [],
                    "promptFeedback": {"blockReason": "SAFETY"} if count == 2 else {},
                    "usageMetadata": {
                        "promptTokenCount": 4,
                        "candidatesTokenCount": 5,
                        "thoughtsTokenCount": 3,
                    },
                },
            )

        credential = ProviderCredential(
            "google",
            AuthMode.OAUTH,
            "refresh",
            {
                "access_token": "fake",
                "expiry": time.time() + 3600,
                "quota_project": "test-project",
            },
        )
        with mock_provider_http(handler) as clients:
            provider = GoogleProvider()
            replies = [
                await provider.complete(
                    [CouncilMessage("user", "question")], credential=credential
                )
                for _ in range(3)
            ]
        self.assertTrue(replies[0].truncated)
        self.assertIn("SAFETY", replies[1].error)
        self.assertEqual((replies[1].input_tokens, replies[1].output_tokens), (4, 8))
        self.assertIn("Billing project is not enabled", replies[2].error)
        self.assertTrue(all(client.is_closed for client in clients))

    async def test_cancelled_anthropic_stream_preserves_observed_usage(self):
        from types import SimpleNamespace

        from app.providers import call_usage

        started = asyncio.Event()
        closed = []

        class Stream:
            current_message_snapshot = SimpleNamespace(
                model="claude-sonnet-5",
                usage=SimpleNamespace(input_tokens=13, output_tokens=7),
            )

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                closed.append("stream")

            async def __aiter__(self):
                started.set()
                await asyncio.Event().wait()
                yield  # pragma: no cover

        class Client:
            def __init__(self, **_kwargs):
                self.beta = SimpleNamespace(
                    messages=SimpleNamespace(stream=lambda **_kw: Stream())
                )

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                closed.append("client")

        observed = {}
        token = call_usage.set(observed)
        try:
            with patch("app.providers.anthropic_provider.AsyncAnthropic", Client):
                task = asyncio.create_task(
                    AnthropicProvider().complete(
                        [CouncilMessage("user", "question")],
                        credential=ProviderCredential(
                            "anthropic", AuthMode.API_KEY, "fake"
                        ),
                    )
                )
                await started.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        finally:
            call_usage.reset(token)
        self.assertEqual(
            observed,
            {"input_tokens": 13, "output_tokens": 7, "model": "claude-sonnet-5"},
        )
        self.assertEqual(closed, ["stream", "client"])
