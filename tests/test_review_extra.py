from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

import httpx

from app import pricing
from app.auth import AuthMode, ProviderCredential
from app.auth.vault import CredentialVault
from app.config import get_settings
from app.council import CouncilOrchestrator
from app.providers import CouncilMessage, ProviderReply
from app.providers.anthropic_provider import AnthropicProvider
from tests.support import HermeticAsyncTestCase, HermeticTestCase, mock_provider_http


class FinalBackendReviewTests(HermeticAsyncTestCase):
    async def test_oauth_write_failure_preserves_paid_reply_and_usage(self):
        class Provider:
            default_model = "gemini-3.8-flash"

            async def complete(self, *args, **kwargs):
                kwargs["credential"].metadata["access_token"] = "refreshed-fake-token"
                return ProviderReply(
                    "google",
                    self.default_model,
                    "paid answer",
                    1,
                    input_tokens=120,
                    output_tokens=80,
                )

        vault = CredentialVault()
        vault.save(ProviderCredential("google", AuthMode.OAUTH, "fake-refresh"))
        council = CouncilOrchestrator(vault)
        council.providers = {"google": Provider()}
        with patch.object(vault, "save_if_unchanged", side_effect=OSError("disk full")):
            result = await council.deliberate(
                "question", councilors=[("google", None)], synthesize=False
            )
        self.assertEqual(result.replies[0].content, "paid answer")
        self.assertEqual(result.usage_totals["input_tokens"], 120)
        self.assertEqual(result.usage_totals["output_tokens"], 80)
        self.assertIn("could not be saved", str(result.to_dict()))

    async def test_round_setup_failure_cancels_running_siblings(self):
        started = asyncio.Event()
        cancelled = asyncio.Event()

        class Provider:
            default_model = "fake-model"

            async def complete(self, *args, **kwargs):
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()

        vault = CredentialVault()
        for pid in ("openai", "google"):
            vault.save(ProviderCredential(pid, AuthMode.API_KEY, "fake"))
        council = CouncilOrchestrator(vault)
        council.providers = {pid: Provider() for pid in ("openai", "google")}

        def messages(pid, model):
            if pid == "google":
                raise ValueError("broken prompt assembly")
            return [CouncilMessage("user", "question")]

        try:
            with self.assertRaises(Exception):
                await council._run_round(
                    [("openai", None), ("google", None)], None, 0, messages
                )
            self.assertTrue(started.is_set())
            self.assertTrue(
                cancelled.is_set(), "A sibling provider escaped the failed round"
            )
        finally:
            # The assertion must not leak the regression's fake pending task.
            pending = [
                task
                for task in asyncio.all_tasks()
                if task is not asyncio.current_task()
            ]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)


class StreamingAccountingTests(HermeticAsyncTestCase):
    async def _check_timeout_preserves_observed_usage(self, *, total_deadline):
        observed_start = asyncio.Event()

        class SlowStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                event = {
                    "type": "message_start",
                    "message": {
                        "id": "msg_fake",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-opus-5-5",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 123, "output_tokens": 0},
                    },
                }
                yield (
                    "event: message_start\ndata: " + json.dumps(event) + "\n\n"
                ).encode()
                observed_start.set()
                await asyncio.Future()

        async def handler(client, request):
            return httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                stream=SlowStream(),
            )

        vault = CredentialVault()
        vault.save(ProviderCredential("anthropic", AuthMode.API_KEY, "fake-key"))
        council = CouncilOrchestrator(vault)
        council.providers = {"anthropic": AnthropicProvider()}
        with (
            mock_provider_http(handler),
            patch.object(
                get_settings(),
                "request_timeout_seconds",
                10 if total_deadline else 0.25,
            ),
            patch.object(
                get_settings(),
                "deliberation_timeout_seconds",
                0.25 if total_deadline else 10,
            ),
        ):
            result = await council.deliberate(
                "question", councilors=[("anthropic", None)], synthesize=False
            )
        self.assertTrue(
            observed_start.is_set(), "Fixture did not consume the initial usage event"
        )
        self.assertFalse(result.replies[0].ok)
        self.assertEqual(result.replies[0].input_tokens, 123)
        self.assertEqual(result.usage_totals["input_tokens"], 123)
        self.assertIsNotNone(result.usage_totals["cost_usd"])
        self.assertTrue(result.replies[0].raw.get("usage_unknown"))
        self.assertTrue(result.usage_totals["has_unpriced"])

    async def test_provider_timeout_keeps_streamed_input_usage(self):
        await self._check_timeout_preserves_observed_usage(total_deadline=False)

    async def test_total_deadline_keeps_streamed_input_usage(self):
        await self._check_timeout_preserves_observed_usage(total_deadline=True)

    async def test_cancel_before_chair_message_start_tries_no_fallback_chair(self):
        started = asyncio.Event()

        class StalledStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                started.set()
                await asyncio.Future()
                yield b""

        async def handler(client, request):
            return httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                stream=StalledStream(),
            )

        class Councilor:
            id = "openai"
            default_model = "gpt-fake"

            def __init__(self):
                self.calls = 0

            async def complete(self, *args, **kwargs):
                self.calls += 1
                return ProviderReply("openai", self.default_model, "answer", 1)

        vault = CredentialVault()
        for pid in ("anthropic", "openai"):
            vault.save(ProviderCredential(pid, AuthMode.API_KEY, "fake-key"))
        council = CouncilOrchestrator(vault)
        councilor = Councilor()
        council.providers = {"anthropic": AnthropicProvider(), "openai": councilor}
        events = []
        with mock_provider_http(handler):
            task = asyncio.create_task(
                council.deliberate(
                    "question",
                    councilors=[("openai", None)],
                    chair_provider="anthropic",
                    on_event=events.append,
                )
            )
            await asyncio.wait_for(started.wait(), 5)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        # A cancelled run must not move on to the next (paid) fallback chair.
        self.assertEqual(councilor.calls, 1)
        self.assertEqual(
            [e["type"] for e in events if e["type"].startswith("chair")],
            ["chair_start"],
        )


class PricingRobustnessTests(HermeticTestCase):
    def test_integer_overflow_in_override_falls_back_to_builtin(self):
        (pricing.DATA_DIR / "pricing.json").write_text(
            '{"gpt-6-sol": [' + "9" * 500 + ", 2]}"
        )
        self.assertEqual(pricing.estimate_cost("gpt-6-sol", 1_000_000, 0), 2.0)


class CustomVaultPathTests(HermeticTestCase):
    def test_existing_custom_parent_permissions_are_preserved(self):
        from app.auth.vault import CredentialVault

        shared = self.isolated_root / "shared"
        shared.mkdir(mode=0o755)
        vault = CredentialVault(shared / "vault", shared / "key")
        vault.save(ProviderCredential("openai", AuthMode.API_KEY, "fake"))
        self.assertEqual(shared.stat().st_mode & 0o777, 0o755)
        self.assertEqual(vault.vault_path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(vault.key_path.stat().st_mode & 0o777, 0o600)


class GoogleFinishEnumTests(HermeticTestCase):
    def test_sdk_default_block_reason_is_not_a_block(self):
        from google.genai import types

        from app.providers.google_provider import _finish_details

        self.assertEqual(
            _finish_details(
                types.FinishReason.STOP, types.BlockedReason.BLOCKED_REASON_UNSPECIFIED
            ),
            (False, None),
        )
        self.assertEqual(
            _finish_details("STOP", "BLOCK_REASON_UNSPECIFIED"), (False, None)
        )
        self.assertIsNotNone(_finish_details("STOP", types.BlockedReason.SAFETY)[1])
