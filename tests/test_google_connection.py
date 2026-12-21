"""Google OAuth persistence, project selection and served model attribution."""

from __future__ import annotations

import asyncio
import json
import time

import httpx

from app import pricing
from app.auth import AuthMode, ProviderCredential
from app.config import get_settings
from app.council import CouncilOrchestrator
from tests.support import HermeticAsyncTestCase, mock_provider_http


def _google_response(request, *, model="gemini-3.8-flash", text="answer"):
    return httpx.Response(
        200,
        request=request,
        json={
            "modelVersion": model,
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": text}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"promptTokenCount": 1_000_000, "candidatesTokenCount": 0},
        },
    )


def _tokens(request):
    return httpx.Response(
        200,
        request=request,
        json={"access_token": "fresh", "refresh_token": "rotated", "expires_in": 3600},
    )


class GoogleConnectionTests(HermeticAsyncTestCase):
    def setUp(self):
        settings = get_settings()
        settings.google_client_id = "fake-id"
        settings.google_client_secret = "fake-secret"
        settings.google_cloud_project = "new-project"
        self.council = CouncilOrchestrator()
        self.vault = self.council.vault
        self.original = ProviderCredential(
            "google",
            AuthMode.OAUTH,
            "old",
            metadata={
                "refresh_token": "old",
                "access_token": "expired",
                "expiry": 0,
                "quota_project": "old-project",
            },
        )
        self.vault.save(self.original)

    async def _ask(self):
        return await self.council.deliberate(
            "question", councilors=[("google", None)], synthesize=False
        )

    async def test_one_refresh_for_concurrent_seats_and_parallel_inference(self):
        refreshing = asyncio.Event()
        release = asyncio.Event()
        both_started = asyncio.Event()
        refreshes, calls = [], []

        async def handler(_client, request):
            if request.url.host == "oauth2.googleapis.com":
                refreshes.append(request)
                refreshing.set()
                await release.wait()
                return _tokens(request)
            calls.append(request)
            if len(calls) == 2:
                both_started.set()
            # Holding the refresh lock through inference would deadlock here.
            await asyncio.wait_for(both_started.wait(), 2)
            return _google_response(request)

        with mock_provider_http(handler):
            task = asyncio.create_task(
                self.council.deliberate(
                    "question",
                    councilors=[("google", "a"), ("google", "b")],
                    synthesize=False,
                )
            )
            try:
                await asyncio.wait_for(refreshing.wait(), 2)
            finally:
                release.set()
            result = await task
        self.assertEqual(len(refreshes), 1)
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(r.ok for r in result.replies), result.replies)
        for request in calls:
            self.assertEqual(request.headers["authorization"], "Bearer fresh")
            self.assertEqual(request.headers["x-goog-user-project"], "new-project")
        self.assertEqual(self.vault.get("google").secret, "rotated")

    async def test_queued_seat_cannot_switch_to_another_oauth_account(self):
        replacement = ProviderCredential(
            "google",
            AuthMode.OAUTH,
            "replacement",
            metadata={
                "refresh_token": "replacement",
                "access_token": "other-account",
                "expiry": time.time() + 3600,
            },
        )
        both_started = asyncio.Event()
        seats, requests = [], []

        def progress(event):
            if event["type"] == "seat_start":
                seats.append(event["model"])
                if len(seats) == 2:
                    both_started.set()

        async def handler(_client, request):
            requests.append(request.url.host)
            if request.url.host == "oauth2.googleapis.com":
                # Hold the refresh until the other seat has queued behind it.
                await asyncio.wait_for(both_started.wait(), 2)
                self.vault.save(replacement)
                return _tokens(request)
            return _google_response(request)

        with mock_provider_http(handler):
            result = await self.council.deliberate(
                "question",
                councilors=[("google", "a"), ("google", "b")],
                synthesize=False,
                on_event=progress,
            )
        self.assertEqual(requests, ["oauth2.googleapis.com"])
        self.assertEqual(self.vault.get("google"), replacement)
        self.assertEqual(len(result.replies), 2)
        for reply in result.replies:
            self.assertIn("connection changed", reply.error or "")

    async def test_cancel_during_inference_keeps_rotated_refresh_token(self):
        started = asyncio.Event()

        async def handler(_client, request):
            if request.url.host == "oauth2.googleapis.com":
                return _tokens(request)
            started.set()
            await asyncio.Future()

        with mock_provider_http(handler):
            task = asyncio.create_task(self._ask())
            try:
                await asyncio.wait_for(started.wait(), 2)
                self.assertEqual(self.vault.get("google").secret, "rotated")
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        saved = self.vault.get("google")
        self.assertEqual(saved.metadata["refresh_token"], "rotated")
        self.assertEqual(saved.metadata["access_token"], "fresh")

    async def test_replacement_or_disconnect_during_refresh_stops_inference(self):
        for replacement in (
            None,
            ProviderCredential("google", AuthMode.API_KEY, "replacement"),
        ):
            with self.subTest(replacement=replacement):
                self.vault.save(self.original)
                requests = []

                async def handler(
                    _client, request, changed=replacement, calls=requests
                ):
                    calls.append(request.url.host)
                    self.vault.delete("google")
                    if changed:
                        self.vault.save(changed)
                    return _tokens(request)

                with mock_provider_http(handler):
                    result = await self._ask()
                self.assertEqual(requests, ["oauth2.googleapis.com"])
                self.assertEqual(self.vault.get("google"), replacement)
                self.assertIn("connection changed", result.replies[0].error)

    async def test_structured_missing_model_error_retries_default_chair(self):
        self.original.metadata["expiry"] = time.time() + 3600

        async def handler(_client, request):
            if request.url.path.endswith("/missing:generateContent"):
                error = {
                    "code": 404,
                    "status": "NOT_FOUND",
                    "message": "Requested entity was not found.",
                }
                return httpx.Response(404, json={"error": error}, request=request)
            return _google_response(request, model="gemini-3.1-pro-preview")

        for credential in (
            self.original,
            ProviderCredential("google", AuthMode.API_KEY, "test"),
        ):
            with self.subTest(mode=credential.mode), mock_provider_http(handler):
                self.vault.save(credential)
                result = await self.council.deliberate(
                    "question",
                    councilors=[("google", "seat")],
                    chair_provider="google",
                    chair_model="missing",
                )
                self.assertEqual([a.ok for a in result.chair_attempts], [False, True])
                self.assertTrue(result.chair_attempts[0].raw["model_unavailable"])
                self.assertTrue(result.chair_fallback)
                self.assertEqual(result.verdict.provider, "chair:google")

    async def test_malformed_model_version_preserves_requested_model_and_cost(self):
        self.original.metadata["expiry"] = time.time() + 3600
        self.vault.save(self.original)

        async def handler(_client, request):
            return _google_response(request, model={"unexpected": "object"})

        with mock_provider_http(handler):
            result = await self.council.deliberate(
                "question",
                councilors=[("google", "gemini-3.1-pro")],
                synthesize=False,
            )
        reply = result.replies[0]
        self.assertTrue(reply.ok, reply.error)
        self.assertEqual(reply.model, "gemini-3.1-pro")
        self.assertEqual(reply.cost_usd, 2.0)

    async def test_served_id_controls_price_and_requested_id_keeps_debate_seats_distinct(
        self,
    ):
        # Give both seats the same served ID with a different price from either
        # alias. The second round must still get the correct assistant turn.
        (pricing.DATA_DIR / "pricing.json").write_text(
            json.dumps({"a": [7, 0], "b": [8, 0], "served": [3, 0]})
        )
        self.original.metadata["expiry"] = time.time() + 3600
        for credential in (
            self.original,
            ProviderCredential("google", AuthMode.API_KEY, "test"),
        ):
            with self.subTest(mode=credential.mode):
                self.vault.save(credential)
                previous = {}
                projects = []

                async def handler(_client, request, seen=previous, headers=projects):
                    model = request.url.path.split("/")[-1].split(":")[0]
                    headers.append(request.headers.get("x-goog-user-project"))
                    for turn in json.loads(request.content)["contents"]:
                        if turn["role"] == "model":
                            seen[model] = turn["parts"][0]["text"]
                    return _google_response(
                        request, model="served", text=f"reply {model}"
                    )

                with mock_provider_http(handler):
                    result = await self.council.deliberate(
                        "question",
                        councilors=[("google", "a"), ("google", "b")],
                        rounds=2,
                        synthesize=False,
                    )
                self.assertEqual(previous, {"a": "reply a", "b": "reply b"})
                if credential.mode == AuthMode.OAUTH:
                    self.assertEqual(projects, ["new-project"] * 4)
                self.assertEqual(
                    [r.model for r in result.replies], ["served", "served"]
                )
                self.assertEqual(
                    [r.raw["requested_model"] for r in result.replies], ["a", "b"]
                )
                self.assertEqual(result.usage_totals["cost_usd"], 12.0)
