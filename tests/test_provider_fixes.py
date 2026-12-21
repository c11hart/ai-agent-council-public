from __future__ import annotations

import asyncio
import json
import time
from unittest.mock import AsyncMock, patch

import httpx

from app.auth import AuthMode, ProviderCredential
from app.config import get_settings
from app.council import CouncilOrchestrator
from app.providers import CouncilMessage
from app.providers.anthropic_provider import AnthropicProvider
from app.providers.google_provider import GoogleProvider
from app.providers.grok_provider import GrokProvider
from app.providers.openai_provider import OpenAIProvider
from tests.support import HermeticAsyncTestCase, mock_provider_http

_PROVIDERS = (OpenAIProvider, AnthropicProvider, GoogleProvider, GrokProvider)
_SSE_HEADERS = {"content-type": "text/event-stream"}


def _sse_error(kind: str, message: str) -> bytes:
    event = {"type": "error", "error": {"type": kind, "message": message}}
    return ("event: error\ndata: " + json.dumps(event) + "\n\n").encode()


def _unfinished_message(model: str, tail: str | None = None) -> bytes:
    """Text is present, but either the stop reason or terminal event is missing."""
    message = _answer("anthropic", model, empty=True)
    message.update(stop_reason=None, usage={"input_tokens": 4, "output_tokens": 0})
    events = [
        {"type": "message_start", "message": message},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "partial answer"},
        },
    ]
    if tail:
        events.append({"type": "content_block_stop", "index": 0})
        if tail == "message_delta":
            events.append(
                {
                    "type": tail,
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 2},
                }
            )
        else:
            events.append({"type": tail})
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    ).encode()


class _StalledStream(httpx.AsyncByteStream):
    """An SSE body that fails, or stalls, before its first event."""

    def __init__(self, failure: Exception | None = None) -> None:
        self.failure = failure
        self.started = asyncio.Event()

    async def __aiter__(self):
        self.started.set()
        if self.failure is not None:
            raise self.failure
        await asyncio.Future()
        yield b""


def _answer(provider: str, model: str, *, empty: bool = False) -> dict:
    if provider == "anthropic":
        return {
            "id": "msg_fake",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [] if empty else [{"type": "text", "text": "answer"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 4, "output_tokens": 8},
        }
    if provider == "google":
        return {
            "candidates": []
            if empty
            else [
                {
                    "content": {"parts": [{"text": "answer"}], "role": "model"},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 4,
                "candidatesTokenCount": 5,
                "thoughtsTokenCount": 3,
            },
            "modelVersion": model,
        }
    return {
        "id": "resp_fake",
        "object": "response",
        "model": model,
        "status": "completed",
        "output": []
        if empty
        else [
            {
                "id": "msg_fake",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "answer"}],
            }
        ],
        "usage": {"input_tokens": 4, "output_tokens": 8},
    }


class ProviderFixTests(HermeticAsyncTestCase):
    async def _complete(self, provider, *, credential=None, **kwargs):
        return await provider.complete(
            [CouncilMessage("user", "question")],
            credential=credential
            or ProviderCredential(provider.id, AuthMode.API_KEY, "fake"),
            **kwargs,
        )

    async def test_opus_47_and_48_use_adaptive_thinking(self):
        calls = []

        async def handler(_client, request):
            body = json.loads(request.content)
            calls.append(body)
            return httpx.Response(
                200, request=request, json=_answer("anthropic", body["model"])
            )

        with mock_provider_http(handler):
            for model in ("claude-opus-4-7", "claude-opus-4-8"):
                with self.subTest(model=model):
                    reply = await self._complete(
                        AnthropicProvider(), model=model, effort="max"
                    )
                    self.assertTrue(reply.ok, reply.error)
                    self.assertEqual(calls[-1]["thinking"], {"type": "adaptive"})
                    self.assertEqual(calls[-1]["output_config"], {"effort": "max"})

    async def test_all_provider_read_timeouts_have_unknown_usage(self):
        async def handler(_client, request):
            raise httpx.ReadTimeout("response interrupted", request=request)

        with mock_provider_http(handler):
            for factory in _PROVIDERS:
                provider = factory()
                with self.subTest(provider=provider.id):
                    reply = await self._complete(provider)
                    self.assertFalse(reply.ok)
                    self.assertTrue(reply.raw.get("usage_unknown"))
                    self.assertEqual((reply.input_tokens, reply.output_tokens), (0, 0))

    async def test_post_connect_interruptions_are_not_replayed(self):
        for factory in _PROVIDERS:
            for failure in (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError):
                provider = factory()
                calls = []

                async def handler(
                    _client, request, calls=calls, failure=failure, provider=provider
                ):
                    calls.append(request)
                    if len(calls) == 1:
                        raise failure("inference interrupted", request=request)
                    return httpx.Response(
                        200,
                        request=request,
                        json=_answer(provider.id, provider.default_model),
                    )

                with (
                    self.subTest(provider=provider.id, failure=failure.__name__),
                    mock_provider_http(handler),
                    patch("app.providers.retry.asyncio.sleep", new_callable=AsyncMock),
                ):
                    reply = await self._complete(provider)
                    self.assertEqual(len(calls), 1, "An interrupted inference was replayed")
                    self.assertFalse(reply.ok)
                    self.assertTrue(reply.raw.get("usage_unknown"))

    async def test_corrupt_response_is_unpriced_and_never_replayed(self):
        for factory in _PROVIDERS:
            provider = factory()
            for gzip in (True, False):
                calls = []

                async def handler(_client, request, calls=calls, gzip=gzip):
                    calls.append(request)
                    if gzip:
                        return httpx.Response(
                            200,
                            request=request,
                            headers={**_SSE_HEADERS, "Content-Encoding": "gzip"},
                            stream=httpx.ByteStream(b"invalid gzip"),
                        )
                    if request.url.host == "api.anthropic.com":
                        return httpx.Response(
                            200,
                            request=request,
                            headers=_SSE_HEADERS,
                            content=b'event: message_start\ndata: {"message":\n\n',
                        )
                    return httpx.Response(
                        200,
                        request=request,
                        headers={"Content-Type": "application/json"},
                        content=b'{"id":',
                    )

                with (
                    self.subTest(provider=provider.id, gzip=gzip),
                    mock_provider_http(handler),
                    patch("app.providers.retry.asyncio.sleep", new_callable=AsyncMock),
                ):
                    reply = await self._complete(provider)
                    self.assertEqual(len(calls), 1)
                    self.assertFalse(reply.ok)
                    self.assertTrue(reply.raw.get("usage_unknown"), reply.error)

    async def test_connection_setup_failure_still_retries_through_sdk(self):
        for factory in _PROVIDERS:
            provider = factory()
            calls = []

            async def handler(_client, request, calls=calls, provider=provider):
                calls.append(request)
                if len(calls) == 1:
                    raise httpx.ConnectError("DNS failure", request=request)
                return httpx.Response(
                    200,
                    request=request,
                    json=_answer(provider.id, provider.default_model),
                )

            with (
                self.subTest(provider=provider.id),
                mock_provider_http(handler),
                patch("app.providers.retry.asyncio.sleep", new_callable=AsyncMock),
            ):
                reply = await self._complete(provider)
                self.assertTrue(reply.ok, reply.error)
                self.assertEqual(len(calls), 2)

    async def test_rejections_do_not_claim_unknown_inference_usage(self):
        for status in (400, 401, 403):

            async def handler(_client, request, status=status):
                return httpx.Response(
                    status,
                    request=request,
                    json={
                        "error": {
                            "type": "invalid_request_error",
                            "message": "request rejected",
                            "code": status,
                        }
                    },
                )

            with mock_provider_http(handler):
                for factory in _PROVIDERS:
                    provider = factory()
                    with self.subTest(provider=provider.id, status=status):
                        reply = await self._complete(provider)
                        self.assertFalse(reply.ok)
                        self.assertFalse(reply.raw.get("usage_unknown", False))

    async def test_connection_failures_do_not_claim_inference_usage(self):
        for failure in (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):

            async def handler(_client, request, failure=failure):
                raise failure("not connected", request=request)

            with (
                mock_provider_http(handler),
                patch("app.providers.retry.asyncio.sleep", new_callable=AsyncMock),
            ):
                for factory in _PROVIDERS:
                    provider = factory()
                    with self.subTest(provider=provider.id, failure=failure.__name__):
                        reply = await self._complete(provider)
                        self.assertFalse(reply.ok)
                        self.assertFalse(reply.raw.get("usage_unknown", False))

    async def test_completed_billed_errors_preserve_known_usage(self):
        for factory in _PROVIDERS:
            provider = factory()

            async def handler(_client, request, provider=provider):
                return httpx.Response(
                    200,
                    request=request,
                    json=_answer(provider.id, provider.default_model, empty=True),
                )

            with self.subTest(provider=provider.id), mock_provider_http(handler):
                reply = await self._complete(provider)
                self.assertFalse(reply.ok)
                self.assertEqual((reply.input_tokens, reply.output_tokens), (4, 8))
                self.assertFalse(reply.raw.get("usage_unknown", False))

    async def test_responses_require_a_success_or_explicit_truncation(self):
        statuses = ("failed", "cancelled", "in_progress", "queued", "incomplete")
        for provider in (OpenAIProvider(), GrokProvider()):
            for status in statuses:
                data = _answer(provider.id, "served-model")
                data["status"] = status
                data["output"][0]["status"] = "incomplete"
                if status == "failed":
                    data["error"] = {"code": "server_error", "message": "unavailable"}
                elif status == "incomplete":
                    data["incomplete_details"] = {"reason": "max_output_tokens"}

                async def handler(_client, request, data=data):
                    return httpx.Response(200, request=request, json=data)

                with (
                    self.subTest(provider=provider.id, status=status),
                    mock_provider_http(handler),
                ):
                    reply = await self._complete(provider)
                    self.assertEqual(reply.model, "served-model")
                    self.assertEqual((reply.input_tokens, reply.output_tokens), (4, 8))
                    self.assertFalse(reply.raw.get("usage_unknown"))
                    if status == "incomplete":
                        self.assertTrue(reply.ok, reply.error)
                        self.assertTrue(reply.truncated)
                        self.assertIn("max_output_tokens", reply.content)
                    else:
                        self.assertFalse(reply.ok)
                        self.assertIn(status, reply.error)
                        self.assertEqual(reply.content, "")
                        if status == "failed":
                            self.assertIn("server_error", reply.error)
                            self.assertIn("unavailable", reply.error)

    async def test_model_error_codes_are_retained_for_chair_selection(self):
        for status in (400, 200):
            failure = {"code": "invalid_model", "message": "Not available"}
            data = {"error": failure}
            if status == 200:
                data.update(_answer("openai", "alias"), status="failed")

            async def handler(_client, request, status=status, data=data):
                return httpx.Response(status, request=request, json=data)

            with self.subTest(status=status), mock_provider_http(handler):
                reply = await self._complete(OpenAIProvider())
                self.assertFalse(reply.ok)
                self.assertTrue(reply.raw.get("model_unavailable"), reply.error)

    async def test_grok_debate_matches_requested_seat_and_prices_served_model(self):
        orch = CouncilOrchestrator()
        for pid in ("grok", "openai"):
            orch.vault.save(ProviderCredential(pid, AuthMode.API_KEY, "fake"))
        grok_calls = []

        async def handler(_client, request):
            if request.url.host == "api.x.ai":
                grok_calls.append(json.loads(request.content))
                data = _answer("grok", "grok-served")
                data["output"][0]["content"][0]["text"] = "Grok answer"
            else:
                data = _answer("openai", "gpt-6-sol")
            return httpx.Response(200, request=request, json=data)

        rates = {"grok-requested": (1, 2), "grok-served": (3, 4)}
        with (
            mock_provider_http(handler),
            patch("app.pricing._load_overrides", return_value=rates),
        ):
            result = await orch.deliberate(
                "question",
                councilors=[("grok", "grok-requested"), ("openai", None)],
                rounds=2,
                synthesize=False,
            )
        self.assertEqual(len(grok_calls), 2)
        self.assertEqual(grok_calls[1]["model"], "grok-requested")
        self.assertIn(
            {"role": "assistant", "content": "Grok answer"}, grok_calls[1]["input"]
        )
        reply = result.replies[0]
        self.assertEqual(reply.model, "grok-served")
        self.assertEqual(reply.raw["requested_model"], "grok-requested")
        self.assertEqual(reply.cost_usd, (4 * 3 + 8 * 4) / 1_000_000)

    async def test_anthropic_early_eof_cannot_be_a_council_answer(self):
        for model in ("claude-opus-5-5", "claude-haiku-4-5"):
            for tail in (None, "message_stop", "message_delta"):
                body = _unfinished_message(model, tail)

                async def handler(_client, request, body=body):
                    return httpx.Response(
                        200, request=request, headers=_SSE_HEADERS, content=body
                    )

                with self.subTest(model=model, tail=tail), mock_provider_http(handler):
                    reply = await self._complete(AnthropicProvider(), model=model)
                    self.assertFalse(reply.ok)
                    self.assertIn("interrupted", reply.error)
                    self.assertTrue(reply.raw.get("usage_unknown"))
                    self.assertEqual(reply.input_tokens, 4)
                    self.assertEqual(
                        reply.output_tokens, 2 if tail == "message_delta" else 0
                    )

    async def test_partial_chair_output_triggers_fallback_and_counts_usage(self):
        cases = (
            ("anthropic", "claude-opus-5-5"),
            ("anthropic", "claude-haiku-4-5"),
            ("openai", "gpt-6-astra"),
            ("grok", "grok-4.7"),
        )
        for pid, model in cases:
            orch = CouncilOrchestrator()
            for provider in (pid, "google"):
                orch.vault.save(ProviderCredential(provider, AuthMode.API_KEY, "fake"))
            # Each case has exactly one alternative connected provider.
            orch.providers = {key: orch.providers[key] for key in (pid, "google")}

            async def handler(_client, request, pid=pid, model=model):
                if request.url.host == "generativelanguage.googleapis.com":
                    data = _answer("google", "gemini-3.8-flash")
                elif pid == "anthropic":
                    return httpx.Response(
                        200,
                        request=request,
                        headers=_SSE_HEADERS,
                        content=_unfinished_message(model),
                    )
                else:
                    data = _answer(pid, model)
                    data.update(
                        status="failed",
                        error={"code": "server_error", "message": "error"},
                    )
                return httpx.Response(200, request=request, json=data)

            with self.subTest(model=model), mock_provider_http(handler):
                result = await orch.deliberate(
                    "question",
                    councilors=[("google", None)],
                    chair_provider=pid,
                    chair_model=model,
                )
                self.assertTrue(result.chair_fallback)
                self.assertEqual(result.verdict.provider, "chair:google")
                self.assertEqual(len(result.chair_attempts), 2)
                self.assertFalse(result.chair_attempts[0].ok)
                self.assertEqual(result.usage_totals["input_tokens"], 12)
                self.assertEqual(
                    result.usage_totals["has_unpriced"], pid == "anthropic"
                )

    async def test_interrupted_anthropic_stream_keeps_partial_usage_unknown(self):
        class InterruptedStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                message = _answer("anthropic", "claude-opus-5-5", empty=True)
                message.update(stop_reason=None, usage={"input_tokens": 123, "output_tokens": 0})
                event = {"type": "message_start", "message": message}
                yield ("event: message_start\ndata: " + json.dumps(event) + "\n\n").encode()
                raise httpx.ReadTimeout("stream interrupted")

        async def handler(_client, request):
            return httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                stream=InterruptedStream(),
            )

        with mock_provider_http(handler):
            reply = await self._complete(AnthropicProvider())
        self.assertFalse(reply.ok)
        self.assertEqual((reply.input_tokens, reply.output_tokens), (123, 0))
        self.assertTrue(reply.raw.get("usage_unknown"))

    async def test_anthropic_failure_before_message_start_keeps_its_error(self):
        # The SDK's snapshot property asserts until message_start arrives; that
        # must not replace these errors with an empty "request timed out".
        cases = (
            (
                lambda request: httpx.Response(
                    200,
                    request=request,
                    headers=_SSE_HEADERS,
                    content=_sse_error("overloaded_error", "Overloaded"),
                ),
                ("overloaded_error", "Overloaded"),
            ),
            (
                lambda request: httpx.Response(
                    200,
                    request=request,
                    headers=_SSE_HEADERS,
                    content=_sse_error("api_error", "Internal server error"),
                ),
                ("api_error", "Internal server error"),
            ),
            (
                lambda request: httpx.Response(
                    200,
                    request=request,
                    headers=_SSE_HEADERS,
                    stream=_StalledStream(httpx.ReadError("connection reset by peer")),
                ),
                ("connection reset by peer",),
            ),
        )
        for respond, expected in cases:
            calls = []

            async def handler(_client, request, respond=respond, calls=calls):
                calls.append(request)
                return respond(request)

            with (
                self.subTest(expected=expected[0]),
                mock_provider_http(handler),
                patch(
                    "app.providers.retry.asyncio.sleep", new_callable=AsyncMock
                ) as sleep,
            ):
                reply = await self._complete(AnthropicProvider())
                self.assertFalse(reply.ok)
                for text in expected:
                    self.assertIn(text, reply.error)
                # The request was accepted with HTTP 200 and may be billed, so
                # the failure is reported with unknown usage, not replayed.
                self.assertEqual(len(calls), 1)
                sleep.assert_not_awaited()
                self.assertTrue(reply.raw.get("usage_unknown"))
                self.assertEqual((reply.input_tokens, reply.output_tokens), (0, 0))

    async def test_anthropic_http_overload_before_streaming_is_retried(self):
        calls = []

        async def handler(_client, request):
            calls.append(request)
            if len(calls) == 1:
                return httpx.Response(
                    529,
                    request=request,
                    json={
                        "type": "error",
                        "error": {"type": "overloaded_error", "message": "Overloaded"},
                    },
                )
            body = json.loads(request.content)
            return httpx.Response(
                200, request=request, json=_answer("anthropic", body["model"])
            )

        with (
            mock_provider_http(handler),
            patch("app.providers.retry.asyncio.sleep", new_callable=AsyncMock),
        ):
            reply = await self._complete(AnthropicProvider())
        self.assertTrue(reply.ok, reply.error)
        self.assertEqual(len(calls), 2)

    async def test_anthropic_cancel_before_message_start_propagates(self):
        stalled = _StalledStream()

        async def handler(_client, request):
            return httpx.Response(
                200, request=request, headers=_SSE_HEADERS, stream=stalled
            )

        with mock_provider_http(handler) as clients:
            task = asyncio.create_task(self._complete(AnthropicProvider()))
            await asyncio.wait_for(stalled.started.wait(), 5)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(task.cancelled())
        self.assertTrue(clients)
        self.assertTrue(all(client.is_closed for client in clients))

    async def test_oauth_refresh_failure_is_distinct_from_inference_timeout(self):
        calls = []

        async def handler(_client, request):
            calls.append(str(request.url))
            raise httpx.ReadTimeout("response interrupted", request=request)

        settings = get_settings()
        with (
            mock_provider_http(handler),
            patch.object(settings, "google_client_id", "fake-id"),
            patch.object(settings, "google_client_secret", "fake-secret"),
        ):
            for expiry, unknown in ((0, False), (time.time() + 3600, True)):
                with self.subTest(unknown=unknown):
                    credential = ProviderCredential(
                        "google",
                        AuthMode.OAUTH,
                        "fake-refresh",
                        {
                            "access_token": "fake-access",
                            "refresh_token": "fake-refresh",
                            "expiry": expiry,
                            "quota_project": "fake-project",
                        },
                    )
                    reply = await self._complete(GoogleProvider(), credential=credential)
                    self.assertFalse(reply.ok)
                    self.assertEqual(reply.raw.get("usage_unknown", False), unknown)
        self.assertEqual(calls[0], "https://oauth2.googleapis.com/token")
        self.assertIn(":generateContent", calls[1])

    async def test_oauth_cleanup_failure_preserves_final_usage(self):
        original_exit = httpx.AsyncClient.__aexit__

        async def fail_cleanup(client, *args):
            await original_exit(client, *args)
            raise httpx.ReadTimeout("cleanup failed")

        async def handler(_client, request):
            return httpx.Response(
                200, request=request, json=_answer("google", "gemini-3.1-pro-preview")
            )

        credential = ProviderCredential(
            "google",
            AuthMode.OAUTH,
            "fake-refresh",
            {
                "access_token": "fake-access",
                "expiry": time.time() + 3600,
                "quota_project": "fake-project",
            },
        )
        with (
            mock_provider_http(handler),
            patch.object(httpx.AsyncClient, "__aexit__", fail_cleanup),
        ):
            reply = await self._complete(GoogleProvider(), credential=credential)
        self.assertFalse(reply.ok)
        self.assertEqual((reply.input_tokens, reply.output_tokens), (4, 8))
        self.assertFalse(reply.raw.get("usage_unknown", False))
