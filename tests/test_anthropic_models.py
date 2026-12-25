from __future__ import annotations

import json
from unittest.mock import patch

import httpx

from app.auth import AuthMode, ProviderCredential
from app.providers import CouncilMessage, anthropic_provider
from tests.support import HermeticAsyncTestCase, mock_provider_http

MODELS = (
    "claude-fable-5-2",
    "claude-opus-5-6",
    "claude-sonnet-5-6",
    "claude-haiku-5-5",
)


class AnthropicModelTests(HermeticAsyncTestCase):
    async def test_adaptive_effort_and_model_specific_fallback(self):
        requests = []

        async def respond(_client, request):
            requests.append(request)
            return httpx.Response(
                200,
                request=request,
                json={
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": json.loads(request.content)["model"],
                    "content": [{"type": "text", "text": "Answer"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 2, "output_tokens": 1},
                },
            )

        provider = anthropic_provider.AnthropicProvider()
        credential = ProviderCredential("anthropic", AuthMode.API_KEY, "fake")
        with mock_provider_http(respond):
            for model in MODELS:
                for level in ("low", "medium", "high", "max"):
                    with self.subTest(model=model, effort=level):
                        reply = await provider.complete(
                            [CouncilMessage("user", "Question")],
                            credential=credential,
                            model=model,
                            effort=level,
                        )
                        self.assertTrue(reply.ok, reply.error)
                        self.assertEqual(reply.model, model)
                        request = requests[-1]
                        body = json.loads(request.content)
                        self.assertEqual(body["thinking"], {"type": "adaptive"})
                        self.assertEqual(body["output_config"], {"effort": level})
                        if model != "claude-haiku-5-5":
                            self.assertEqual(body["fallbacks"], "default")
                            self.assertIn(
                                "server-side-fallback-2026-07-01",
                                request.headers["anthropic-beta"],
                            )
                        else:
                            self.assertNotIn("fallbacks", body)
                            self.assertNotIn("anthropic-beta", request.headers)

    async def test_claude_code_receives_exact_model_and_native_max_effort(self):
        provider = anthropic_provider.AnthropicProvider()
        credential = ProviderCredential("anthropic", AuthMode.SESSION, "fake")
        with (
            patch.object(
                anthropic_provider, "resolve_cli", return_value="/fake/claude"
            ),
            patch.object(anthropic_provider, "cli_supports", return_value=True),
            patch.object(
                anthropic_provider, "run_cli", return_value='{"result":"Answer"}'
            ) as run,
        ):
            for model in MODELS:
                with self.subTest(model=model):
                    reply = await provider.complete(
                        [CouncilMessage("user", "Question")],
                        credential=credential,
                        model=model,
                        effort="max",
                    )
                    self.assertTrue(reply.ok, reply.error)
                    argv = run.call_args.args[0]
                    self.assertEqual(argv[argv.index("--model") + 1], model)
                    self.assertEqual(argv[argv.index("--effort") + 1], "max")
