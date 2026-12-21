"""Gemini thinking levels through the SDK and the OAuth REST client."""

import json
import time

import httpx

from app.auth import AuthMode, ProviderCredential
from app.providers import CouncilMessage
from app.providers.google_provider import GoogleProvider
from tests.support import HermeticAsyncTestCase, mock_provider_http


class GoogleModelTests(HermeticAsyncTestCase):
    async def test_generate_content_thinking_levels(self):
        provider = GoogleProvider()
        messages = [
            CouncilMessage("system", "Be concise."),
            CouncilMessage("user", "Question"),
        ]
        requests = []

        async def handler(_client, request):
            requests.append(request)
            return httpx.Response(
                200,
                request=request,
                json={"candidates": [{"content": {"parts": [{"text": "Answer"}]}}]},
            )

        for credential in (
            ProviderCredential("google", AuthMode.API_KEY, "test-key"),
            ProviderCredential(
                "google",
                AuthMode.OAUTH,
                "test-refresh",
                metadata={
                    "access_token": "test-access",
                    "expiry": time.time() + 3600,
                    "quota_project": "test-project",
                },
            ),
        ):
            for model, effort, level in (
                ("gemini-4-carbon", None, "high"),
                ("gemini-4-carbon", "max", "high"),
                ("gemini-4-neon", "max", "xhigh"),
                ("gemini-4-hydrogen", "max", "xhigh"),
                ("gemini-4-neon", "low", "low"),
                ("gemini-4-hydrogen", "medium", "medium"),
                ("gemini-3.8-flash", "max", "high"),
            ):
                with (
                    self.subTest(mode=credential.mode, model=model, effort=effort),
                    mock_provider_http(handler),
                ):
                    reply = await provider.complete(
                        messages, credential=credential, model=model, effort=effort
                    )
                    self.assertTrue(reply.ok, reply.error)
                    self.assertEqual(len(requests), 1)
                    request = requests.pop()
                    self.assertEqual(
                        request.url.path, f"/v1beta/models/{model}:generateContent"
                    )
                    data = json.loads(request.content)
                    self.assertEqual(
                        data["systemInstruction"]["parts"][0]["text"], "Be concise."
                    )
                    self.assertEqual(
                        data["generationConfig"],
                        {"thinkingConfig": {"thinkingLevel": level}},
                    )
