from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import httpx

from app.auth import AuthMode, ProviderCredential
from app.config import get_settings
from app.main import create_app
from tests.support import HermeticAsyncTestCase, mock_provider_http
from tests.test_cli_probe import AGY_HELP, UPGRADED_AGY_HELP, fake_cli


class ConnectionChangeTests(HermeticAsyncTestCase):
    async def asyncSetUp(self):
        self.enterContext(
            patch.multiple(
                get_settings(),
                google_client_id="fake-client",
                google_client_secret="fake-secret",
                google_cloud_project="fake-project",
            )
        )
        self.app = create_app()
        self.vault = self.app.state.vault
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://127.0.0.1"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def _start(self):
        response = await self.client.post("/auth/google/start")
        self.assertEqual(response.status_code, 200)
        url = response.json()["authorization_url"]
        return parse_qs(urlsplit(url).query)["state"][0]

    async def _callback(self, state, code="old"):
        return await self.client.get(
            "/auth/google/callback", params={"code": code, "state": state}
        )

    def _google_response(self, request):
        if request.method == "POST":
            code = parse_qs(request.content.decode())["code"][0]
            return httpx.Response(
                200,
                request=request,
                json={
                    "access_token": f"access-{code}",
                    "refresh_token": f"refresh-{code}",
                    "expires_in": 3600,
                },
            )
        return httpx.Response(200, request=request, json={"email": "fake@example.test"})

    async def _change(self, kind):
        if kind == "reset":
            response = await self.client.post(
                "/api/connections/reset", json={"confirm": True}
            )
        elif kind == "disconnect":
            response = await self.client.delete("/api/connections/google")
        elif kind == "cli":
            binary = fake_cli(self.isolated_root, "agy", UPGRADED_AGY_HELP, "stderr")
            with patch.object(get_settings(), "antigravity_cli", str(binary)):
                response = await self.client.post(
                    "/api/connections/cli", json={"provider": "google"}
                )
        else:
            response = await self.client.post(
                "/api/connections/api-key",
                json={"provider": "google", "api_key": kind},
            )
        self.assertEqual(response.status_code, 200, response.text)

    async def test_unusable_cli_preserves_google_connection_and_pending_sign_in(self):
        await self._change("original-key")
        original = self.vault.get("google")
        state = await self._start()
        for help_exit in (0, 2):
            binary = fake_cli(
                self.isolated_root, "agy", AGY_HELP, "stderr", help_exit=help_exit
            )
            get_settings().antigravity_cli = str(binary)
            response = await self.client.post(
                "/api/connections/cli", json={"provider": "google"}
            )
            self.assertEqual(response.status_code, 422)
            if not help_exit:
                self.assertIn("--disable-slash-commands", response.json()["detail"])
            self.assertTrue(Path(f"{binary}.probes").exists())
            self.assertFalse(Path(f"{binary}.argv").exists())
            self.assertEqual(self.vault.get("google"), original)

        async def handler(_client, request):
            return self._google_response(request)

        with mock_provider_http(handler):
            self.assertEqual((await self._callback(state)).status_code, 307)
        self.assertEqual(self.vault.get("google").mode, AuthMode.OAUTH)

    async def test_codex_requires_shell_switch_before_replacing_key(self):
        binary = self.isolated_root / "codex"
        binary.write_text(
            "#!/bin/sh\n"
            'if [ "$*" != "features list" ]; then exit 2; fi\n'
            'echo "apps stable false"\n'
        )
        binary.chmod(0o700)
        get_settings().codex_cli = str(binary)
        original = ProviderCredential("openai", AuthMode.API_KEY, "fake")
        self.vault.save(original)
        response = await self.client.post(
            "/api/connections/cli", json={"provider": "openai"}
        )
        self.assertEqual(response.status_code, 422)
        self.assertIn("shell tool", response.json()["detail"])
        self.assertEqual(self.vault.get("openai"), original)

    async def test_delayed_cli_probe_cannot_overwrite_a_new_connection(self):
        def change_connection(provider, _command):
            self.vault.save(ProviderCredential(provider, AuthMode.API_KEY, "new"))
            return "/fake/agy"

        with patch("app.api.routes._check_cli", side_effect=change_connection):
            response = await self.client.post(
                "/api/connections/cli", json={"provider": "google"}
            )
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.vault.get("google").secret, "new")

    async def _probe_while_changing(self, *changes):
        loop = asyncio.get_running_loop()
        started, release = asyncio.Event(), threading.Event()

        def probe(_provider, _command):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(5):
                raise AssertionError("The CLI probe was never released")
            return "/fake/agy"

        with patch("app.api.routes._check_cli", probe):
            pending = asyncio.create_task(
                self.client.post("/api/connections/cli", json={"provider": "google"})
            )
            try:
                await asyncio.wait_for(started.wait(), 2)
                for change in changes:
                    await self._change(change)
            finally:
                release.set()
                response = await asyncio.wait_for(pending, 2)
        self.assertEqual(response.status_code, 409, response.text)

    async def test_reset_cancels_pending_cli_for_previously_absent_provider(self):
        self.assertIsNone(self.vault.get("google"))
        await self._probe_while_changing("reset")
        self.assertIsNone(self.vault.get("google"))

    async def test_delayed_cli_cannot_overwrite_key_changed_then_restored(self):
        await self._change("original-key")
        original = self.vault.get("google")
        await self._probe_while_changing("replacement-key", "original-key")
        self.assertEqual(self.vault.get("google"), original)

    async def test_relative_cli_paths_work_for_probe_and_inference(self):
        for from_path in (False, True):
            with self.subTest(from_path=from_path):
                binary = fake_cli(
                    self.isolated_root, "agy", UPGRADED_AGY_HELP, "stderr", reply="OK"
                )
                # Keep the executable name of a symlink visible to the child.
                target = binary.with_name("real-cli")
                binary.rename(target)
                binary.symlink_to(target)
                relative = binary.relative_to(self.isolated_root)
                get_settings().antigravity_cli = "agy" if from_path else f"./{relative}"
                with patch.dict(os.environ, PATH=str(relative.parent)):
                    response = await self.client.post(
                        "/api/connections/cli", json={"provider": "google"}
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(
                        self.vault.get("google").secret, str(Path.cwd() / relative)
                    )
                    self.assertFalse(Path(f"{binary}.argv").exists())
                    test = await self.client.post(
                        "/api/preflight", json={"provider": "google"}
                    )
                self.assertTrue(test.json()["ok"], test.text)
                self.assertTrue(Path(f"{binary}.argv").exists())

    async def test_delayed_callback_preserves_connection_changes_including_aba(self):
        for changes in (
            ("replacement-key",),
            ("cli",),
            ("disconnect",),
            ("reset",),
            ("replacement-key", "original-key"),
        ):
            with self.subTest(changes=changes):
                await self._change("original-key")
                original = self.vault.get("google")
                state = await self._start()
                started, release = asyncio.Event(), asyncio.Event()

                async def handler(_client, request, started=started, release=release):
                    if request.method == "POST":
                        started.set()
                        await release.wait()
                    return self._google_response(request)

                with mock_provider_http(handler):
                    callback = asyncio.create_task(self._callback(state))
                    try:
                        await asyncio.wait_for(started.wait(), 2)
                        for change in changes:
                            await self._change(change)
                        expected = self.vault.get("google")
                        if changes[-1] == "original-key":
                            self.assertEqual(expected, original)
                    finally:
                        release.set()
                    response = await asyncio.wait_for(callback, 2)
                self.assertEqual(response.status_code, 307)
                self.assertEqual(response.headers["location"], "/?google_error=changed")
                self.assertEqual(self.vault.get("google"), expected)

    async def test_connection_changes_invalidate_not_yet_started_callbacks(self):
        for change in ("reset", "disconnect", "replacement-key", "cli"):
            with self.subTest(change=change):
                await self._change("original-key")
                state = await self._start()
                await self._change(change)
                expected = self.vault.get("google")

                async def handler(_client, _request):
                    self.fail("An invalidated OAuth flow must not exchange its code")

                with mock_provider_http(handler):
                    response = await self._callback(state)
                self.assertEqual(response.status_code, 307)
                self.assertEqual(response.headers["location"], "/?google_error=expired")
                self.assertEqual(self.vault.get("google"), expected)

    async def test_disconnect_cancels_sign_in_even_without_saved_connection(self):
        state = await self._start()
        response = await self.client.delete("/api/connections/google")
        self.assertEqual(response.status_code, 404)
        exchanges = []

        async def handler(_client, request):
            exchanges.append(request)
            return self._google_response(request)

        # Google would accept the code, so only the cancelled state can stop
        # the sign-in (the network guard's error would also end it).
        with mock_provider_http(handler):
            callback = await self._callback(state)
        self.assertEqual(callback.headers["location"], "/?google_error=expired")
        self.assertEqual(exchanges, [])
        self.assertIsNone(self.vault.get("google"))

    async def test_completed_oauth_connection_invalidates_other_inflight_sign_in(self):
        first_state, second_state = await self._start(), await self._start()
        started, release = asyncio.Event(), asyncio.Event()

        async def handler(_client, request):
            if request.method == "POST" and b"code=old" in request.content:
                started.set()
                await release.wait()
            return self._google_response(request)

        with mock_provider_http(handler):
            first = asyncio.create_task(self._callback(first_state))
            try:
                await asyncio.wait_for(started.wait(), 2)
                second = await self._callback(second_state, "new")
                self.assertEqual(second.headers["location"], "/?connected=google")
            finally:
                release.set()
            stale = await asyncio.wait_for(first, 2)
        self.assertEqual(stale.headers["location"], "/?google_error=changed")
        saved = self.vault.get("google")
        self.assertEqual(saved.mode, AuthMode.OAUTH)
        self.assertEqual(saved.secret, "refresh-new")
        self.assertEqual(saved.label, "fake@example.test")

    async def test_legitimate_sign_in_survives_unrelated_provider_changes(self):
        state = await self._start()
        response = await self.client.post(
            "/api/connections/api-key",
            json={"provider": "openai", "api_key": "fake-openai"},
        )
        self.assertEqual(response.status_code, 200)

        async def handler(_client, request):
            return self._google_response(request)

        with mock_provider_http(handler):
            callback = await self._callback(state, "valid")
        self.assertEqual(callback.headers["location"], "/?connected=google")
        self.assertEqual(self.vault.get("google").secret, "refresh-valid")
        replay = await self._callback(state, "valid")
        self.assertEqual(replay.headers["location"], "/?google_error=expired")


class FallbackCouncilorTests(HermeticAsyncTestCase):
    async def test_empty_configuration_publishes_the_default_api_seats(self):
        settings = get_settings()
        with patch.object(settings, "councilors", " , "):
            app = create_app()
            app.state.vault.save(ProviderCredential("google", AuthMode.API_KEY, "fake"))
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
            ) as client:
                response = await client.get("/api/providers")
                self.assertEqual(response.status_code, 200)
                data = response.json()
                self.assertEqual(
                    [(seat["provider"], seat["model"]) for seat in data["councilors"]],
                    [
                        (provider["id"], provider["default_model"])
                        for provider in data["providers"]
                    ],
                )
                self.assertEqual(
                    [
                        seat["provider"]
                        for seat in data["councilors"]
                        if seat["connected"]
                    ],
                    ["google"],
                )
                self.assertTrue(all(seat["label"] for seat in data["councilors"]))
                # Disconnected seats still expose the same requested model
                # without making paid provider requests.
                app.state.vault.delete("google")
                result = await client.post(
                    "/api/deliberate", json={"prompt": "test", "synthesize": False}
                )
                self.assertEqual(result.status_code, 200)
                self.assertEqual(
                    [
                        (reply["provider"], reply["model"])
                        for reply in result.json()["replies"]
                    ],
                    [(seat["provider"], seat["model"]) for seat in data["councilors"]],
                )
