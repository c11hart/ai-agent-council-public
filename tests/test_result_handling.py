"""Regression tests for validation, history snapshots and strict JSON output."""

from __future__ import annotations

import json
import time
from contextlib import closing
from unittest.mock import patch

import httpx

from app import db, pricing
from app.auth import AuthMode, ProviderCredential
from app.config import get_settings
from app.main import create_app
from tests.support import HermeticAsyncTestCase, mock_provider_http


class ResultHandlingTests(HermeticAsyncTestCase):
    async def asyncSetUp(self):
        self.app = create_app()
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://127.0.0.1"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def test_key_errors_omit_both_field_and_whole_body_inputs(self):
        key = "private-test-value"
        for body, field in [
            ({"api_key": key}, "provider"),
            ({"provider": "google", "api_key": key * 300}, "api_key"),
            ({"provider": "google", "api_key": {"nested": key}}, "api_key"),
            ([{"provider": "google", "api_key": key}], None),
        ]:
            with self.subTest(field=field):
                response = await self.client.post("/api/connections/api-key", json=body)
                self.assertEqual(response.status_code, 422)
                self.assertNotIn(key, response.text)
                (error,) = response.json()["detail"]
                self.assertNotIn("input", error)
                self.assertEqual(error["loc"], ["body", field] if field else ["body"])
                self.assertTrue(error["msg"])

    async def test_connection_redaction_with_asgi_root_path(self):
        transport = httpx.ASGITransport(app=self.app, root_path="/prefix")
        async with httpx.AsyncClient(
            transport=transport, base_url="http://localhost/prefix/"
        ) as client:
            response = await client.post(
                "api/connections/api-key", json={"api_key": "private-test-value"}
            )
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("private-test-value", response.text)

    async def test_non_utf8_text_bodies_produce_readable_validation_errors(self):
        for url in ("/api/deliberate", "/api/deliberate/stream"):
            with self.subTest(url=url):
                response = await self.client.post(
                    url, content=b"caf\xe9", headers={"Content-Type": "text/plain"}
                )
                self.assertEqual(response.status_code, 422)
                self.assertTrue(response.json()["detail"][0]["msg"])

    async def test_history_count_and_items_share_a_snapshot_during_delete(self):
        saved = await db.save_deliberation({"prompt": "test"}, effort=None, rounds=1)
        connect = db._connect
        deleted = []

        def delete_before_count(sql):
            if sql.startswith("SELECT COUNT("):
                # A second connection can commit while the WAL reader is open.
                with closing(connect()) as writer, writer:
                    changed = writer.execute(
                        "DELETE FROM deliberations WHERE id = ?", (saved["id"],)
                    ).rowcount
                deleted.append(changed)

        def traced_connection():
            conn = connect()
            conn.set_trace_callback(delete_before_count)
            return conn

        with patch.object(db, "_connect", traced_connection):
            page = (await self.client.get("/api/history")).json()
        self.assertEqual(deleted, [1])
        self.assertEqual([item["id"] for item in page["items"]], [saved["id"]])
        self.assertEqual(page["total"], 1)
        current = (await self.client.get("/api/history")).json()
        self.assertEqual(current, {"items": [], "total": 0})

    async def _run_google(self, text, *, stream, served_model=None):
        get_settings().google_cloud_project = "fake-project"
        self.app.state.vault.save(
            ProviderCredential(
                "google",
                AuthMode.OAUTH,
                "fake-refresh",
                metadata={"access_token": "fake-access", "expiry": time.time() + 3600},
            )
        )

        async def respond(_client, request):
            data = {
                "candidates": [
                    {"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2},
            }
            if served_model:
                data["modelVersion"] = served_model
            return httpx.Response(
                200, request=request, content=json.dumps(data).encode("ascii")
            )

        url = "/api/deliberate/stream" if stream else "/api/deliberate"
        body = {
            "prompt": "Question",
            "councilors": [{"provider": "google"}],
            "chair_provider": "google",
        }
        with mock_provider_http(respond):
            response = await self.client.post(url, json=body)
        self.assertEqual(response.status_code, 200)

        def reject_constant(name):
            self.fail(f"Invalid JSON number {name}")

        if stream:
            events = [
                json.loads(line, parse_constant=reject_constant)
                for line in response.text.splitlines()
            ]
            self.assertEqual(events[-1]["type"], "result")
            return events[-1]["data"]
        return json.loads(response.text, parse_constant=reject_constant)

    async def test_surrogate_in_reply_keeps_results_and_history_readable(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                result = await self._run_google("before \ud800 after 🌐", stream=stream)
                expected = "before \\ud800 after 🌐"
                self.assertEqual(result["replies"][0]["content"], expected)
                self.assertEqual(result["rounds"][0][0]["content"], expected)
                self.assertEqual(result["verdict"]["content"], expected)
                self.assertEqual(result["chair_attempts"][0]["content"], expected)
                detail = await self.client.get(f"/api/history/{result['id']}")
                self.assertEqual(detail.json(), result)
                with closing(db._connect()) as conn:
                    stored = conn.execute(
                        "SELECT payload FROM deliberations WHERE id = ?",
                        (result["id"],),
                    ).fetchone()[0]
                self.assertEqual(json.loads(stored)["verdict"]["content"], expected)
        page = (await self.client.get("/api/history")).json()
        self.assertEqual(page["total"], 2)

    async def test_legacy_history_with_unpaired_surrogates_is_repaired_on_read(self):
        saved = await db.save_deliberation({"prompt": "old"}, effort=None, rounds=1)
        legacy = {"prompt": "old", "replies": [{"content": "answer\udfff"}]}
        with closing(db._connect()) as conn, conn:
            conn.execute(
                "UPDATE deliberations SET payload = ? WHERE id = ?",
                (json.dumps(legacy), saved["id"]),
            )
        response = await self.client.get(f"/api/history/{saved['id']}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["replies"][0]["content"], "answer\\udfff")

    async def test_finite_rates_that_overflow_are_unpriced_in_strict_json(self):
        model = get_settings().google_model
        (pricing.DATA_DIR / "pricing.json").write_text(json.dumps({model: [1e308, 1]}))
        self.assertIsNone(pricing.estimate_cost(model, 4, 2))
        for stream in (False, True):
            with self.subTest(stream=stream):
                result = await self._run_google("answer", stream=stream)
                self.assertIsNone(result["replies"][0]["cost_usd"])
                self.assertIsNone(result["verdict"]["cost_usd"])
                self.assertIsNone(result["usage_totals"]["cost_usd"])
                self.assertTrue(result["usage_totals"]["has_unpriced"])

    async def test_legacy_overflow_does_not_break_history_list_or_detail(self):
        saved = await db.save_deliberation({"prompt": "old"}, effort=None, rounds=1)
        legacy = {"usage_totals": {"cost_usd": float("inf"), "has_unpriced": False}}
        with closing(db._connect()) as conn, conn:
            conn.execute(
                "UPDATE deliberations SET payload = ?, cost_usd = ? WHERE id = ?",
                (json.dumps(legacy), float("inf"), saved["id"]),
            )
        page = (await self.client.get("/api/history")).json()
        self.assertIsNone(page["items"][0]["cost_usd"])
        detail = await self.client.get(f"/api/history/{saved['id']}")
        totals = detail.json()["usage_totals"]
        self.assertIsNone(totals["cost_usd"])
        self.assertTrue(totals["has_unpriced"])

    async def test_known_overflowing_rate_cannot_fall_back_to_an_alias_price(self):
        served = "gemini-3.8-flash"
        alias = get_settings().google_model
        (pricing.DATA_DIR / "pricing.json").write_text(json.dumps({served: [1e308, 1]}))
        self.assertIsNotNone(pricing.estimate_cost(alias, 4, 2))
        self.assertIsNone(pricing.estimate_cost(served, 4, 2, fallback_model=alias))
        result = await self._run_google("answer", stream=True, served_model=served)
        self.assertEqual(result["replies"][0]["model"], served)
        self.assertIsNone(result["replies"][0]["cost_usd"])
        self.assertTrue(result["usage_totals"]["has_unpriced"])
