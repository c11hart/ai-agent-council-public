from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx

from app import config
from app.auth import AuthMode, ProviderCredential
from app.auth.vault import CredentialVault
from app.config import Settings, get_settings
from app.main import create_app
from app.providers import ProviderReply
from app.providers.cli_runner import run_cli
from tests.support import (
    HermeticAsyncTestCase,
    HermeticTestCase,
    cli_workspace_base,
)


class IsolationTests(HermeticTestCase):
    def test_default_settings_and_files_are_isolated(self):
        from app import config, db, pricing
        from app.auth import vault

        self.assertIsNone(Settings.model_config["env_file"])
        self.assertTrue(config.DATA_DIR.is_relative_to(self.isolated_root))
        self.assertTrue(pricing.DATA_DIR.is_relative_to(self.isolated_root))
        self.assertTrue(vault.DATA_DIR.is_relative_to(self.isolated_root))
        self.assertTrue(db._db_path().is_relative_to(self.isolated_root))
        self.assertTrue(get_settings().vault_path.is_relative_to(self.isolated_root))
        self.assertEqual(Path.home(), self.isolated_root / "home")
        self.assertEqual(Path.cwd(), self.isolated_root.resolve())
        self.assertNotIn("OPENAI_API_KEY", os.environ)

    def test_accidental_real_network_is_blocked(self):
        with self.assertRaisesRegex(AssertionError, "network access is forbidden"):
            socket.create_connection(("example.com", 443))
        with socket.socket() as sock:
            with self.assertRaisesRegex(AssertionError, "network access is forbidden"):
                sock.connect(("127.0.0.1", 443))


class SecurityApiTests(HermeticAsyncTestCase):
    async def test_testserver_is_rejected_and_security_headers_are_set(self):
        app = create_app(vault=CredentialVault())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            blocked = await client.get("/api/health", headers={"Host": "testserver"})
            self.assertEqual(blocked.status_code, 400)
            response = await client.get("/")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["x-frame-options"], "DENY")
            self.assertIn(
                "frame-ancestors 'none'", response.headers["content-security-policy"]
            )
            self.assertEqual(response.headers["x-content-type-options"], "nosniff")

    async def test_history_database_has_private_permissions(self):
        from app import db

        create_app(vault=CredentialVault())
        self.assertEqual(db._db_path().stat().st_mode & 0o777, 0o600)
        self.assertEqual(db._db_path().parent.stat().st_mode & 0o777, 0o700)


class UpgradedDataPermissionTests(HermeticTestCase):
    """Earlier versions left a 0755 data folder and 0644 history/vault files."""

    def _loosen(self, *paths):
        for path in paths:
            path.chmod(0o755 if path.is_dir() else 0o644)

    def _mode(self, path):
        return path.stat().st_mode & 0o777

    def test_existing_vault_files_and_data_folder_become_private(self):
        CredentialVault().save(
            ProviderCredential("openai", AuthMode.API_KEY, "fake-secret")
        )
        settings = get_settings()
        data = settings.vault_path.parent
        self.assertEqual(data, config.DATA_DIR)
        self._loosen(data, settings.vault_path, settings.vault_key_path)
        # Opening the vault alone must tighten them, without the history DB.
        vault = CredentialVault()
        self.assertEqual(self._mode(data), 0o700)
        self.assertEqual(self._mode(vault.vault_path), 0o600)
        self.assertEqual(self._mode(vault.key_path), 0o600)
        self.assertEqual(vault.get("openai").secret, "fake-secret")

    def test_existing_history_database_and_data_folder_become_private(self):
        from app import db

        db.ensure_schema()
        saved = db._save({"prompt": "kept"}, effort=None, rounds=1)
        path = db._db_path()
        self.assertEqual(path.parent, config.DATA_DIR)
        self._loosen(path.parent, path)
        db.ensure_schema()
        self.assertEqual(self._mode(path.parent), 0o700)
        self.assertEqual(self._mode(path), 0o600)
        self.assertEqual(db._get(saved["id"])["prompt"], "kept")

    def test_custom_folder_keeps_its_mode_while_existing_files_become_private(self):
        from app import db

        shared = self.isolated_root / "shared"
        shared.mkdir()
        vault_path, key_path = shared / "credentials.vault", shared / "vault.key"
        history = shared / "council.db"
        CredentialVault(vault_path, key_path).save(
            ProviderCredential("openai", AuthMode.API_KEY, "fake-secret")
        )
        with patch.dict(os.environ, {"COUNCIL_DB_PATH": str(history)}):
            db.ensure_schema()
            self._loosen(shared, vault_path, key_path, history)
            CredentialVault(vault_path, key_path)
            db.ensure_schema()
        self.assertEqual(self._mode(shared), 0o755)
        for path in (vault_path, key_path, history):
            self.assertEqual(self._mode(path), 0o600, path.name)


class CliIsolationTests(HermeticAsyncTestCase):
    async def test_cli_environment_and_working_folder_are_private(self):
        report = self.isolated_root / "inspect.py"
        report.write_text(
            "import json, os\nfrom pathlib import Path\np=Path.cwd()\nprint(json.dumps({'env':dict(os.environ),'cwd':str(p),'mode':p.stat().st_mode & 0o777}))\n"
        )
        forbidden = {
            "OPENAI_API_KEY",
            "CODEX_API_KEY",
            "CODEX_ACCESS_TOKEN",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_BASE_URL",
            "GOOGLE_API_KEY",
            "GEMINI_API_KEY",
            "XAI_API_KEY",
            "GOOGLE_APPLICATION_CREDENTIALS",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "PYTHONPATH",
            "NODE_OPTIONS",
            "BASH_ENV",
            "UNRELATED_SECRET",
        }
        with patch.dict(os.environ, dict.fromkeys(forbidden, "fake-secret-only")):
            first = json.loads(await run_cli([sys.executable, str(report)], timeout=5))
            second = json.loads(await run_cli([sys.executable, str(report)], timeout=5))
        self.assertFalse(forbidden.intersection(first["env"]))
        self.assertEqual(first["env"]["HOME"], str(self.isolated_root / "home"))
        self.assertEqual(first["mode"], 0o700)
        self.assertNotEqual(first["cwd"], second["cwd"])
        self.assertFalse(Path(first["cwd"]).exists())
        self.assertFalse(Path(second["cwd"]).exists())
        # The child reports a resolved cwd (/private/var on macOS), so compare
        # resolved paths. Workspaces sit in the per-user cache folder, never in
        # the inherited TMPDIR, tempfile's directory, app data or the project.
        cwd = Path(first["cwd"])
        self.assertEqual(
            cwd.parent, cli_workspace_base(self.isolated_root / "home").resolve()
        )
        for outside in (
            os.environ["TMPDIR"],
            tempfile.gettempdir(),
            config.DATA_DIR,
            config.ROOT,
        ):
            self.assertFalse(cwd.is_relative_to(Path(outside).resolve()), outside)

    def _descendant_script(self):
        script = self.isolated_root / "tree.py"
        pids = self.isolated_root / "pids.json"
        script.write_text(
            "import json, os, subprocess, sys, time\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            f"open({str(pids)!r}, 'w').write(json.dumps([os.getpid(), child.pid]))\n"
            "time.sleep(30)\n"
        )
        return script, pids

    def _alive(self, pid):
        status = Path(f"/proc/{pid}/stat")
        if status.exists():
            try:
                # The process name can contain spaces, so split after its ).
                if status.read_text().rsplit(")", 1)[1].strip().startswith("Z"):
                    return False
            except (FileNotFoundError, ProcessLookupError):
                # It ended before the file was opened, or before it was read.
                return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    async def _assert_tree_dead(self, pids):
        try:
            for _ in range(20):
                if not any(self._alive(pid) for pid in pids):
                    break
                await asyncio.sleep(0.05)
            self.assertFalse(
                any(self._alive(pid) for pid in pids),
                f"CLI descendants survived cleanup: {pids}",
            )
        finally:
            # A failed regression test must never leave its own orphans.
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    async def test_timeout_raises_and_reaps_child(self):
        script, pid_file = self._descendant_script()
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            await run_cli([sys.executable, str(script)], timeout=0.5)
        self.assertTrue(pid_file.exists(), "Fake CLI failed before spawning the child")
        await self._assert_tree_dead(json.loads(pid_file.read_text()))

    async def test_successful_parent_exit_still_kills_grandchild(self):
        script, pid_file = self._descendant_script()
        script.write_text(
            script.read_text().replace("time.sleep(30)\n", "print('done')\n")
        )
        self.assertEqual(
            (await run_cli([sys.executable, str(script)], timeout=5)).strip(), "done"
        )
        await self._assert_tree_dead(json.loads(pid_file.read_text()))

    async def test_cancellation_kills_parent_and_grandchild(self):
        script, pid_file = self._descendant_script()
        task = asyncio.create_task(run_cli([sys.executable, str(script)], timeout=30))
        for _ in range(100):
            if pid_file.exists():
                break
            await asyncio.sleep(0.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(pid_file.exists())
        await self._assert_tree_dead(json.loads(pid_file.read_text()))

    async def test_cancel_while_the_cli_is_starting_kills_what_it_started(self):
        script, pid_file = self._descendant_script()
        create = asyncio.create_subprocess_exec

        async def slow_start(*argv, **options):
            process = await create(*argv, **options)
            await asyncio.sleep(2)
            return process

        with patch.object(asyncio, "create_subprocess_exec", slow_start):
            task = asyncio.create_task(
                run_cli([sys.executable, str(script)], timeout=30)
            )
            for _ in range(180):
                if pid_file.exists() and pid_file.read_text():
                    break
                await asyncio.sleep(0.01)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        await self._assert_tree_dead(json.loads(pid_file.read_text()))


class CriticalCostTests(HermeticTestCase):
    def test_subscription_usage_is_not_billed_as_api(self):
        from app.council import _apply_cost

        reply = ProviderReply(
            provider="openai",
            model="gpt-6-sol",
            content="answer",
            latency_ms=1,
            billing="subscription",
            input_tokens=1_000_000,
            output_tokens=1_000_000,
        )
        _apply_cost(reply)
        self.assertIsNone(reply.cost_usd)

    def test_malformed_or_negative_price_overrides_do_not_break_cost(self):
        from app import pricing

        path = pricing.DATA_DIR / "pricing.json"
        for content in (
            "[]",
            "42",
            '"oops"',
            "null",
            "{bad",
            '{"gpt-6-sol": [-1, 2]}',
            '{"gpt-6-sol": ["NaN", 2]}',
            '{"gpt-6-sol": [true, 2]}',
        ):
            with self.subTest(content=content):
                path.write_text(content)
                self.assertEqual(pricing.estimate_cost("gpt-6-sol", 1_000_000, 0), 2.0)

    def test_price_override_takes_precedence_over_scheduled_rates(self):
        from datetime import date

        from app import pricing

        (pricing.DATA_DIR / "pricing.json").write_text('{"gemini-3.8-flash": [9, 11]}')
        self.assertEqual(
            pricing.rate_for("gemini-3.8-flash", on=date(2027, 1, 1)), (9.0, 11.0)
        )
