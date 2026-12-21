"""CLI capability probes: usage on either stream, whole option names only."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from app.auth import AuthMode, ProviderCredential
from app.config import get_settings
from app.providers import CouncilMessage
from app.providers.anthropic_provider import AnthropicProvider
from app.providers.cli_runner import cli_supports
from app.providers.google_provider import GoogleProvider
from tests.support import HermeticAsyncTestCase, HermeticTestCase

# agy 1.1.4 is a Go binary: `agy --help` exits 0 and prints this to stderr
# only. It does not list --disable-slash-commands.
AGY_HELP = (Path(__file__).with_name("fixtures") / "agy-1.1.4-help.txt").read_text()
SWITCH = "  --disable-slash-commands        Disable slash commands\n"
UPGRADED_AGY_HELP = AGY_HELP.replace("  --log-file", SWITCH + "  --log-file", 1)
# Claude Code (commander.js) prints its usage to stdout.
CLAUDE_HELP = """Usage: claude [options] [command] [prompt]

Options:
  --allowedTools, --allowed-tools <tools...>  Tool names to allow
  --disable-slash-commands                    Disable all skills
  --effort <level>                            Effort level for the session
  -p, --print                                 Print response and exit
  --safe-mode                                 Ignore customizations
"""
# Every option here only extends, or is extended by, a probed name.
LOOKALIKE_HELP = """Usage of agy:
  --disable-slash-commands-v2     Newer switch
  --effort-level                  Effort level
  --model                         Model for the current CLI session
  --print-timeout                 Timeout for print mode wait
  --sandbox-foo                   Sandbox variant
  --safe-mode-lite                Partial customization filter
"""
# Answers the --help probe on the configured stream; any other call records
# argv and stdin, then prints the configured reply.
FAKE_CLI = r"""
import json, pathlib, sys

here = pathlib.Path(__file__)
setup = json.loads(pathlib.Path(f"{here}.json").read_text())
if sys.argv[1:] == ["--help"]:
    with open(f"{here}.probes", "a") as log:
        log.write("probe\n")
    getattr(sys, setup["stream"]).write(setup["usage"])
    sys.exit(setup.get("help_exit", 0))
pathlib.Path(f"{here}.argv").write_text(json.dumps(sys.argv[1:]))
pathlib.Path(f"{here}.stdin").write_text(sys.stdin.read())
sys.stdout.write(setup.get("reply", ""))
"""


def fake_cli(root: Path, name: str, usage: str, stream: str, **setup) -> Path:
    folder = Path(tempfile.mkdtemp(prefix=f"bin-{name}-", dir=root))
    script = folder / name
    script.write_text(f"#!{sys.executable}\n{FAKE_CLI}")
    script.chmod(0o755)
    Path(f"{script}.json").write_text(
        json.dumps({"usage": usage, "stream": stream, **setup})
    )
    return script


class CapabilityProbeTests(HermeticTestCase):
    def test_go_usage_printed_to_stderr_is_read(self):
        fake = fake_cli(self.isolated_root, "agy", AGY_HELP, "stderr")
        for flag in ("--sandbox", "--print", "--mode", "--model"):
            self.assertTrue(cli_supports(str(fake), flag), flag)
        self.assertFalse(cli_supports(str(fake), "--disable-slash-commands"))
        upgraded = fake_cli(self.isolated_root, "agy", UPGRADED_AGY_HELP, "stderr")
        self.assertTrue(cli_supports(str(upgraded), "--disable-slash-commands"))
        # One probe per binary version, whichever stream it used.
        self.assertEqual(len(Path(f"{upgraded}.probes").read_text().split()), 1)

    def test_usage_printed_to_stdout_is_read(self):
        fake = fake_cli(self.isolated_root, "claude", CLAUDE_HELP, "stdout")
        for flag in ("--safe-mode", "--effort", "--print", "--allowed-tools"):
            self.assertTrue(cli_supports(str(fake), flag), flag)
        self.assertFalse(cli_supports(str(fake), "--sandbox"))

    def test_option_that_only_extends_the_probed_name_is_not_support(self):
        for stream in ("stdout", "stderr"):
            fake = fake_cli(self.isolated_root, "agy", LOOKALIKE_HELP, stream)
            for flag in (
                "--disable-slash-commands",
                "--effort",
                "--mode",
                "--print",
                "--sandbox",
                "--safe-mode",
            ):
                self.assertFalse(cli_supports(str(fake), flag), (stream, flag))
            self.assertTrue(cli_supports(str(fake), "--model"))

    def test_failed_probe_is_not_read_as_usage(self):
        # An error that echoes the option is not a capability listing.
        fake = fake_cli(
            self.isolated_root,
            "agy",
            "unknown flag; did you mean --disable-slash-commands?\n",
            "stderr",
            help_exit=2,
        )
        with self.assertRaisesRegex(RuntimeError, "Cannot inspect CLI capabilities"):
            cli_supports(str(fake), "--disable-slash-commands")


class SubscriptionProbeTests(HermeticAsyncTestCase):
    async def _ask_agy(self, fake: Path):
        get_settings().antigravity_cli = str(fake)
        return await GoogleProvider().complete(
            [CouncilMessage("user", "hello")],
            credential=ProviderCredential("google", AuthMode.SESSION, str(fake)),
        )

    async def _ask_claude(self, fake: Path):
        get_settings().claude_cli = str(fake)
        return await AnthropicProvider().complete(
            [CouncilMessage("user", "hello")],
            credential=ProviderCredential("anthropic", AuthMode.SESSION, str(fake)),
            effort="high",
        )

    async def test_upgraded_agy_printing_usage_to_stderr_is_used(self):
        fake = fake_cli(
            self.isolated_root, "agy", UPGRADED_AGY_HELP, "stderr", reply="answer\n"
        )
        reply = await self._ask_agy(fake)
        self.assertTrue(reply.ok, reply.error)
        self.assertEqual(reply.content, "answer")
        argv = json.loads(Path(f"{fake}.argv").read_text())
        self.assertIn("--disable-slash-commands", argv)
        self.assertIn("--sandbox", argv)
        self.assertEqual(argv[argv.index("--mode") + 1], "plan")

    async def test_agy_without_isolation_switch_is_refused_before_inference(self):
        for usage in (AGY_HELP, LOOKALIKE_HELP):
            fake = fake_cli(self.isolated_root, "agy", usage, "stderr", reply="x")
            reply = await self._ask_agy(fake)
            self.assertFalse(reply.ok)
            self.assertIn("update agy", reply.error)
            self.assertTrue(Path(f"{fake}.probes").exists())
            self.assertFalse(Path(f"{fake}.argv").exists())

    async def test_claude_optional_flags_follow_its_listed_options(self):
        listed = fake_cli(
            self.isolated_root,
            "claude",
            CLAUDE_HELP,
            "stdout",
            reply='{"result":"answer"}',
        )
        reply = await self._ask_claude(listed)
        self.assertTrue(reply.ok, reply.error)
        argv = json.loads(Path(f"{listed}.argv").read_text())
        self.assertIn("--safe-mode", argv)
        self.assertEqual(argv[argv.index("--effort") + 1], "high")
        self.assertNotIn("reasoning effort", Path(f"{listed}.stdin").read_text())

        # Lookalike options must not enable flags this Claude would reject.
        unlisted = fake_cli(
            self.isolated_root,
            "claude",
            LOOKALIKE_HELP,
            "stdout",
            reply='{"result":"answer"}',
        )
        reply = await self._ask_claude(unlisted)
        self.assertTrue(reply.ok, reply.error)
        argv = json.loads(Path(f"{unlisted}.argv").read_text())
        self.assertNotIn("--safe-mode", argv)
        self.assertNotIn("--effort", argv)
        self.assertIn(
            "Use high reasoning effort", Path(f"{unlisted}.stdin").read_text()
        )
        self.assertTrue(reply.raw["warnings"])
