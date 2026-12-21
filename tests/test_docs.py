"""Documentation and notices that must match the files they describe."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "app" / "static" / "js" / "vendor"
BUNDLE = VENDOR / "markdown-it-15.1.0.mjs"
# Copyright lines of the notices the bundled packages' licenses require.
NOTICES = {
    "punycode.js": "Copyright Mathias Bynens <https://mathiasbynens.be/>",
    "uc.micro": "Copyright Mathias Bynens <https://mathiasbynens.be/>",
    "linkify-it": "Copyright (c) 2015 Vitaly Puzrin.",
    "@oxc-project/runtime": "Copyright (c) 2014-present Sebastian McKenzie and other contributors",
    "rolldown runtime": "Copyright (c) 2024-present VoidZero Inc. & Contributors",
}
# Without a package.json "type": "module", Node loads the app's .js ES modules
# as ESM only by syntax detection, which is on by default from these releases
# of each line (and in every line after 22).
ESM_DETECTION = {20: (20, 19), 22: (22, 7)}


def bundled_packages(bundle: str) -> dict[str, str | None]:
    """Third-party packages the vendored build inlines, with recorded versions.

    The bundle has source path comments for some dependencies and runtime
    helpers. Identify uc.micro, linkify-it and punycode.js by their code.
    """
    banner = re.match(r"/\*! markdown-it (\S+) ", bundle)
    packages: dict[str, str | None] = {"markdown-it": banner and banner.group(1)}
    for name in re.findall(r"^// node_modules/((?:@[^/\s]+/)?[^/\s]+)/", bundle, re.M):
        packages.setdefault(name, None)
    for scope, name, version in re.findall(
        r"^// \\0(@[^+\s]+)\+([^@\s]+)@([^/\s]+)/", bundle, re.M
    ):
        packages[f"{scope}/{name}"] = version
    if re.search(r"^// \\0rolldown/runtime\.js", bundle, re.M):
        packages["rolldown runtime"] = None
    # markdown-it exposes uc.micro as md.utils.lib.ucmicro.
    if re.search(r"\bucmicro: \w+", bundle):
        packages["uc.micro"] = None
    # The LinkifyIt engine behind md.linkify.
    if "__schemas__" in bundle and "fuzzyLink" in bundle:
        packages["linkify-it"] = None
    punycode = re.search(r'version: "([\d.]+)",\s*ucs2:', bundle)
    if punycode:
        packages["punycode.js"] = punycode.group(1)
    return packages


class PackageAssetTests(unittest.TestCase):
    def test_local_ui_assets_are_included_in_package_data(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        patterns = project["tool"]["setuptools"]["package-data"]["app"]
        app = ROOT / "app"
        included = {path for pattern in patterns for path in app.glob(pattern)}
        for directory in (app / "templates", app / "static"):
            for path in directory.rglob("*"):
                if path.suffix in {".html", ".css", ".js", ".mjs", ".svg"}:
                    self.assertIn(path, included, str(path.relative_to(app)))


class VendorNoticeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.readme = (VENDOR / "README.md").read_text(encoding="utf-8")
        self.rows = {
            cells[0]: cells
            for cells in (
                [cell.strip() for cell in line.strip().strip("|").split("|")]
                for line in self.readme.splitlines()
                if line.startswith("| ") and not line.startswith("| ---")
            )
        }

    def test_readme_lists_every_bundled_package_and_its_license_text(self):
        packages = bundled_packages(BUNDLE.read_text(encoding="utf-8"))
        # The packages the bundle was found to inline when it was audited.
        self.assertLessEqual(
            {"mdurl", "entities", *NOTICES},
            set(packages),
        )
        for name, version in packages.items():
            with self.subTest(package=name):
                self.assertIn(name, self.rows, f"{name} is bundled but not listed")
                _, listed_version, spdx, _, license_text = self.rows[name]
                if version:
                    self.assertEqual(listed_version, version)
                self.assertRegex(spdx, r"^(MIT|BSD-2-Clause)$")
                # Both licenses require the notice to ship with the code.
                self.assertRegex(license_text, r"^`[\w.@-]+-LICENSE\.txt`$")
                notice = (VENDOR / license_text.strip("`")).read_text(encoding="utf-8")
                self.assertIn("Copyright", notice)
                self.assertIn(
                    "Permission is hereby granted"
                    if spdx == "MIT"
                    else "Redistribution and use in source and binary forms",
                    notice,
                )

    def test_every_shipped_license_file_is_listed(self):
        for path in VENDOR.glob("*-LICENSE.txt"):
            with self.subTest(path=path.name):
                self.assertIn(f"`{path.name}`", self.readme)

    def test_mit_notices_of_inlined_dependencies_are_shipped(self):
        for name, copyright_line in NOTICES.items():
            with self.subTest(package=name):
                notice = (VENDOR / self.rows[name][4].strip("`")).read_text()
                self.assertIn(copyright_line, notice.splitlines())
                self.assertIn(
                    "The above copyright notice and this permission notice", notice
                )

    def test_recorded_sha256_matches_the_bundle(self):
        recorded = re.search(r"SHA-256 of [^\n]*\n`([0-9a-f]{64})`", self.readme)
        self.assertIsNotNone(recorded)
        self.assertEqual(
            recorded.group(1), hashlib.sha256(BUNDLE.read_bytes()).hexdigest()
        )


class NodeRequirementTests(unittest.TestCase):
    def _module_type_declared(self) -> bool:
        folder = ROOT / "app" / "static" / "js"
        for directory in (folder, *folder.parents):
            manifest = directory / "package.json"
            if manifest.is_file():
                return json.loads(manifest.read_text()).get("type") == "module"
            if directory == ROOT:
                break
        return False

    def test_readme_node_version_can_load_the_frontend_test_modules(self):
        frontend = (ROOT / "tests" / "test_frontend.mjs").read_text()
        self.assertIn('from "../app/static/js/ui-utils.js"', frontend)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        requirement = next(
            line
            for line in readme.splitlines()
            if "required only for frontend tests" in line
        )
        minimums = [
            (int(major), int(minor))
            for major, minor in re.findall(r"(\d+)\.(\d+)(?:\+| or newer)", requirement)
        ]
        self.assertTrue(minimums, requirement)
        self.assertNotRegex(requirement, r"Node\.js \d+\+")
        if not self._module_type_declared():
            for major, minor in minimums:
                with self.subTest(line=major):
                    floor = ESM_DETECTION.get(major, (major, 0))
                    self.assertGreater(major, 19)
                    self.assertNotEqual(major, 21)
                    self.assertGreaterEqual((major, minor), floor)
        # CI installs the newest release of one documented line.
        workflow = (ROOT / ".github" / "workflows" / "checks.yml").read_text()
        ci_major = int(re.search(r"node-version: '(\d+)'", workflow).group(1))
        self.assertIn(ci_major, {major for major, _ in minimums})
        self.assertIn(f"CI uses Node {ci_major}", requirement)


class ReadmeLaunchTokenTests(unittest.TestCase):
    # Records each argument of the fake curl, and the contents of any file it is
    # told to read headers from.
    FAKE_CURL = """#!/bin/sh
for arg in "$@"; do
  printf '%s\\n' "$arg" >> "$CURL_ARGS"
  case "$arg" in @*) cat "${arg#@}" >> "$CURL_HEADERS" ;; esac
done
"""

    def test_documented_curl_keeps_the_launch_token_out_of_process_arguments(self):
        """Other accounts can read every process's arguments with ps."""
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"Bearer \$\(", readme), "a token expanded into curl's arguments"
        )
        commands = [
            block
            for block in re.findall(r"```bash\n(.*?)```", readme, re.S)
            if "launch.token" in block
        ]
        self.assertEqual(len(commands), 1, commands)
        for shell in ("bash", "zsh"):
            executable = shutil.which(shell)
            if not executable:
                continue
            with self.subTest(shell=shell), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "data").mkdir()
                token = "T" * 43
                (root / "data" / "launch.token").write_text(token + "\n")
                (root / "bin").mkdir()
                curl = root / "bin" / "curl"
                curl.write_text(self.FAKE_CURL)
                curl.chmod(0o755)
                env = {
                    "PATH": f"{root / 'bin'}:/usr/bin:/bin",
                    "CURL_ARGS": str(root / "args"),
                    "CURL_HEADERS": str(root / "headers"),
                }
                subprocess.run(
                    [executable, "-c", commands[0]],
                    cwd=root,
                    env=env,
                    check=True,
                    timeout=30,
                )
                arguments = (root / "args").read_text()
                self.assertIn("http://127.0.0.1:8765/api/history", arguments)
                self.assertNotIn(token, arguments)
                self.assertEqual(
                    (root / "headers").read_text(), f"Authorization: Bearer {token}\n"
                )

    def test_listener_remedy_does_not_rely_on_rotating_the_token(self):
        """A listener's page can stay cached at the council's address, where the
        browser shows it without asking the council and it reads the next
        link's token, so rotation needs a new origin or a cleared cache."""
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        remedies = [
            line
            for line in text.splitlines()
            if "fails to start because its port is taken" in line
        ]
        self.assertEqual(len(remedies), 1, remedies)
        remedy = remedies[0]
        self.assertIn("rotate", remedy)
        self.assertIn("another `COUNCIL_PORT`", remedy)
        self.assertRegex(remedy, r"cached files and that address's site data")
        self.assertNotRegex(remedy, r"port is free, rotate the token\.")


if __name__ == "__main__":
    unittest.main()
