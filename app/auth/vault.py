from __future__ import annotations

import fcntl
import json
import os
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from app.auth import AuthMode, ProviderCredential
from app.config import DATA_DIR, PROVIDER_IDS, get_settings


class VaultError(RuntimeError):
    """Recoverable credential-store error, shown without exposing secrets."""


def _usable_key(key: bytes) -> bool:
    try:
        Fernet(key)
    except ValueError:
        return False
    return True


class CredentialVault:
    """Local encrypted store for provider credentials (API keys / OAuth tokens)."""

    def __init__(
        self, vault_path: Path | None = None, key_path: Path | None = None
    ) -> None:
        settings = get_settings()
        self.vault_path = vault_path or settings.vault_path
        self.key_path = key_path or settings.vault_key_path
        # This app instance shares a vault between its routes and providers.
        # A user action invalidates pending work even if it restores exactly
        # the same credentials. A token refresh keeps the same connection.
        self._versions = dict.fromkeys(PROVIDER_IDS, 0)
        for directory in {self.vault_path.parent, self.key_path.parent}:
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            if directory == DATA_DIR:
                directory.chmod(0o700)
        for path in (self.vault_path, self.key_path):
            if path.exists():
                path.chmod(0o600)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        path = self.vault_path.with_suffix(self.vault_path.suffix + ".lock")
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def _cipher(self) -> Fernet:
        try:
            return Fernet(self._load_or_create_key())
        except ValueError as exc:
            raise VaultError(
                "The vault key is invalid. Restore the original vault.key or reset saved connections to reconnect providers."
            ) from exc

    def _load_or_create_key(self) -> bytes:
        if self.key_path.exists():
            key = self.key_path.read_bytes().strip()
            if self.vault_path.exists() or _usable_key(key):
                return key
            # Nothing is encrypted with an unusable key, such as an empty one
            # left by an interrupted first run, so set it aside and start over.
            backup = self.key_path.with_name(
                f"{self.key_path.name}.backup-{secrets.token_hex(8)}"
            )
            os.replace(self.key_path, backup)
            backup.chmod(0o600)
        elif self.vault_path.exists():
            raise VaultError(
                "Encrypted credentials exist but vault.key is missing. Restore the original vault.key or reset saved connections to reconnect providers. The encrypted vault has been preserved."
            )
        key = Fernet.generate_key()
        try:
            fd = os.open(
                self.key_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
        except FileExistsError:
            return self.key_path.read_bytes().strip()
        with os.fdopen(fd, "wb") as key_file:
            key_file.write(key)
            key_file.flush()
            os.fsync(key_file.fileno())
        return key

    def _read_raw(self) -> dict[str, Any]:
        if not self.vault_path.exists():
            return {"providers": {}}
        token = self.vault_path.read_bytes()
        try:
            plaintext = self._cipher().decrypt(token)
            data = json.loads(plaintext.decode("utf-8"))
            if not isinstance(data, dict) or not isinstance(
                data.get("providers"), dict
            ):
                raise ValueError("Invalid vault structure")
            return data
        except (InvalidToken, ValueError, UnicodeError) as exc:
            raise VaultError(
                "The saved credentials cannot be decrypted. Restore the matching vault.key or reset saved connections to reconnect providers. The encrypted vault has been preserved."
            ) from exc

    def _write_raw(self, data: dict[str, Any]) -> None:
        blob = json.dumps(data, indent=2).encode("utf-8")
        token = self._cipher().encrypt(blob)
        temp_path = self.vault_path.with_name(
            f".{self.vault_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        )
        try:
            fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as vault_file:
                vault_file.write(token)
                vault_file.flush()
                os.fsync(vault_file.fileno())
            os.chmod(temp_path, 0o600)
            os.replace(temp_path, self.vault_path)
        finally:
            temp_path.unlink(missing_ok=True)

    def connection_version(self, provider: str) -> int:
        return self._versions.get(provider, 0)

    def save(
        self, credential: ProviderCredential, *, expected_version: int | None = None
    ) -> bool:
        with self._locked():
            version = self.connection_version(credential.provider)
            if expected_version is not None and version != expected_version:
                return False
            data = self._read_raw()
            data.setdefault("providers", {})[credential.provider] = {
                "mode": credential.mode.value,
                "secret": credential.secret,
                "metadata": credential.metadata,
                "label": credential.label,
            }
            self._write_raw(data)
            self._versions[credential.provider] = version + 1
            return True

    def get(self, provider: str) -> ProviderCredential | None:
        with self._locked():
            data = self._read_raw()
            entry = data.get("providers", {}).get(provider)
            if not entry:
                return None
            return ProviderCredential(
                provider=provider,
                mode=AuthMode(entry["mode"]),
                secret=entry["secret"],
                metadata=entry.get("metadata") or {},
                label=entry.get("label") or "",
            )

    def delete(self, provider: str) -> bool:
        with self._locked():
            data = self._read_raw()
            providers = data.get("providers", {})
            if provider in self._versions:
                self._versions[provider] += 1
            if provider not in providers:
                return False
            del providers[provider]
            self._write_raw(data)
            return True

    def list_status(self) -> list[dict[str, Any]]:
        with self._locked():
            data = self._read_raw()
            out: list[dict[str, Any]] = []
            for name, entry in (data.get("providers") or {}).items():
                out.append(
                    {
                        "provider": name,
                        "mode": entry.get("mode"),
                        "label": entry.get("label") or "",
                        "connected": bool(entry.get("secret")),
                        "metadata": {
                            k: v
                            for k, v in (entry.get("metadata") or {}).items()
                            if k not in {"access_token", "refresh_token", "id_token"}
                        },
                    }
                )
            return out

    def save_if_unchanged(
        self, credential: ProviderCredential, expected: ProviderCredential
    ) -> bool:
        """Persist refreshed tokens only if this exact connection still exists."""
        with self._locked():
            data = self._read_raw()
            current = data.get("providers", {}).get(credential.provider)
            original = {
                "mode": expected.mode.value,
                "secret": expected.secret,
                "metadata": expected.metadata,
                "label": expected.label,
            }
            if current != original:
                return False
            data["providers"][credential.provider] = {
                "mode": credential.mode.value,
                "secret": credential.secret,
                "metadata": credential.metadata,
                "label": credential.label,
            }
            self._write_raw(data)
            return True

    def reset(self) -> list[str]:
        """Preserve opaque backups and reset connections after explicit consent."""
        backups = []
        with self._locked():
            for provider in self._versions:
                self._versions[provider] += 1
            suffix = secrets.token_hex(8)
            for path in (self.vault_path, self.key_path):
                if path.exists():
                    backup = path.with_name(f"{path.name}.backup-{suffix}")
                    os.replace(path, backup)
                    backup.chmod(0o600)
                    backups.append(str(backup))
            self._write_raw({"providers": {}})
        return backups

    def export_masked(self, provider: str) -> str | None:
        cred = self.get(provider)
        if not cred or not cred.secret:
            return None
        secret = cred.secret
        if len(secret) <= 8:
            return "••••"
        return f"{secret[:4]}…{secret[-4:]}"
