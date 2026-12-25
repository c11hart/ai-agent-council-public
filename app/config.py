from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    AliasChoices,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from app.model_catalog import (
    DEFAULT_CHAIR,
    DEFAULT_COUNCILORS,
    MODELS,
    PROVIDER_DEFAULTS,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PROVIDER_IDS = frozenset(MODELS)


class _ListenAddressSource(PydanticBaseSettingsSource):
    """COUNCIL_HOST/COUNCIL_PORT win over legacy HOST/PORT in every source.

    AliasChoices orders names only within one source, and the process
    environment outranks .env, so an exported HOST or PORT would otherwise beat
    the COUNCIL_* value in .env.
    """

    def __init__(
        self, settings_cls: type[BaseSettings], *sources: PydanticBaseSettingsSource
    ) -> None:
        super().__init__(settings_cls)
        # The env and .env sources, highest priority first. Both expose the
        # variables they read, with names lowercased, as env_vars.
        self._sources = sources

    def get_field_value(
        self, field: FieldInfo, field_name: str
    ) -> tuple[Any, str, bool]:
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for preferred, legacy in (("COUNCIL_HOST", "HOST"), ("COUNCIL_PORT", "PORT")):
            value = next(
                (
                    source.env_vars[name]
                    for name in (preferred.lower(), legacy.lower())
                    for source in self._sources
                    if source.env_vars.get(name) is not None
                ),
                None,
            )
            if value is not None:
                # Same key as the env sources' own result, which this overrides.
                values[preferred] = value
        return values


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    host: str = Field(
        default="127.0.0.1", validation_alias=AliasChoices("COUNCIL_HOST", "HOST")
    )
    port: int = Field(
        default=8765,
        ge=1,
        le=65535,
        validation_alias=AliasChoices("COUNCIL_PORT", "PORT"),
    )
    reload: bool = False
    # Reasoning models can spend minutes on hard prompts; leave headroom.
    request_timeout_seconds: float = Field(default=240.0, gt=0, le=600)
    deliberation_timeout_seconds: float = Field(default=900.0, gt=0, le=3600)

    google_client_id: str = ""
    google_client_secret: str = ""
    google_cloud_project: str = ""
    google_redirect_uri: str = ""
    google_oauth_state_ttl_seconds: int = Field(default=600, ge=60, le=3600)
    google_oauth_max_pending: int = Field(default=128, ge=1, le=1024)

    # Per-provider default model (used by the chair and as fallback for
    # councilors that omit a model).
    openai_model: str = PROVIDER_DEFAULTS["openai"]
    anthropic_model: str = PROVIDER_DEFAULTS["anthropic"]
    google_model: str = PROVIDER_DEFAULTS["google"]
    grok_model: str = PROVIDER_DEFAULTS["grok"]
    # Validated like the per-request effort so a typo fails at startup rather
    # than as a 400 from OpenAI on the first deliberation.
    openai_reasoning_effort: Literal["low", "medium", "high", "xhigh", "max"] = "high"
    chair_provider: str = "openai"
    # Belongs to chair_provider: when the chair falls back to another provider,
    # that provider's own default model is used instead. Blank = provider default.
    chair_model: str | None = None
    # Ordered providers to try when the preferred chair isn't connected or
    # fails, before the councilors that answered. Unconnected ones are skipped.
    chair_fallback_order: str = "anthropic,openai,google,grok"
    # Max concurrent subscription-CLI subprocesses across the app.
    cli_max_concurrency: int = Field(default=4, ge=1, le=16)
    # Deliberation history is capped: payloads hold every round of every seat.
    history_max_rows: int = Field(default=500, ge=10, le=10_000)

    # Subscription mode: official vendor CLIs reused for local, signed-in use.
    claude_cli: str = "claude"
    codex_cli: str = "codex"
    # Google's Antigravity CLI (agy) replaced the individual Gemini CLI. Its
    # model catalog differs from the API; blank uses agy's own default model.
    antigravity_cli: str = "agy"
    google_cli_model: str = ""

    # Council seats as comma-separated provider:model pairs. One provider can
    # seat several models.
    councilors: str = DEFAULT_COUNCILORS

    vault_path: Path = DATA_DIR / "credentials.vault"
    vault_key_path: Path = DATA_DIR / "vault.key"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Ranked above the env and .env sources so its host/port replace
        # theirs; explicit constructor arguments still win.
        return (
            init_settings,
            _ListenAddressSource(settings_cls, env_settings, dotenv_settings),
            env_settings,
            dotenv_settings,
            file_secret_settings,
        )

    @field_validator("openai_model", "anthropic_model", "google_model", "grok_model")
    @classmethod
    def blank_means_default(cls, value: str, info: ValidationInfo) -> str:
        # `OPENAI_MODEL=` in .env would otherwise send requests with no model.
        return (
            value.strip() or PROVIDER_DEFAULTS[info.field_name.removesuffix("_model")]
        )

    @field_validator("chair_provider", mode="before")
    @classmethod
    def known_provider(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in PROVIDER_IDS:
            raise ValueError(f"Unknown chair provider: {value}")
        return value

    @model_validator(mode="after")
    def validate_configuration(self) -> Settings:
        if self.chair_model is None:
            self.chair_model = DEFAULT_CHAIR if self.chair_provider == "openai" else ""
        else:
            self.chair_model = self.chair_model.strip()
        if not self.google_redirect_uri.strip():
            host = f"[{self.host}]" if ":" in self.host else self.host
            self.google_redirect_uri = f"http://{host}:{self.port}/auth/google/callback"
        self.councilor_pairs()
        self.chair_fallback_providers()
        return self

    def picker_pairs(self) -> list[tuple[str, str]]:
        # Explicit COUNCILORS controls both the picker and the API, even if
        # blank. Only the built-in picker includes additional opt-in choices.
        if "councilors" in self.model_fields_set:
            return self.councilor_pairs()
        return [
            (provider, model.id)
            for provider, models in MODELS.items()
            for model in models
        ]

    def councilor_pairs(self) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        for item in self.councilors.split(","):
            provider, _, model = item.strip().partition(":")
            provider, model = provider.strip().lower(), model.strip()
            if not provider and not item.strip():
                continue
            if provider not in PROVIDER_IDS:
                raise ValueError(f"Unknown councilor provider: {provider}")
            if len(model) > 200:
                raise ValueError("Councilor model names must be at most 200 characters")
            pairs.append((provider, model or getattr(self, f"{provider}_model")))
        return list(dict.fromkeys(pairs))

    def chair_fallback_providers(self) -> list[str]:
        providers = [
            p.strip().lower() for p in self.chair_fallback_order.split(",") if p.strip()
        ]
        if unknown := set(providers) - PROVIDER_IDS:
            raise ValueError(
                f"Unknown chair fallback provider(s): {', '.join(sorted(unknown))}"
            )
        return list(dict.fromkeys(providers))


@lru_cache
def get_settings() -> Settings:
    return Settings()
