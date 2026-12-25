"""Built-in text models in picker order. The first model is the provider default."""

from typing import NamedTuple


class Model(NamedTuple):
    id: str
    label: str
    # Standard input and output prices in USD per million tokens.
    rate: tuple[float, float]
    # Omitted API councilors run every default seat. Keep extra choices opt-in.
    default_seat: bool = True


DEFAULT_CHAIR = "gpt-6.3-astra"
MODELS = {
    "anthropic": (
        Model("claude-opus-5-5", "Claude Opus 5.5", (4.0, 20.0)),
        # Opt-in: Opus 5.6 rejects requests from organizations without 30-day
        # data retention.
        Model("claude-opus-5-6", "Claude Opus 5.6", (4.0, 20.0), default_seat=False),
        Model("claude-fable-5-2", "Claude Fable 5.2", (8.0, 40.0)),
        Model(
            "claude-sonnet-5-6", "Claude Sonnet 5.6", (2.0, 10.0), default_seat=False
        ),
        Model("claude-sonnet-5-5", "Claude Sonnet 5.5", (2.0, 10.0)),
        Model("claude-haiku-5-5", "Claude Haiku 5.5", (0.10, 0.50), default_seat=False),
    ),
    "openai": (
        Model("gpt-6.2-sol", "GPT-6.2 Sol", (2.0, 10.0)),
        Model("gpt-6.1-terra", "GPT-6.1 Terra", (1.0, 5.0)),
        Model("gpt-6-luna", "GPT-6 Luna", (0.10, 0.50)),
        Model(DEFAULT_CHAIR, "GPT-6.3 Astra", (8.0, 40.0)),
    ),
    "google": (
        Model("gemini-4-carbon", "Gemini 4 Carbon", (4.0, 20.0)),
        Model("gemini-4-neon", "Gemini 4 Neon", (3.0, 15.0), default_seat=False),
        Model("gemini-4-hydrogen", "Gemini 4 Hydrogen", (1.50, 7.50)),
    ),
    "grok": (Model("grok-4.7", "Grok 4.7", (2.0, 6.0)),),
}

PROVIDER_DEFAULTS = {provider: models[0].id for provider, models in MODELS.items()}
DEFAULT_COUNCILORS = ",".join(
    f"{provider}:{model.id}"
    for provider, models in MODELS.items()
    for model in models
    if model.default_seat
)
