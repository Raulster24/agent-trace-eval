"""Model registry: models.yaml is the only source of model configuration.

Agent code never hardcodes a provider or model ID. Any OpenAI-compatible
endpoint is supported through base_url.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).parent.parent
MODELS_FILE = REPO_ROOT / "models.yaml"


def load_registry() -> dict:
    with open(MODELS_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)["models"]


def model_config(key: str) -> dict:
    registry = load_registry()
    if key not in registry:
        raise KeyError(f"model {key!r} not in models.yaml; have {sorted(registry)}")
    return registry[key]


def make_chat_model(key: str):
    """Build a LangChain chat model from a models.yaml entry."""
    cfg = model_config(key)
    provider = cfg["provider"]
    model_id = cfg["model_id"]
    api_key_env = cfg.get("api_key_env")
    if api_key_env and not os.environ.get(api_key_env):
        raise RuntimeError(f"{api_key_env} is not set (required for model {key!r})")
    extra = dict(cfg.get("extra_params") or {})

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        # Some environments set ANTHROPIC_BASE_URL for unrelated tooling;
        # only models.yaml decides the endpoint here.
        if not cfg.get("base_url"):
            os.environ.pop("ANTHROPIC_BASE_URL", None)
        else:
            extra["base_url"] = cfg["base_url"]
        # Current models reject explicit temperature (400); none is sent.
        # Top-level automatic prompt caching (verified live: second call reads
        # the full prefix from cache).
        return ChatAnthropic(
            model=model_id, max_tokens=2048,
            model_kwargs={"cache_control": {"type": "ephemeral"}}, **extra,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        kwargs: dict = dict(extra)
        if cfg.get("base_url"):
            kwargs["base_url"] = cfg["base_url"]
        return ChatOpenAI(model=model_id, **kwargs)
    raise ValueError(f"unknown provider {provider!r} for model {key!r}")


def cost_usd(key: str, usage: dict) -> float:
    """Measured cost from a usage dict and the registry's per-MTok prices.

    usage: {"input_tokens", "output_tokens", "cached_input_tokens" (reads),
            "cache_write_tokens"}; cache writes bill at their own rate
    (1.25x input on both providers).
    """
    p = model_config(key)["price_per_mtok"]
    reads = usage.get("cached_input_tokens", 0)
    writes = usage.get("cache_write_tokens", 0)
    uncached = max(usage.get("input_tokens", 0) - reads - writes, 0)
    write_price = p.get("cache_write_5m", p.get("cache_write", p["input"] * 1.25))
    return (
        uncached * p["input"]
        + reads * p.get("cached_input", p["input"])
        + writes * write_price
        + usage.get("output_tokens", 0) * p["output"]
    ) / 1_000_000
