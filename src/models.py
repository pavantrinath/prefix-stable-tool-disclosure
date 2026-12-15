from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for an evaluated open-weight LLM family."""

    alias: str
    model_id: str
    family: str
    display_name: str
    supports_system_role: bool
    max_model_len: int
    block_size: int = 16
    gated: bool = False
    ungated_mirror: str | None = None
    notes: str = ""


MODEL_REGISTRY: dict[str, ModelConfig] = {
    "qwen2.5-7b": ModelConfig(
        alias="qwen2.5-7b",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        family="qwen2.5",
        display_name="Qwen2.5-7B-Instruct",
        supports_system_role=True,
        max_model_len=32768,
        gated=False,
        notes="Primary 7B open model with native system role and 32K context.",
    ),
    "llama3.1-8b": ModelConfig(
        alias="llama3.1-8b",
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        family="llama3.1",
        display_name="Llama-3.1-8B-Instruct",
        supports_system_role=True,
        max_model_len=32768,
        gated=True,
        ungated_mirror="unsloth/Meta-Llama-3.1-8B-Instruct",
        notes="Second model family (Meta Llama 3.1 8B); 128K native context capped to 32K on single A100/L4.",
    ),
    "llama3.1-8b-ungated": ModelConfig(
        alias="llama3.1-8b-ungated",
        model_id="unsloth/Meta-Llama-3.1-8B-Instruct",
        family="llama3.1",
        display_name="Llama-3.1-8B-Instruct",
        supports_system_role=True,
        max_model_len=32768,
        gated=False,
        notes="Ungated mirror of Meta-Llama-3.1-8B-Instruct (identical weights & tokenizer).",
    ),
    "gemma2-9b": ModelConfig(
        alias="gemma2-9b",
        model_id="google/gemma-2-9b-it",
        family="gemma2",
        display_name="Gemma-2-9B-IT",
        supports_system_role=False,
        max_model_len=8192,
        gated=True,
        ungated_mirror="unsloth/gemma-2-9b-it",
        notes="Gemma 2 family (no native system role; folded into initial user prefix, 8K context).",
    ),
    "gemma2-9b-ungated": ModelConfig(
        alias="gemma2-9b-ungated",
        model_id="unsloth/gemma-2-9b-it",
        family="gemma2",
        display_name="Gemma-2-9B-IT",
        supports_system_role=False,
        max_model_len=8192,
        gated=False,
        notes="Ungated mirror of google/gemma-2-9b-it.",
    ),
    "gemma3-4b": ModelConfig(
        alias="gemma3-4b",
        model_id="google/gemma-3-4b-it",
        family="gemma3",
        display_name="Gemma-3-4B-IT",
        supports_system_role=True,
        max_model_len=32768,
        gated=True,
        ungated_mirror="unsloth/gemma-3-4b-it",
        notes="Gemma 3 family with native system role and 128K context (capped to 32K for parity).",
    ),
    "gemma3-4b-ungated": ModelConfig(
        alias="gemma3-4b-ungated",
        model_id="unsloth/gemma-3-4b-it",
        family="gemma3",
        display_name="Gemma-3-4B-IT",
        supports_system_role=True,
        max_model_len=32768,
        gated=False,
        notes="Ungated mirror of google/gemma-3-4b-it.",
    ),
}


def resolve_model_config(name_or_alias: str) -> ModelConfig:
    """Resolve a registry alias or arbitrary HuggingFace repo ID into a `ModelConfig`."""
    key = name_or_alias.strip()
    if key in MODEL_REGISTRY:
        return MODEL_REGISTRY[key]
    for cfg in MODEL_REGISTRY.values():
        if cfg.model_id == key:
            return cfg

    lower = key.lower()
    if "qwen" in lower:
        family = "qwen2.5"
        supports_sys = True
        max_len = 32768
    elif "llama" in lower:
        family = "llama3.1"
        supports_sys = True
        max_len = 32768
    elif "gemma-2" in lower or "gemma2" in lower:
        family = "gemma2"
        supports_sys = False
        max_len = 8192
    elif "gemma-3" in lower or "gemma3" in lower:
        family = "gemma3"
        supports_sys = True
        max_len = 32768
    elif "mistral" in lower:
        family = "mistral"
        supports_sys = True
        max_len = 32768
    else:
        family = "custom"
        supports_sys = True
        max_len = 16384

    short = key.split("/")[-1]
    return ModelConfig(
        alias=short.lower(),
        model_id=key,
        family=family,
        display_name=short,
        supports_system_role=supports_sys,
        max_model_len=max_len,
    )


def detect_supports_system_role(tokenizer: Any, fallback: bool = True) -> bool:
    """Empirically test whether a HuggingFace tokenizer's chat template supports `role='system'`."""
    if not hasattr(tokenizer, "apply_chat_template") or getattr(tokenizer, "chat_template", None) is None:
        return fallback
    try:
        rendered = tokenizer.apply_chat_template(
            [{"role": "system", "content": "SYS_PROBE"}, {"role": "user", "content": "USER_PROBE"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return isinstance(rendered, str) and "SYS_PROBE" in rendered
    except Exception:
        return False
