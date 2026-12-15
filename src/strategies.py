from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal

from benchmark import ToolSpec

StrategyName = Literal["frontload", "system_mutate", "prefix_stable"]


def _format_compact_catalog(catalog: list[ToolSpec]) -> str:
    lines = [f"- {t.name}: {t.summary}" for t in catalog]
    return "\n".join(lines)


def _format_full_schemas(tools: list[ToolSpec]) -> str:
    return json.dumps([t.schema for t in tools], separators=(",", ":"))


def shared_prefix_len(prev_tokens: list[int], curr_tokens: list[int]) -> int:
    """Return the exact number of matching leading token IDs (KV prefix cache hits)."""
    limit = min(len(prev_tokens), len(curr_tokens))
    matched = 0
    while matched < limit and prev_tokens[matched] == curr_tokens[matched]:
        matched += 1
    return matched


@dataclass
class ConversationBuilder:
    """Constructs multi-turn chat messages under each tool disclosure strategy."""

    strategy: StrategyName
    catalog: list[ToolSpec]
    _catalog_by_name: dict[str, ToolSpec] = field(init=False)
    _disclosed: list[str] = field(default_factory=list, init=False)
    _history: list[dict[str, str]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._catalog_by_name = {t.name: t for t in self.catalog}
        self._base_instruction = (
            "You are a precise tool-calling assistant. "
            "For each user turn, select the correct tool and reply with ONLY valid JSON: "
            '{"tool": "<tool_name>", "arguments": {...}}.'
        )

    def _build_system_prompt(self) -> str:
        if self.strategy == "frontload":
            return f"{self._base_instruction}\n\nAvailable tools (full schemas):\n{_format_full_schemas(self.catalog)}"

        compact = _format_compact_catalog(self.catalog)
        if self.strategy == "system_mutate":
            disclosed_tools = [self._catalog_by_name[n] for n in self._disclosed]
            extra = (
                f"\n\nLoaded tool schemas:\n{_format_full_schemas(disclosed_tools)}" if disclosed_tools else ""
            )
            return f"{self._base_instruction}\n\nTool catalog (summaries):\n{compact}{extra}"

        # prefix_stable: system prompt is strictly immutable across all turns!
        return f"{self._base_instruction}\n\nTool catalog (summaries):\n{compact}"

    def prepare_turn(self, user_text: str, newly_retrieved_tools: list[str]) -> list[dict[str, str]]:
        """Update state with newly disclosed tools for this turn and return full chat messages."""
        fresh_names = [n for n in newly_retrieved_tools if n in self._catalog_by_name and n not in self._disclosed]
        self._disclosed.extend(fresh_names)

        if self.strategy == "prefix_stable" and fresh_names:
            fresh_specs = [self._catalog_by_name[n] for n in fresh_names]
            schema_block = f"<disclosed_tool_schemas>\n{_format_full_schemas(fresh_specs)}\n</disclosed_tool_schemas>\n\n"
            self._history.append({"role": "user", "content": f"{schema_block}{user_text}"})
        else:
            self._history.append({"role": "user", "content": user_text})

        return [{"role": "system", "content": self._build_system_prompt()}, *self._history]

    def record_assistant_reply(self, assistant_text: str) -> None:
        self._history.append({"role": "assistant", "content": assistant_text})
