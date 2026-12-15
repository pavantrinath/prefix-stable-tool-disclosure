from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal

from benchmark import ToolSpec

StrategyName = Literal["frontload", "per_turn_replace", "system_mutate", "prefix_stable"]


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


def block_aligned_prefix_len(prev_tokens: list[int], curr_tokens: list[int], block_size: int = 16) -> int:
    """Return KV-cache hits aligned to PagedAttention block granularity (vLLM default: 16 tokens)."""
    exact = shared_prefix_len(prev_tokens, curr_tokens)
    if block_size <= 1:
        return exact
    return (exact // block_size) * block_size


@dataclass
class ConversationBuilder:
    """Constructs multi-turn chat messages under each of four tool-disclosure strategies:

    1. `frontload`: All N full JSON schemas in the system prompt upfront (immutable after turn 1,
       but huge cold-start prefill, high KV VRAM footprint, and context-window overflow).
    2. `per_turn_replace`: Stateless per-turn top-k gating (RAG-MCP / per-turn replacement):
       system prompt carries compact catalog + ONLY the current turn's top-k schemas, evicting
       prior turns' schemas. Minimizes gross prompt size, but mutates the system prompt on almost
       every turn, invalidating the KV cache across all accumulated history.
    3. `system_mutate`: Standard cumulative progressive disclosure: compact catalog + union of
       all disclosed schemas so far in the system prompt. Invalidates KV cache whenever a new
       tool is discovered mid-trajectory.
    4. `prefix_stable` (Ours): Append-only progressive disclosure: strictly immutable system
       prompt (or folded turn-0 prefix for Gemma-2); newly disclosed schemas are appended inline
       before the current user turn, achieving 0 mid-trajectory KV invalidations.
    """

    strategy: StrategyName
    catalog: list[ToolSpec]
    supports_system_role: bool = True
    _catalog_by_name: dict[str, ToolSpec] = field(init=False)
    _disclosed: list[str] = field(default_factory=list, init=False)
    _disclosed_turn: dict[str, int] = field(default_factory=dict, init=False)
    _active_turn_tools: list[str] = field(default_factory=list, init=False)
    _turn_counter: int = field(default=0, init=False)
    _history: list[dict[str, str]] = field(default_factory=list, init=False)
    _pending_tool_output: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._catalog_by_name = {t.name: t for t in self.catalog}
        self._base_instruction = (
            "You are a precise MCP tool-calling assistant. "
            "For each user turn, select the single best tool from the available catalog and reply with ONLY valid JSON: "
            '{"tool": "<tool_name>", "arguments": {...}}. '
            "Use exact parameter names and value types from the disclosed tool schemas."
        )

    def _build_system_prompt(self) -> str:
        if self.strategy == "frontload":
            return f"{self._base_instruction}\n\nAvailable tools (full schemas):\n{_format_full_schemas(self.catalog)}"

        compact = _format_compact_catalog(self.catalog)
        if self.strategy == "per_turn_replace":
            active_tools = [self._catalog_by_name[n] for n in self._active_turn_tools if n in self._catalog_by_name]
            extra = f"\n\nActive turn tool schemas:\n{_format_full_schemas(active_tools)}" if active_tools else ""
            return f"{self._base_instruction}\n\nTool catalog (summaries):\n{compact}{extra}"

        if self.strategy == "system_mutate":
            disclosed_tools = [self._catalog_by_name[n] for n in self._disclosed]
            extra = (
                f"\n\nLoaded tool schemas:\n{_format_full_schemas(disclosed_tools)}" if disclosed_tools else ""
            )
            return f"{self._base_instruction}\n\nTool catalog (summaries):\n{compact}{extra}"

        # prefix_stable: system prompt is strictly immutable across all turns!
        return f"{self._base_instruction}\n\nTool catalog (summaries):\n{compact}"

    def schema_age_turns(self, tool_name: str) -> int | None:
        """Return how many turns ago `tool_name` was first disclosed (0 if this turn, None if never)."""
        if tool_name not in self._disclosed_turn:
            return None
        return self._turn_counter - self._disclosed_turn[tool_name]

    def prepare_turn(
        self,
        user_text: str,
        newly_retrieved_tools: list[str],
    ) -> list[dict[str, str]]:
        """Update state with newly disclosed tools for this turn and return full chat messages."""
        self._turn_counter += 1
        valid_retrieved = [n for n in newly_retrieved_tools if n in self._catalog_by_name]
        self._active_turn_tools = valid_retrieved

        fresh_names = [n for n in valid_retrieved if n not in self._disclosed]
        for n in fresh_names:
            self._disclosed.append(n)
            self._disclosed_turn[n] = self._turn_counter

        parts: list[str] = []
        if self._pending_tool_output:
            parts.append(self._pending_tool_output)
            self._pending_tool_output = None

        if self.strategy == "prefix_stable" and fresh_names:
            fresh_specs = [self._catalog_by_name[n] for n in fresh_names]
            parts.append(
                f"<disclosed_tool_schemas>\n{_format_full_schemas(fresh_specs)}\n</disclosed_tool_schemas>"
            )

        parts.append(user_text)
        self._history.append({"role": "user", "content": "\n\n".join(parts)})

        system_prompt = self._build_system_prompt()
        if self.supports_system_role:
            return [{"role": "system", "content": system_prompt}, *self._history]

        # Models without native `system` role (e.g., Gemma-2): fold the system prefix into turn 0.
        folded = [dict(msg) for msg in self._history]
        folded[0]["content"] = f"{system_prompt}\n\n---\n\n{folded[0]['content']}"
        return folded

    def count_newly_disclosed(self, newly_retrieved_tools: list[str]) -> int:
        """Return how many retrieved tools are not yet disclosed (without mutating state)."""
        return sum(1 for n in newly_retrieved_tools if n in self._catalog_by_name and n not in self._disclosed)

    def record_assistant_reply(self, assistant_text: str, tool_name: str | None = None, tool_output: str = "") -> None:
        """Record the assistant's tool call and optionally queue the tool execution result for the next turn."""
        self._history.append({"role": "assistant", "content": assistant_text})
        if tool_output:
            tag_attr = f' tool="{tool_name}"' if tool_name else ""
            self._pending_tool_output = f"<tool_response{tag_attr}>\n{tool_output}\n</tool_response>"
        else:
            self._pending_tool_output = None
