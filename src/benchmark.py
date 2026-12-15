from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ToolSpec:
    name: str
    category: str
    summary: str
    schema: dict[str, Any]


@dataclass(frozen=True)
class MultiTurnTask:
    task_id: str
    turns: list[dict[str, Any]]  # Each turn: {"user": str, "gold_tool": str, "gold_args": dict[str, Any]}


_CATEGORIES = [
    "finance",
    "calendar",
    "github",
    "slack",
    "database",
    "cloud",
    "analytics",
    "crm",
    "docs",
    "payments",
]


def build_synthetic_catalog(num_tools: int, seed: int = 42) -> list[ToolSpec]:
    """Build a deterministic MCP-style tool catalog of size `num_tools`."""
    rng = random.Random(seed)
    tools: list[ToolSpec] = []
    for i in range(num_tools):
        cat = _CATEGORIES[i % len(_CATEGORIES)]
        name = f"{cat}_action_{i:04d}"
        summary = f"Perform {cat} operation #{i} with structured parameters."
        # Realistic JSON schema size (~120-180 tokens per tool when serialized)
        extra_props = {
            f"opt_flag_{j}": {
                "type": "string",
                "description": f"Optional configuration parameter {j} for {name} in {cat} domain.",
            }
            for j in range(rng.randint(3, 6))
        }
        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": f"{summary} Supports pagination, audit logging, and strict schema validation.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target_id": {"type": "string", "description": f"Primary identifier for {cat} resource."},
                        "mode": {"type": "string", "enum": ["read", "write", "verify"]},
                        **extra_props,
                    },
                    "required": ["target_id", "mode"],
                },
            },
        }
        tools.append(ToolSpec(name=name, category=cat, summary=summary, schema=schema))
    return tools


def build_synthetic_tasks(catalog: list[ToolSpec], num_tasks: int = 20, turns_per_task: int = 3, seed: int = 42) -> list[MultiTurnTask]:
    """Generate deterministic multi-turn tasks requiring different tools across turns."""
    rng = random.Random(seed + 1)
    tasks: list[MultiTurnTask] = []
    for t_idx in range(num_tasks):
        chosen = rng.sample(catalog, k=min(turns_per_task, len(catalog)))
        turns = []
        for step, tool in enumerate(chosen, start=1):
            target_id = f"{tool.category}_{t_idx}_{step}"
            mode = "read" if step < len(chosen) else "verify"
            turns.append(
                {
                    "user": (
                        f"Step {step}: Use the appropriate {tool.category} tool (`{tool.name}`) "
                        f"on target_id='{target_id}' with mode='{mode}'. Return ONLY JSON: "
                        '{"tool": "<name>", "arguments": {"target_id": "...", "mode": "..."}}.'
                    ),
                    "gold_tool": tool.name,
                    "gold_args": {"target_id": target_id, "mode": mode},
                }
            )
        tasks.append(MultiTurnTask(task_id=f"task_{t_idx:04d}", turns=turns))
    return tasks


def load_mcptoolbench_or_synthetic(
    catalog_size: int,
    num_tasks: int = 20,
    turns_per_task: int = 3,
    jsonl_path: str | Path | None = None,
    seed: int = 42,
) -> tuple[list[ToolSpec], list[MultiTurnTask]]:
    """Load tasks from a local MCPToolBench++ JSONL file if provided, else use the synthetic benchmark."""
    if jsonl_path is not None and Path(jsonl_path).is_file():
        tools_by_name: dict[str, ToolSpec] = {}
        tasks: list[MultiTurnTask] = []
        with Path(jsonl_path).open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if len(tasks) >= num_tasks:
                    break
                row = json.loads(line)
                for raw_tool in row.get("tools", []):
                    fn = raw_tool.get("function", raw_tool)
                    name = fn["name"]
                    if name not in tools_by_name:
                        tools_by_name[name] = ToolSpec(
                            name=name,
                            category=row.get("category", "mcp"),
                            summary=fn.get("description", "")[:120],
                            schema=raw_tool,
                        )
                turns = row.get("turns") or [
                    {
                        "user": row["query"],
                        "gold_tool": row["gold_tool"],
                        "gold_args": row.get("gold_args", {}),
                    }
                ]
                tasks.append(MultiTurnTask(task_id=row.get("id", f"mcp_{idx}"), turns=turns))
        catalog = list(tools_by_name.values())
        if len(catalog) < catalog_size:
            catalog.extend(build_synthetic_catalog(catalog_size - len(catalog), seed=seed))
        return catalog[:catalog_size], tasks

    catalog = build_synthetic_catalog(catalog_size, seed=seed)
    tasks = build_synthetic_tasks(catalog, num_tasks=num_tasks, turns_per_task=turns_per_task, seed=seed)
    return catalog, tasks
