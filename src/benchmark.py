from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

RetrieverMode = Literal["oracle", "bm25"]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    category: str
    summary: str
    schema: dict[str, Any]
    mcp_server: str = ""
    is_real: bool = False


@dataclass(frozen=True)
class MultiTurnTask:
    task_id: str
    turns: list[dict[str, Any]]  # Each turn: user, gold_tool, gold_args, similar_tools, category, tool_output
    source: str = "synthetic"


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


def _make_summary(description: str, max_chars: int = 120) -> str:
    clean = " ".join(description.split())
    if not clean:
        return "Execute MCP tool operation."
    first_sentence = clean.split(". ")[0]
    if len(first_sentence) <= max_chars:
        return first_sentence
    return clean[: max_chars - 3].rstrip() + "..."


def _normalize_tool_schema(raw_tool: dict[str, Any], name: str, description: str) -> dict[str, Any]:
    """Normalize MCP `input_schema` or OpenAI `function` tool definitions to a consistent compact schema."""
    if "function" in raw_tool and isinstance(raw_tool["function"], dict):
        fn = raw_tool["function"]
        params = fn.get("parameters") or fn.get("input_schema") or {"type": "object", "properties": {}}
        return {
            "type": "function",
            "function": {
                "name": fn.get("name", name),
                "description": (fn.get("description") or description).strip(),
                "parameters": params,
            },
        }
    params = raw_tool.get("input_schema") or raw_tool.get("parameters") or {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description.strip(),
            "parameters": params,
        },
    }


def generate_realistic_tool_output(
    *,
    tool_name: str,
    category: str,
    gold_args: dict[str, Any],
    query: str,
    target_tokens: int = 400,
    seed: int = 0,
) -> str:
    """Generate a deterministic, domain-authentic MCP tool response calibrated to `target_tokens`.

    Real MCP servers (Playwright, Filesystem, Tavily/Google Search, Maps, Finance, PayPal)
    typically return 250-800 tokens of structured JSON/text per call. Including these realistic
    tool outputs in multi-turn histories is critical to measure true KV-cache invalidation under
    system-prompt mutation across 8-12 turns.
    """
    if target_tokens <= 0:
        return ""

    rng = random.Random(seed)
    target_chars = max(120, int(target_tokens * 3.8))
    cat = category.lower()

    if cat == "browser":
        url = str(gold_args.get("url") or "https://app.example.org/workspace/dashboard")
        nodes = []
        idx = 1
        while True:
            nodes.append(
                {
                    "node_id": f"dom_{idx:03d}",
                    "role": rng.choice(["button", "link", "textbox", "heading", "listitem", "region"]),
                    "name": f"Interactive element {idx} for {tool_name}",
                    "selector": f"#panel-{idx} > .action-item[data-idx='{idx}']",
                    "visible": True,
                    "bounds": {"x": 40 + (idx * 17) % 900, "y": 80 + idx * 28, "w": 220, "h": 34},
                }
            )
            payload: dict[str, Any] = {
                "status": "ok",
                "tool": tool_name,
                "url": url,
                "title": "Workspace Portal - Interactive DOM Snapshot",
                "viewport": {"width": 1280, "height": 720},
                "accessibility_tree": nodes,
                "console_warnings": [f"hydration completed in {18 + idx}ms"],
            }
            rendered = json.dumps(payload, separators=(",", ":"))
            if len(rendered) >= target_chars or idx >= 30:
                return rendered
            idx += 1

    if cat in {"filesystem", "file_system"}:
        path = str(gold_args.get("path") or (gold_args.get("paths") or ["./test_project_root/src/main.py"])[0])
        lines = []
        idx = 1
        while True:
            lines.append(
                f"{idx:03d}: def handle_step_{idx}(ctx, payload): return validate_record(ctx, '{path}', idx={idx})"
            )
            payload = {
                "status": "ok",
                "tool": tool_name,
                "path": path,
                "encoding": "utf-8",
                "size_bytes": 1024 + idx * 96,
                "modified_utc": "2026-11-18T14:22:09Z",
                "excerpt_lines": lines,
            }
            rendered = json.dumps(payload, separators=(",", ":"))
            if len(rendered) >= target_chars or idx >= 35:
                return rendered
            idx += 1

    if cat == "search":
        q = str(gold_args.get("query") or query[:80])
        results = []
        idx = 1
        while True:
            results.append(
                {
                    "rank": idx,
                    "title": f"Analysis Report #{idx}: {q[:48]}",
                    "url": f"https://research.example.com/articles/{idx}/{tool_name.replace('-', '_')}",
                    "published": f"2026-11-{10 + (idx % 18):02d}",
                    "score": round(0.96 - idx * 0.03, 3),
                    "snippet": (
                        f"Comprehensive summary for '{q[:50]}' covering quarterly benchmarks, "
                        f"verified primary sources, and comparative metrics across sector cohort #{idx}."
                    ),
                }
            )
            payload = {
                "status": "ok",
                "tool": tool_name,
                "query": q,
                "total_estimated": 12840,
                "results": results,
            }
            rendered = json.dumps(payload, separators=(",", ":"))
            if len(rendered) >= target_chars or idx >= 20:
                return rendered
            idx += 1

    if cat == "map":
        lat = gold_args.get("latitude", 48.8566)
        lon = gold_args.get("longitude", 2.3522)
        pois = []
        idx = 1
        while True:
            pois.append(
                {
                    "place_id": f"poi_{idx:04d}",
                    "name": f"Civic Landmark Station #{idx}",
                    "category": rng.choice(["transit", "restaurant", "museum", "hotel", "pharmacy"]),
                    "distance_m": 120 + idx * 85,
                    "rating": round(4.0 + (idx % 9) * 0.1, 1),
                    "address": f"{10 + idx * 4} Rue de Rivoli, District {1 + (idx % 8)}, Metro Zone A",
                }
            )
            payload = {
                "status": "ok",
                "tool": tool_name,
                "coordinates": {"lat": lat, "lng": lon},
                "formatted_address": "14 Avenue des Champs, Central Administrative District, 75008",
                "nearby_places": pois,
            }
            rendered = json.dumps(payload, separators=(",", ":"))
            if len(rendered) >= target_chars or idx >= 25:
                return rendered
            idx += 1

    if cat == "finance":
        symbols = gold_args.get("symbol_list") or ["AAPL"]
        sym = symbols[0] if isinstance(symbols, list) and symbols else str(symbols)
        market = str(gold_args.get("market") or "US")
        bars = []
        idx = 1
        base = round(140.0 + rng.random() * 120.0, 2)
        while True:
            close = round(base + rng.uniform(-4.5, 4.5), 2)
            bars.append(
                {
                    "date": f"2026-11-{1 + (idx % 27):02d}",
                    "open": round(close - 0.8, 2),
                    "high": round(close + 1.4, 2),
                    "low": round(close - 1.9, 2),
                    "close": close,
                    "volume": 18500000 + idx * 412300,
                }
            )
            payload = {
                "status": "ok",
                "tool": tool_name,
                "symbol": sym,
                "market": market,
                "currency": "USD" if market == "US" else "GBP",
                "current_price": close,
                "market_cap_usd_b": round(base * 8.4, 2),
                "pe_ratio": 28.4,
                "historical_ohlcv": bars,
            }
            rendered = json.dumps(payload, separators=(",", ":"))
            if len(rendered) >= target_chars or idx >= 25:
                return rendered
            idx += 1

    if cat == "pay":
        events = []
        idx = 1
        while True:
            events.append(
                {
                    "event_id": f"WH-2026-{idx:05d}",
                    "state": rng.choice(["CREATED", "VALIDATED", "SENT", "SETTLED"]),
                    "timestamp": f"2026-11-18T10:{10 + idx:02d}:00Z",
                    "note": f"Ledger check #{idx} passed compliance and tax verification for {tool_name}.",
                }
            )
            payload = {
                "status": "ok",
                "tool": tool_name,
                "resource_id": f"PAY-{rng.randint(100000, 999999)}",
                "request_echo": gold_args,
                "currency": "USD",
                "audit_events": events,
            }
            rendered = json.dumps(payload, separators=(",", ":"))
            if len(rendered) >= target_chars or idx >= 25:
                return rendered
            idx += 1

    # Generic structured MCP tool output (covers synthetic categories as well)
    records = []
    idx = 1
    while True:
        records.append(
            {
                "record_id": f"{cat}_rec_{idx:04d}",
                "status": "active",
                "owner": f"svc-{cat}-{idx % 5}",
                "summary": f"Execution artifact #{idx} returned by {tool_name} for arguments {json.dumps(gold_args)}.",
                "latency_ms": 14 + idx * 3,
            }
        )
        payload = {
            "status": "ok",
            "tool": tool_name,
            "category": cat,
            "arguments": gold_args,
            "records": records,
            "has_more": False,
        }
        rendered = json.dumps(payload, separators=(",", ":"))
        if len(rendered) >= target_chars or idx >= 25:
            return rendered
        idx += 1


def build_synthetic_catalog(num_tools: int, seed: int = 42, start_index: int = 0) -> list[ToolSpec]:
    """Build a deterministic MCP-style tool catalog of size `num_tools`."""
    rng = random.Random(seed)
    tools: list[ToolSpec] = []
    for offset in range(num_tools):
        i = start_index + offset
        cat = _CATEGORIES[i % len(_CATEGORIES)]
        name = f"{cat}_action_{i:04d}"
        summary = f"Perform {cat} operation #{i} with structured parameters."
        # Realistic JSON schema size (~140-220 tokens per tool when serialized, matching real MCP tools)
        extra_props = {
            f"opt_flag_{j}": {
                "type": "string",
                "description": f"Optional configuration parameter {j} for {name} in {cat} domain.",
            }
            for j in range(rng.randint(4, 7))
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
        tools.append(
            ToolSpec(
                name=name,
                category=cat,
                summary=summary,
                schema=schema,
                mcp_server=f"{cat}-mcp-server",
                is_real=False,
            )
        )
    return tools


def build_synthetic_tasks(
    catalog: list[ToolSpec],
    num_tasks: int = 20,
    turns_per_task: int = 10,
    min_turns: int | None = None,
    max_turns: int | None = None,
    tool_output_tokens: int = 400,
    seed: int = 42,
) -> list[MultiTurnTask]:
    """Generate deterministic multi-turn tasks with realistic tool output histories."""
    rng = random.Random(seed + 1)
    lo = min_turns if min_turns is not None else turns_per_task
    hi = max_turns if max_turns is not None else turns_per_task
    tasks: list[MultiTurnTask] = []
    for t_idx in range(num_tasks):
        n_turns = rng.randint(lo, hi)
        if len(catalog) >= n_turns:
            chosen = rng.sample(catalog, k=n_turns)
        else:
            chosen = [rng.choice(catalog) for _ in range(n_turns)]
        turns = []
        for step, tool in enumerate(chosen, start=1):
            target_id = f"{tool.category}_{t_idx}_{step}"
            mode = "read" if step < len(chosen) else "verify"
            gold_args = {"target_id": target_id, "mode": mode}
            user_text = (
                f"Step {step}: Use the appropriate {tool.category} tool (`{tool.name}`) "
                f"on target_id='{target_id}' with mode='{mode}'. Return ONLY JSON: "
                '{"tool": "<name>", "arguments": {"target_id": "...", "mode": "..."}}.'
            )
            tool_out = generate_realistic_tool_output(
                tool_name=tool.name,
                category=tool.category,
                gold_args=gold_args,
                query=user_text,
                target_tokens=tool_output_tokens,
                seed=seed * 10000 + t_idx * 100 + step,
            )
            turns.append(
                {
                    "user": user_text,
                    "gold_tool": tool.name,
                    "gold_args": gold_args,
                    "similar_tools": [],
                    "category": tool.category,
                    "tool_output": tool_out,
                    "source_uuid": f"synthetic_{t_idx}_{step}",
                }
            )
        tasks.append(MultiTurnTask(task_id=f"task_{t_idx:04d}", turns=turns, source="synthetic"))
    return tasks


def _read_records_from_path(path: Path) -> list[dict[str, Any]]:
    """Read MCPToolBench++ records from a .jsonl file, a .json array file, or a directory."""
    if path.is_dir():
        records: list[dict[str, Any]] = []
        for child in sorted(path.rglob("*")):
            if child.suffix in {".jsonl", ".json"} and "_demo" not in child.name and "forqwen" not in child.name:
                if "tools.jsonl" in child.name:
                    continue
                records.extend(_read_records_from_path(child))
        return records

    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix == ".json" or text.startswith("["):
        try:
            obj = json.loads(text)
            if isinstance(obj, list):
                return [r for r in obj if isinstance(r, dict)]
            if isinstance(obj, dict):
                return [obj]
        except json.JSONDecodeError:
            pass
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _extract_similar_tool_names(raw_similar: Any) -> list[str]:
    names: list[str] = []
    if not isinstance(raw_similar, list):
        return names
    for item in raw_similar:
        if isinstance(item, dict) and item.get("name"):
            names.append(str(item["name"]))
        elif isinstance(item, str) and item:
            names.append(item)
    return names


def _parse_single_turn_record(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    """Parse one MCPToolBench++ task record into a normalized single-turn spec."""
    # Format A: official MCPToolBench++ (`query` + `function_call_label`)
    fcl = row.get("function_call_label")
    if isinstance(fcl, list) and fcl:
        first = fcl[0]
        if isinstance(first, dict) and first.get("name"):
            gold_tool = str(first["name"])
            gold_args = first.get("input") if isinstance(first.get("input"), dict) else {}
            similar = _extract_similar_tool_names(first.get("similar_tools"))
            return {
                "user": str(row.get("query", "")).strip(),
                "gold_tool": gold_tool,
                "gold_args": gold_args,
                "similar_tools": similar,
                "category": str(row.get("category") or first.get("mcp_server") or "mcp"),
                "source_uuid": str(row.get("uuid") or row.get("id") or f"mcp_{idx}"),
            }

    # Format B: simplified flat JSONL (`query` + `gold_tool` + `gold_args`)
    if "query" in row and "gold_tool" in row:
        return {
            "user": str(row["query"]).strip(),
            "gold_tool": str(row["gold_tool"]),
            "gold_args": row.get("gold_args") if isinstance(row.get("gold_args"), dict) else {},
            "similar_tools": _extract_similar_tool_names(row.get("similar_tools")),
            "category": str(row.get("category", "mcp")),
            "source_uuid": str(row.get("id") or row.get("uuid") or f"mcp_{idx}"),
        }
    return None


def load_mcptoolbench_or_synthetic(
    catalog_size: int,
    num_tasks: int = 20,
    turns_per_task: int = 10,
    min_turns: int | None = None,
    max_turns: int | None = None,
    tool_output_tokens: int = 400,
    jsonl_path: str | Path | None = None,
    tools_jsonl_path: str | Path | None = None,
    extra_tools_jsonl_path: str | Path | None = None,
    reuse_prob: float = 0.20,
    seed: int = 42,
) -> tuple[list[ToolSpec], list[MultiTurnTask]]:
    """Load real MCPToolBench++ JSONL/JSON data (composing realistic 8-12 turn workflows) or synthetic fallback.

    Supports:
      1. Canonical paired JSONL (`mcptoolbenchpp_tasks.jsonl` + sibling `mcptoolbenchpp_tools.jsonl`).
      2. Real large-scale MCP distractor schemas (`mcpflow_real_tools.jsonl` from wwh0411/MCP-Flow)
         so N=300..1000 catalogs remain 100% real MCP schemas with zero synthetic padding.
      3. Raw MCPToolBench++ `.jsonl` or `.json` files with embedded `tools` and `function_call_label`.
      4. Pre-authored multi-turn JSONL rows containing a `turns` list.
    """
    if jsonl_path is not None and Path(jsonl_path).exists():
        path = Path(jsonl_path)
        base_dir = path.parent if path.is_file() else path
        tools_by_name: dict[str, ToolSpec] = {}

        # Load companion primary MCPToolBench++ tools JSONL
        candidate_tools_paths: list[Path] = []
        if tools_jsonl_path is not None:
            candidate_tools_paths.append(Path(tools_jsonl_path))
        else:
            sibling = base_dir / "mcptoolbenchpp_tools.jsonl"
            if sibling.is_file():
                candidate_tools_paths.append(sibling)

        for tpath in candidate_tools_paths:
            if tpath.is_file():
                for t_row in _read_records_from_path(tpath):
                    name = t_row.get("name") or (t_row.get("function") or {}).get("name")
                    if not isinstance(name, str) or not name or name in tools_by_name:
                        continue
                    desc = str(t_row.get("description") or (t_row.get("function") or {}).get("description") or "")
                    tools_by_name[name] = ToolSpec(
                        name=name,
                        category=str(t_row.get("category", "mcp")),
                        summary=_make_summary(desc),
                        schema=_normalize_tool_schema(t_row, name, desc),
                        mcp_server=str(t_row.get("mcp_server", "")),
                        is_real=True,
                    )

        # Load real MCP-Flow distractor pool if present (for 100% real MCP scaling up to N=1000+)
        extra_real_tools: list[ToolSpec] = []
        extra_path = Path(extra_tools_jsonl_path) if extra_tools_jsonl_path is not None else (base_dir / "mcpflow_real_tools.jsonl")
        if extra_path.is_file():
            seen_extra: set[str] = set(tools_by_name.keys())
            for t_row in _read_records_from_path(extra_path):
                name = t_row.get("name") or (t_row.get("function") or {}).get("name")
                if not isinstance(name, str) or not name or name in seen_extra:
                    continue
                seen_extra.add(name)
                desc = str(t_row.get("description") or (t_row.get("function") or {}).get("description") or "")
                extra_real_tools.append(
                    ToolSpec(
                        name=name,
                        category=str(t_row.get("category", "mcpflow")),
                        summary=_make_summary(desc),
                        schema=_normalize_tool_schema(t_row, name, desc),
                        mcp_server=str(t_row.get("mcp_server", "")),
                        is_real=True,
                    )
                )

        raw_rows = _read_records_from_path(path)
        precomposed_tasks: list[MultiTurnTask] = []
        single_turn_pool: list[dict[str, Any]] = []

        for idx, row in enumerate(raw_rows):
            for raw_tool in row.get("tools", []):
                if not isinstance(raw_tool, dict):
                    continue
                fn = raw_tool.get("function", raw_tool)
                name = fn.get("name")
                if not isinstance(name, str) or not name or name in tools_by_name:
                    continue
                desc = str(fn.get("description") or "")
                tools_by_name[name] = ToolSpec(
                    name=name,
                    category=str(row.get("category", "mcp")),
                    summary=_make_summary(desc),
                    schema=_normalize_tool_schema(raw_tool, name, desc),
                    mcp_server=str(row.get("category", "mcp")),
                    is_real=True,
                )

            if isinstance(row.get("turns"), list) and row["turns"]:
                norm_turns = []
                for step, t in enumerate(row["turns"], start=1):
                    g_tool = str(t["gold_tool"])
                    g_args = t.get("gold_args") if isinstance(t.get("gold_args"), dict) else {}
                    cat = str(t.get("category") or row.get("category") or "mcp")
                    u_text = str(t["user"])
                    t_out = t.get("tool_output")
                    if t_out is None:
                        t_out = generate_realistic_tool_output(
                            tool_name=g_tool,
                            category=cat,
                            gold_args=g_args,
                            query=u_text,
                            target_tokens=tool_output_tokens,
                            seed=seed * 10000 + idx * 100 + step,
                        )
                    norm_turns.append(
                        {
                            "user": u_text,
                            "gold_tool": g_tool,
                            "gold_args": g_args,
                            "similar_tools": _extract_similar_tool_names(t.get("similar_tools")),
                            "category": cat,
                            "tool_output": t_out,
                            "source_uuid": str(t.get("source_uuid") or f"{row.get('id', idx)}_{step}"),
                        }
                    )
                precomposed_tasks.append(
                    MultiTurnTask(task_id=str(row.get("id") or f"mcp_{idx:04d}"), turns=norm_turns, source="mcptoolbenchpp")
                )
            else:
                parsed = _parse_single_turn_record(row, idx)
                if parsed is not None and parsed["gold_tool"] in tools_by_name:
                    single_turn_pool.append(parsed)

        if precomposed_tasks:
            tasks = precomposed_tasks[:num_tasks]
        else:
            tasks = _compose_multiturn_tasks_from_pool(
                pool=single_turn_pool,
                tools_by_name=tools_by_name,
                num_tasks=num_tasks,
                turns_per_task=turns_per_task,
                min_turns=min_turns,
                max_turns=max_turns,
                tool_output_tokens=tool_output_tokens,
                reuse_prob=reuse_prob,
                catalog_size=catalog_size,
                seed=seed,
            )

        # Build catalog: required task gold tools -> remaining MCPToolBench++ tools -> real MCP-Flow tools -> synthetic fallback
        required_names: list[str] = []
        seen_req: set[str] = set()
        for task in tasks:
            for turn in task.turns:
                for cand in [turn["gold_tool"], *turn.get("similar_tools", [])]:
                    if cand in tools_by_name and cand not in seen_req:
                        seen_req.add(cand)
                        required_names.append(cand)

        real_catalog: list[ToolSpec] = [tools_by_name[n] for n in required_names]
        for name, spec in tools_by_name.items():
            if name not in seen_req:
                real_catalog.append(spec)
        if len(real_catalog) < catalog_size and extra_real_tools:
            real_catalog.extend(extra_real_tools[: catalog_size - len(real_catalog)])

        if len(real_catalog) >= catalog_size:
            catalog = real_catalog[:catalog_size]
        else:
            needed = catalog_size - len(real_catalog)
            catalog = real_catalog + build_synthetic_catalog(needed, seed=seed, start_index=len(real_catalog))

        return catalog, tasks

    catalog = build_synthetic_catalog(catalog_size, seed=seed)
    tasks = build_synthetic_tasks(
        catalog,
        num_tasks=num_tasks,
        turns_per_task=turns_per_task,
        min_turns=min_turns,
        max_turns=max_turns,
        tool_output_tokens=tool_output_tokens,
        seed=seed,
    )
    return catalog, tasks


def _compose_multiturn_tasks_from_pool(
    *,
    pool: list[dict[str, Any]],
    tools_by_name: dict[str, ToolSpec],
    num_tasks: int,
    turns_per_task: int,
    min_turns: int | None,
    max_turns: int | None,
    tool_output_tokens: int,
    reuse_prob: float,
    catalog_size: int,
    seed: int,
) -> list[MultiTurnTask]:
    """Compose realistic 8-12 turn cross-domain MCP agent workflows from real MCPToolBench++ records."""
    if not pool:
        raise ValueError("MCPToolBench++ record pool is empty; check JSONL path and companion tools file.")

    rng = random.Random(seed + 7)
    lo = min_turns if min_turns is not None else turns_per_task
    hi = max_turns if max_turns is not None else turns_per_task

    # Group real records by gold_tool so each trajectory spans diverse real MCP tools
    by_tool: dict[str, list[dict[str, Any]]] = {}
    for rec in pool:
        by_tool.setdefault(rec["gold_tool"], []).append(rec)

    # Restrict active gold tools to fit within catalog_size (preferring rich multi-domain spread)
    all_tool_names = sorted(by_tool.keys())
    if len(all_tool_names) > catalog_size:
        # Round-robin across categories so small catalogs (e.g. N=20) still span all 6 real domains
        by_cat: dict[str, list[str]] = {}
        for name in all_tool_names:
            cat = tools_by_name[name].category
            by_cat.setdefault(cat, []).append(name)
        selected_tools: list[str] = []
        cats = sorted(by_cat.keys())
        while len(selected_tools) < catalog_size:
            progressed = False
            for c in cats:
                if by_cat[c] and len(selected_tools) < catalog_size:
                    selected_tools.append(by_cat[c].pop(0))
                    progressed = True
            if not progressed:
                break
        active_tool_names = selected_tools
    else:
        active_tool_names = all_tool_names

    tasks: list[MultiTurnTask] = []
    for t_idx in range(num_tasks):
        n_turns = rng.randint(lo, hi)
        used_tools: list[str] = []
        used_uuids: set[str] = set()
        turns: list[dict[str, Any]] = []

        for step in range(1, n_turns + 1):
            unused_tools = [t for t in active_tool_names if t not in used_tools]
            if used_tools and (not unused_tools or rng.random() < reuse_prob):
                chosen_tool = rng.choice(used_tools)
            else:
                chosen_tool = rng.choice(unused_tools if unused_tools else active_tool_names)
                if chosen_tool not in used_tools:
                    used_tools.append(chosen_tool)

            candidates = [r for r in by_tool[chosen_tool] if r["source_uuid"] not in used_uuids]
            rec = rng.choice(candidates if candidates else by_tool[chosen_tool])
            used_uuids.add(rec["source_uuid"])

            # Keep original real MCPToolBench++ query intact with clean turn framing
            if step == 1:
                user_text = rec["user"]
            else:
                user_text = f"Next step (turn {step}/{n_turns}): {rec['user']}"

            tool_out = generate_realistic_tool_output(
                tool_name=rec["gold_tool"],
                category=rec["category"],
                gold_args=rec["gold_args"],
                query=rec["user"],
                target_tokens=tool_output_tokens,
                seed=seed * 10000 + t_idx * 100 + step,
            )
            turns.append(
                {
                    "user": user_text,
                    "gold_tool": rec["gold_tool"],
                    "gold_args": rec["gold_args"],
                    "similar_tools": rec["similar_tools"],
                    "category": rec["category"],
                    "tool_output": tool_out,
                    "source_uuid": rec["source_uuid"],
                }
            )

        tasks.append(MultiTurnTask(task_id=f"mcptb_{t_idx:04d}", turns=turns, source="mcptoolbenchpp"))
    return tasks


def _tokenize_lexical(text: str) -> list[str]:
    return [tok.lower() for tok in re.findall(r"[a-zA-Z0-9]+", text.replace("_", " ").replace("-", " "))]


class BM25ToolRetriever:
    """Lightweight dependency-free BM25 retriever over tool names, categories, and descriptions."""

    def __init__(self, catalog: list[ToolSpec], k1: float = 1.5, b: float = 0.75) -> None:
        self.catalog = catalog
        self.k1 = k1
        self.b = b
        self._docs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for spec in catalog:
            fn = spec.schema.get("function", {})
            desc = fn.get("description", spec.summary)
            prop_names = " ".join((fn.get("parameters", {}).get("properties") or {}).keys())
            tokens = _tokenize_lexical(f"{spec.name} {spec.name} {spec.category} {spec.mcp_server} {desc} {prop_names}")
            tf = Counter(tokens)
            self._docs.append(tf)
            self._doc_lens.append(len(tokens))
            for tok in tf:
                df[tok] += 1

        self._avgdl = sum(self._doc_lens) / max(len(self._doc_lens), 1)
        n_docs = len(catalog)
        self._idf = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for tok, freq in df.items()
        }

    def retrieve(self, query: str, top_k: int = 3) -> list[str]:
        q_tokens = _tokenize_lexical(query)
        scores: list[tuple[float, int, str]] = []
        for idx, (spec, tf, dl) in enumerate(zip(self.catalog, self._docs, self._doc_lens)):
            score = 0.0
            for tok in q_tokens:
                f = tf.get(tok, 0)
                if f == 0:
                    continue
                idf = self._idf.get(tok, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / max(self._avgdl, 1e-6))
                score += idf * (f * (self.k1 + 1.0)) / denom
            scores.append((score, -idx, spec.name))
        scores.sort(reverse=True)
        return [name for _, _, name in scores[:top_k]]


def retrieve_tools_for_turn(
    catalog: list[ToolSpec],
    turn: dict[str, Any],
    top_k: int = 3,
    mode: RetrieverMode = "oracle",
    bm25: BM25ToolRetriever | None = None,
) -> list[str]:
    """Retrieve top-k tool names for a turn via either oracle-with-distractors or BM25."""
    if mode == "bm25":
        retriever = bm25 if bm25 is not None else BM25ToolRetriever(catalog)
        return retriever.retrieve(turn["user"], top_k=top_k)

    # Oracle mode: include gold tool + top-(k-1) lexical/same-category distractors for realistic schema load
    gold_tool = turn["gold_tool"]
    names = [gold_tool]
    if bm25 is not None:
        for cand in bm25.retrieve(turn["user"], top_k=top_k + 3):
            if cand != gold_tool and cand not in names:
                names.append(cand)
            if len(names) >= top_k:
                break
    for spec in catalog:
        if spec.name != gold_tool and spec.name not in names:
            names.append(spec.name)
        if len(names) >= top_k:
            break
    return names[:top_k]
