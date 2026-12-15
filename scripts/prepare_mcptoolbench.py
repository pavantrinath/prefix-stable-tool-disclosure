#!/usr/bin/env python3
"""Prepare canonical MCPToolBench++ JSONL files from the official repository.

Reads the 6 domain JSON files from https://github.com/mcp-tool-bench/MCPToolBenchPP
(MIT License) and exports:
  - data/mcptoolbenchpp_tools.jsonl : deduplicated real MCP tool schemas (87 tools)
  - data/mcptoolbenchpp_tasks.jsonl : real single/multi-step MCPToolBench++ task records
  - (optional) --standalone-jsonl   : single JSONL file with embedded per-row tools
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

REPO_URL = "https://github.com/mcp-tool-bench/MCPToolBenchPP.git"

# Canonical per-domain files (excluding *_demo.json and *_forqwen.json duplicates)
CANONICAL_FILES = [
    "browser/browser_0724_single_v3.json",
    "file_system/filesystem_0723_single.json",
    "finance/finance_0724_single_v3.json",
    "map/map_0717_single_multi_lang_500.json",
    "pay/pay_0723_single.json",
    "search/search_0725_single_v2.json",
]


def _is_mostly_ascii(text: str) -> bool:
    if not text:
        return False
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    return (ascii_chars / len(text)) >= 0.85


def _infer_tool_servers(mcp_tools_dict: dict[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not isinstance(mcp_tools_dict, dict):
        return mapping
    for server, tool_names in mcp_tools_dict.items():
        if isinstance(tool_names, list):
            for name in tool_names:
                if isinstance(name, str) and name not in mapping:
                    mapping[name] = server
    return mapping


def _load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [r for r in parsed if isinstance(r, dict)]
        if isinstance(parsed, dict):
            return [parsed]
    except json.JSONDecodeError:
        pass
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def export_mcptoolbench(
    source_data_dir: Path,
    output_dir: Path,
    english_only: bool = False,
    standalone_jsonl: Path | None = None,
) -> tuple[int, int]:
    tools_by_name: dict[str, dict[str, Any]] = {}
    task_records: list[dict[str, Any]] = []
    standalone_records: list[dict[str, Any]] = []

    for rel_path in CANONICAL_FILES:
        file_path = source_data_dir / rel_path
        if not file_path.is_file():
            raise FileNotFoundError(f"Expected MCPToolBench++ file not found: {file_path}")
        domain = file_path.parent.name
        rows = _load_json_or_jsonl(file_path)

        for row in rows:
            query = str(row.get("query", "")).strip()
            if english_only and not _is_mostly_ascii(query):
                continue

            fcl = row.get("function_call_label") or []
            if not isinstance(fcl, list) or not fcl:
                continue

            server_by_tool = _infer_tool_servers(row.get("mcp_tools_dict", {}))
            category = str(row.get("category") or domain)
            row_tool_names: list[str] = []

            for raw_tool in row.get("tools", []):
                if not isinstance(raw_tool, dict):
                    continue
                fn = raw_tool.get("function", raw_tool)
                name = fn.get("name")
                if not isinstance(name, str) or not name:
                    continue
                row_tool_names.append(name)
                if name not in tools_by_name:
                    input_schema = fn.get("input_schema") or fn.get("parameters") or {"type": "object", "properties": {}}
                    tools_by_name[name] = {
                        "name": name,
                        "category": category,
                        "mcp_server": server_by_tool.get(name, category),
                        "description": str(fn.get("description") or "").strip(),
                        "input_schema": input_schema,
                    }

            cleaned_labels: list[dict[str, Any]] = []
            for label in fcl:
                if not isinstance(label, dict) or not label.get("name"):
                    continue
                sim_raw = label.get("similar_tools") or []
                sim_names: list[str] = []
                for item in sim_raw:
                    if isinstance(item, dict) and item.get("name"):
                        sim_names.append(str(item["name"]))
                    elif isinstance(item, str):
                        sim_names.append(item)
                cleaned_labels.append(
                    {
                        "name": str(label["name"]),
                        "step": str(label.get("step", "1")),
                        "mcp_server": str(label.get("mcp_server") or server_by_tool.get(str(label["name"]), category)),
                        "similar_tools": sim_names,
                        "input": label.get("input") if isinstance(label.get("input"), dict) else {},
                    }
                )

            if not cleaned_labels:
                continue

            compact_record = {
                "uuid": str(row.get("uuid") or f"{domain}_{len(task_records):04d}"),
                "category": category,
                "call_type": str(row.get("call_type") or ("multiple" if len(cleaned_labels) > 1 else "single")),
                "query": query,
                "tool_names": list(dict.fromkeys(row_tool_names)),
                "function_call_label": cleaned_labels,
            }
            task_records.append(compact_record)

            if standalone_jsonl is not None:
                standalone_records.append(
                    {
                        **compact_record,
                        "tools": [tools_by_name[n] for n in compact_record["tool_names"] if n in tools_by_name],
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    tools_path = output_dir / "mcptoolbenchpp_tools.jsonl"
    tasks_path = output_dir / "mcptoolbenchpp_tasks.jsonl"

    with tools_path.open("w", encoding="utf-8") as f:
        for tool in tools_by_name.values():
            f.write(json.dumps(tool, ensure_ascii=False) + "\n")

    with tasks_path.open("w", encoding="utf-8") as f:
        for rec in task_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if standalone_jsonl is not None:
        standalone_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with standalone_jsonl.open("w", encoding="utf-8") as f:
            for rec in standalone_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return len(tools_by_name), len(task_records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export official MCPToolBench++ data to canonical JSONL.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Path to MCPToolBenchPP/data directory. If omitted with --download, clones from GitHub.",
    )
    parser.add_argument("--download", action="store_true", help="Shallow-clone MCPToolBenchPP from GitHub.")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--english-only", action="store_true", help="Keep only >=85% ASCII (English) queries.")
    parser.add_argument("--standalone-jsonl", type=Path, default=None, help="Optional single JSONL with embedded tools.")
    args = parser.parse_args()

    if args.source_dir is not None:
        n_tools, n_tasks = export_mcptoolbench(
            source_data_dir=args.source_dir,
            output_dir=args.output_dir,
            english_only=args.english_only,
            standalone_jsonl=args.standalone_jsonl,
        )
    elif args.download:
        with tempfile.TemporaryDirectory() as tmp:
            clone_dir = Path(tmp) / "MCPToolBenchPP"
            subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(clone_dir)], check=True)
            n_tools, n_tasks = export_mcptoolbench(
                source_data_dir=clone_dir / "data",
                output_dir=args.output_dir,
                english_only=args.english_only,
                standalone_jsonl=args.standalone_jsonl,
            )
    else:
        raise SystemExit("Provide --source-dir <path/to/MCPToolBenchPP/data> or pass --download.")

    print(f"Exported {n_tools} unique MCP tools and {n_tasks} tasks into {args.output_dir}/")


if __name__ == "__main__":
    main()
