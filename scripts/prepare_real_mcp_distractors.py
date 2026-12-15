#!/usr/bin/env python3
"""Download and deduplicate real deployed MCP tool schemas from wwh0411/MCP-Flow (ACL 2026).

Produces `data/mcpflow_real_tools.jsonl` (1,000+ real MCP tool schemas across dozens of
deployed MCP registries: deepnlp, glama, mcphub, smithery) so scaling experiments up to
N=1,000 use 100% real MCP schemas with zero synthetic distractor padding.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "wwh0411/MCP-Flow"


def _load_existing_names(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    names: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            name = row.get("name")
            if isinstance(name, str) and name:
                names.add(name)
    return names


def extract_mcpflow_tools(
    *,
    output_path: Path,
    exclude_tools_path: Path,
    target_count: int = 1200,
) -> int:
    excluded = _load_existing_names(exclude_tools_path)
    api = HfApi()
    test_files = sorted(
        f
        for f in api.list_repo_files(REPO_ID, repo_type="dataset")
        if f.startswith("test_data/") and f.endswith(".json") and "tool10" in f
    )

    tools_by_name: dict[str, dict[str, Any]] = {}

    for rel_file in test_files:
        if len(tools_by_name) >= target_count:
            break
        local_path = hf_hub_download(REPO_ID, rel_file, repo_type="dataset")
        registry_tag = Path(rel_file).name.split("_")[0]
        rows = json.loads(Path(local_path).read_text(encoding="utf-8"))

        for row in rows:
            if len(tools_by_name) >= target_count:
                break
            raw_tools = row.get("tools")
            if isinstance(raw_tools, str):
                try:
                    raw_tools = json.loads(raw_tools)
                except json.JSONDecodeError:
                    continue
            if not isinstance(raw_tools, list):
                continue

            for t in raw_tools:
                if not isinstance(t, dict):
                    continue
                fn = t.get("function") if isinstance(t.get("function"), dict) else t
                name = fn.get("name")
                if not isinstance(name, str) or not name:
                    continue
                if name in excluded or name in tools_by_name:
                    continue
                desc = str(fn.get("description") or "").strip()
                params = fn.get("parameters") or fn.get("input_schema") or {"type": "object", "properties": {}}
                if not isinstance(params, dict):
                    params = {"type": "object", "properties": {}}

                server_prefix = name.split("_")[0] if "_" in name else registry_tag
                tools_by_name[name] = {
                    "name": name,
                    "category": f"mcpflow:{registry_tag}",
                    "mcp_server": server_prefix,
                    "description": desc,
                    "input_schema": params,
                }
                if len(tools_by_name) >= target_count:
                    break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for tool in tools_by_name.values():
            f.write(json.dumps(tool, ensure_ascii=False) + "\n")

    return len(tools_by_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 1,000+ real MCP tool schemas from wwh0411/MCP-Flow.")
    parser.add_argument("--output", type=Path, default=Path("data/mcpflow_real_tools.jsonl"))
    parser.add_argument("--exclude-tools", type=Path, default=Path("data/mcptoolbenchpp_tools.jsonl"))
    parser.add_argument("--target-count", type=int, default=1200)
    args = parser.parse_args()

    n = extract_mcpflow_tools(
        output_path=args.output,
        exclude_tools_path=args.exclude_tools,
        target_count=args.target_count,
    )
    print(f"Exported {n} unique real MCP-Flow tool schemas to {args.output}")


if __name__ == "__main__":
    main()
