#!/usr/bin/env python3
"""Concurrent multi-tenant vLLM serving benchmark for Prefix-Stable Progressive Tool Disclosure.

Measures real KV-cache eviction and tail TTFT (p50/p95/p99) under multi-agent concurrency
(C in {1, 4, 8, 16} concurrent 8-12 turn MCP sessions) against a running vLLM OpenAI-compatible
server started with `--enable-prefix-caching`.

Why this matters: under single-request (C=1) evaluation, `frontload` holds its 25k-token KV cache
in VRAM without eviction. Under concurrent serving (C=8..16), `frontload`'s massive per-session
KV footprint triggers KV-cache thrashing and tail-latency collapse, whereas `prefix_stable` keeps
both KV memory footprint and uncached prefill small.

Example (on Colab Pro A100/L4):
  # Terminal 1:
  vllm serve Qwen/Qwen2.5-7B-Instruct --enable-prefix-caching --max-model-len 32768 --port 8000
  # Terminal 2:
  python src/bench_concurrent_vllm.py \
    --base-url http://127.0.0.1:8000/v1 \
    --model Qwen/Qwen2.5-7B-Instruct \
    --catalog-size 87 \
    --concurrencies 1 4 8 16 \
    --output results/gpu_concurrent_vllm.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark import BM25ToolRetriever, load_mcptoolbench_or_synthetic, retrieve_tools_for_turn
from models import resolve_model_config
from strategies import ConversationBuilder, StrategyName


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(q * len(ordered)) - 1))
    return ordered[idx]


def _stream_chat_completion_sync(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 128,
    timeout_s: float = 120.0,
) -> tuple[float, float, str]:
    """Send a streaming /chat/completions request and return (ttft_ms, total_ms, content)."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )

    t0 = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
                delta = evt["choices"][0].get("delta", {}).get("content", "")
                if delta:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(delta)
            except Exception:
                continue

    total_ms = (time.perf_counter() - t0) * 1000.0
    return (ttft_ms if ttft_ms is not None else total_ms), total_ms, "".join(chunks)


async def _run_session(
    *,
    base_url: str,
    model: str,
    supports_system_role: bool,
    strategy: StrategyName,
    catalog: list[Any],
    bm25: BM25ToolRetriever,
    task: Any,
    retrieve_top_k: int,
    inter_turn_sleep_s: float,
) -> list[dict[str, float]]:
    builder = ConversationBuilder(strategy=strategy, catalog=catalog, supports_system_role=supports_system_role)
    records: list[dict[str, float]] = []

    for turn_idx, turn in enumerate(task.turns, start=1):
        retrieved = retrieve_tools_for_turn(catalog, turn, top_k=retrieve_top_k, mode="oracle", bm25=bm25)
        messages = builder.prepare_turn(turn["user"], newly_retrieved_tools=retrieved)
        ttft_ms, total_ms, reply = await asyncio.to_thread(
            _stream_chat_completion_sync,
            base_url=base_url,
            model=model,
            messages=messages,
        )
        builder.record_assistant_reply(
            reply if reply else json.dumps({"tool": turn["gold_tool"], "arguments": turn["gold_args"]}),
            tool_name=turn["gold_tool"],
            tool_output=turn.get("tool_output", ""),
        )
        records.append({"turn_idx": float(turn_idx), "ttft_ms": ttft_ms, "total_ms": total_ms})
        if inter_turn_sleep_s > 0:
            # Simulates real MCP tool execution latency during which KV cache may face eviction
            await asyncio.sleep(inter_turn_sleep_s)

    return records


async def run_concurrent_sweep(
    *,
    base_url: str,
    model: str,
    catalog_size: int,
    strategies: list[StrategyName],
    concurrencies: list[int],
    min_turns: int,
    max_turns: int,
    tool_output_tokens: int,
    retrieve_top_k: int,
    inter_turn_sleep_s: float,
    jsonl_path: str,
    output_path: Path,
) -> list[dict[str, Any]]:
    cfg = resolve_model_config(model)
    max_c = max(concurrencies)
    catalog, tasks = load_mcptoolbench_or_synthetic(
        catalog_size=catalog_size,
        num_tasks=max_c,
        min_turns=min_turns,
        max_turns=max_turns,
        tool_output_tokens=tool_output_tokens,
        jsonl_path=jsonl_path,
        seed=42,
    )
    bm25 = BM25ToolRetriever(catalog)
    rows: list[dict[str, Any]] = []

    for c in concurrencies:
        for strategy in strategies:
            t_start = time.perf_counter()
            coros = [
                _run_session(
                    base_url=base_url,
                    model=cfg.model_id,
                    supports_system_role=cfg.supports_system_role,
                    strategy=strategy,
                    catalog=catalog,
                    bm25=bm25,
                    task=tasks[i],
                    retrieve_top_k=retrieve_top_k,
                    inter_turn_sleep_s=inter_turn_sleep_s,
                )
                for i in range(c)
            ]
            session_results = await asyncio.gather(*coros)
            wall_s = time.perf_counter() - t_start

            all_ttft = [r["ttft_ms"] for sess in session_results for r in sess]
            late_ttft = [r["ttft_ms"] for sess in session_results for r in sess if r["turn_idx"] >= 2]
            all_tot = [r["total_ms"] for sess in session_results for r in sess]

            row = {
                "model": cfg.model_id,
                "catalog_size": catalog_size,
                "concurrency": c,
                "strategy": strategy,
                "total_turns": len(all_ttft),
                "wall_time_s": round(wall_s, 2),
                "turns_per_sec": round(len(all_ttft) / max(wall_s, 1e-6), 2),
                "mean_ttft_ms": round(statistics.mean(all_ttft), 2),
                "p50_ttft_ms": round(_percentile(all_ttft, 0.50), 2),
                "p95_ttft_ms": round(_percentile(all_ttft, 0.95), 2),
                "p99_ttft_ms": round(_percentile(all_ttft, 0.99), 2),
                "late_mean_ttft_ms": round(statistics.mean(late_ttft), 2) if late_ttft else None,
                "mean_total_ms": round(statistics.mean(all_tot), 2),
            }
            rows.append(row)
            print(
                f"C={c:2d} | {strategy:16s} | mean_TTFT={row['mean_ttft_ms']:6.1f}ms | "
                f"p95_TTFT={row['p95_ttft_ms']:6.1f}ms | throughput={row['turns_per_sec']:.2f} turns/s"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent multi-tenant vLLM benchmark for tool disclosure.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--catalog-size", type=int, default=87)
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["frontload", "per_turn_replace", "system_mutate", "prefix_stable"],
    )
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--min-turns", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--tool-output-tokens", type=int, default=400)
    parser.add_argument("--retrieve-top-k", type=int, default=3)
    parser.add_argument("--inter-turn-sleep-s", type=float, default=0.25)
    parser.add_argument("--jsonl-path", default="data/mcptoolbenchpp_tasks.jsonl")
    parser.add_argument("--output", type=Path, default=Path("results/gpu_concurrent_vllm.json"))
    args = parser.parse_args()

    asyncio.run(
        run_concurrent_sweep(
            base_url=args.base_url,
            model=args.model,
            catalog_size=args.catalog_size,
            strategies=args.strategies,
            concurrencies=args.concurrencies,
            min_turns=args.min_turns,
            max_turns=args.max_turns,
            tool_output_tokens=args.tool_output_tokens,
            retrieve_top_k=args.retrieve_top_k,
            inter_turn_sleep_s=args.inter_turn_sleep_s,
            jsonl_path=args.jsonl_path,
            output_path=args.output,
        )
    )


if __name__ == "__main__":
    main()
