from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

# Allow running directly via `python src/eval_vllm.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark import ToolSpec, load_mcptoolbench_or_synthetic
from strategies import ConversationBuilder, StrategyName, shared_prefix_len


def _simple_tokenize(text: str) -> list[int]:
    """Deterministic whitespace/punctuation tokenizer used only in --mock CPU mode."""
    return [hash(tok) & 0xFFFFFFFF for tok in re.findall(r"\w+|[^\w\s]", text)]


def _render_plain(messages: list[dict[str, str]]) -> str:
    return "\n".join(f"<{m['role']}>\n{m['content']}\n</{m['role']}>" for m in messages)


def _parse_tool_call(text: str) -> tuple[str | None, dict[str, Any]]:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None, {}
    try:
        obj = json.loads(match.group(0))
        if isinstance(obj, dict):
            tool = obj.get("tool") or obj.get("name")
            args = obj.get("arguments") or {}
            return (str(tool) if tool is not None else None), (args if isinstance(args, dict) else {})
    except json.JSONDecodeError:
        pass
    return None, {}


def _retrieve_tools_for_turn(catalog: list[ToolSpec], gold_tool: str, top_k: int = 3) -> list[str]:
    """Simulate a top-k progressive retriever (always includes the gold tool + distractors in smoke test)."""
    names = [gold_tool]
    for spec in catalog:
        if spec.name != gold_tool:
            names.append(spec.name)
        if len(names) >= top_k:
            break
    return names


def run_benchmark(
    *,
    model_name: str,
    catalog_sizes: list[int],
    strategies: list[StrategyName],
    num_tasks: int,
    turns_per_task: int,
    retrieve_top_k: int,
    jsonl_path: str | None,
    mock: bool,
    output_path: Path,
) -> list[dict[str, Any]]:
    llm = None
    tokenizer = None
    sampling_params = None

    if not mock:
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=model_name,
            enable_prefix_caching=True,
            max_model_len=16384,
            gpu_memory_utilization=0.90,
        )
        tokenizer = llm.get_tokenizer()
        sampling_params = SamplingParams(temperature=0.0, max_tokens=128)

    rows: list[dict[str, Any]] = []

    for catalog_size in catalog_sizes:
        catalog, tasks = load_mcptoolbench_or_synthetic(
            catalog_size=catalog_size,
            num_tasks=num_tasks,
            turns_per_task=turns_per_task,
            jsonl_path=jsonl_path,
        )

        for strategy in strategies:
            turn_latencies_ms: list[float] = []
            total_prompt_tokens = 0
            total_cached_prefix_tokens = 0
            total_uncached_prefill_tokens = 0
            turn_exact_matches = 0
            task_exact_matches = 0
            total_turns = 0

            for task in tasks:
                builder = ConversationBuilder(strategy=strategy, catalog=catalog)
                prev_prompt_ids: list[int] = []
                task_ok = True

                for turn in task.turns:
                    retrieved = _retrieve_tools_for_turn(catalog, turn["gold_tool"], top_k=retrieve_top_k)
                    messages = builder.prepare_turn(turn["user"], newly_retrieved_tools=retrieved)

                    if mock:
                        prompt_str = _render_plain(messages)
                        prompt_ids = _simple_tokenize(prompt_str)
                        cached = shared_prefix_len(prev_prompt_ids, prompt_ids)
                        uncached = len(prompt_ids) - cached
                        # Synthetic latency proxy proportional to uncached prefill tokens
                        elapsed_ms = 10.0 + 0.015 * uncached
                        reply = json.dumps({"tool": turn["gold_tool"], "arguments": turn["gold_args"]})
                    else:
                        assert llm is not None and tokenizer is not None and sampling_params is not None
                        prompt_str = tokenizer.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True
                        )
                        prompt_ids = tokenizer.encode(prompt_str)
                        cached = shared_prefix_len(prev_prompt_ids, prompt_ids)
                        uncached = len(prompt_ids) - cached

                        t0 = time.perf_counter()
                        outputs = llm.generate([prompt_str], sampling_params, use_tqdm=False)
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        reply = outputs[0].outputs[0].text

                    builder.record_assistant_reply(reply)
                    prev_prompt_ids = prompt_ids

                    pred_tool, pred_args = _parse_tool_call(reply)
                    turn_ok = pred_tool == turn["gold_tool"] and all(
                        pred_args.get(k) == v for k, v in turn["gold_args"].items()
                    )
                    turn_exact_matches += int(turn_ok)
                    task_ok = task_ok and turn_ok

                    total_turns += 1
                    total_prompt_tokens += len(prompt_ids)
                    total_cached_prefix_tokens += cached
                    total_uncached_prefill_tokens += uncached
                    turn_latencies_ms.append(elapsed_ms)

                task_exact_matches += int(task_ok)

            p95_idx = max(0, int(0.95 * len(turn_latencies_ms)) - 1)
            sorted_lat = sorted(turn_latencies_ms)
            row = {
                "catalog_size": catalog_size,
                "strategy": strategy,
                "turn_acc": round(turn_exact_matches / max(total_turns, 1), 4),
                "task_acc": round(task_exact_matches / max(len(tasks), 1), 4),
                "avg_prompt_tokens": round(total_prompt_tokens / max(total_turns, 1), 1),
                "avg_uncached_prefill_tokens": round(total_uncached_prefill_tokens / max(total_turns, 1), 1),
                "prefix_cache_hit_rate": round(total_cached_prefix_tokens / max(total_prompt_tokens, 1), 4),
                "mean_latency_ms": round(statistics.mean(turn_latencies_ms), 2),
                "p95_latency_ms": round(sorted_lat[p95_idx], 2),
            }
            rows.append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    _print_markdown_table(rows)
    return rows


def _print_markdown_table(rows: list[dict[str, Any]]) -> None:
    header = (
        "| Catalog N | Strategy | Turn Acc | Task Acc | Avg Prompt Tok | Avg Uncached Prefill | "
        "Prefix Cache Hit | Mean Lat (ms) | P95 Lat (ms) |"
    )
    sep = "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    print(header)
    print(sep)
    for r in rows:
        print(
            f"| {r['catalog_size']} | `{r['strategy']}` | {r['turn_acc']:.3f} | {r['task_acc']:.3f} | "
            f"{r['avg_prompt_tokens']:.1f} | {r['avg_uncached_prefill_tokens']:.1f} | "
            f"{r['prefix_cache_hit_rate'] * 100:.1f}% | {r['mean_latency_ms']:.1f} | {r['p95_latency_ms']:.1f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark prefix-stable vs system-mutating progressive tool disclosure.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--catalog-sizes", type=int, nargs="+", default=[20, 100, 300])
    parser.add_argument("--strategies", nargs="+", default=["frontload", "system_mutate", "prefix_stable"])
    parser.add_argument("--num-tasks", type=int, default=20)
    parser.add_argument("--turns-per-task", type=int, default=3)
    parser.add_argument("--retrieve-top-k", type=int, default=3)
    parser.add_argument("--jsonl-path", default=None, help="Optional MCPToolBench++ JSONL file path.")
    parser.add_argument("--mock", action="store_true", help="Run CPU dry-run without vLLM/GPU.")
    parser.add_argument("--output", type=Path, default=Path("results/smoke_test.json"))
    args = parser.parse_args()

    run_benchmark(
        model_name=args.model,
        catalog_sizes=args.catalog_sizes,
        strategies=args.strategies,
        num_tasks=args.num_tasks,
        turns_per_task=args.turns_per_task,
        retrieve_top_k=args.retrieve_top_k,
        jsonl_path=args.jsonl_path,
        mock=args.mock,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
