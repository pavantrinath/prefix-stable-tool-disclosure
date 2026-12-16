from __future__ import annotations

import argparse
import gc
import json
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

# Allow running directly via `python src/eval_vllm.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark import (
    BM25ToolRetriever,
    RetrieverMode,
    load_mcptoolbench_or_synthetic,
    retrieve_tools_for_turn,
)
from models import ModelConfig, detect_supports_system_role, resolve_model_config
from strategies import ConversationBuilder, StrategyName, block_aligned_prefix_len, shared_prefix_len

EvalMode = Literal["vllm", "tokenizer", "mock"]

# Standard provider prompt-caching pricing schedules ($ per 1M input tokens)
# Anthropic Sonnet-tier: $3.00/1M base, 1.25x cache write, 0.10x cache read
ANTHROPIC_BASE_PER_M = 3.00
ANTHROPIC_WRITE_MULT = 1.25
ANTHROPIC_READ_MULT = 0.10
# OpenAI GPT-4o-tier: $2.50/1M base, 1.00x uncached, 0.50x cache read
OPENAI_BASE_PER_M = 2.50
OPENAI_READ_MULT = 0.50


def _simple_tokenize(text: str) -> list[int]:
    """Deterministic whitespace/punctuation tokenizer used only in --mode mock CPU dry-runs."""
    return [hash(tok) & 0xFFFFFFFF for tok in re.findall(r"\w+|[^\w\s]", text)]


def _render_plain(messages: list[dict[str, str]]) -> str:
    return "\n".join(f"<{m['role']}>\n{m['content']}\n</{m['role']}>" for m in messages)


def _parse_tool_call(text: str) -> tuple[str | None, dict[str, Any]]:
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", text).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return None, {}
    try:
        obj = json.loads(match.group(0))
        if isinstance(obj, dict):
            tool = obj.get("tool") or obj.get("name")
            args = obj.get("arguments") or obj.get("parameters") or obj.get("input") or {}
            return (str(tool) if tool is not None else None), (args if isinstance(args, dict) else {})
    except json.JSONDecodeError:
        pass
    return None, {}


def _values_match(pred: Any, gold: Any) -> bool:
    if pred == gold:
        return True
    if pred is None or gold is None:
        return False
    try:
        if isinstance(pred, (int, float, str)) and isinstance(gold, (int, float, str)):
            if float(str(pred).strip()) == float(str(gold).strip()):
                return True
    except (ValueError, TypeError):
        pass
    if isinstance(pred, str) and isinstance(gold, str):
        return pred.strip().lower() == gold.strip().lower()
    if isinstance(pred, list) and isinstance(gold, list) and len(pred) == len(gold):
        return all(_values_match(p, g) for p, g in zip(pred, gold))
    if isinstance(pred, dict) and isinstance(gold, dict):
        return all(k in pred and _values_match(pred[k], v) for k, v in gold.items())
    return False


def _evaluate_turn(pred_tool: str | None, pred_args: dict[str, Any], turn: dict[str, Any]) -> tuple[bool, bool, bool]:
    """Return (tool_ok_with_aliases, strict_tool_ok, args_ok)."""
    gold_tool = turn["gold_tool"]
    valid_tools = {gold_tool, *turn.get("similar_tools", [])}
    strict_tool_ok = pred_tool == gold_tool
    tool_ok = pred_tool in valid_tools
    gold_args = turn.get("gold_args") or {}
    args_ok = all(k in pred_args and _values_match(pred_args[k], v) for k, v in gold_args.items())
    return tool_ok, strict_tool_ok, args_ok


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(q * len(ordered)) - 1))
    return ordered[idx]


def _bootstrap_ci95(values: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """Non-parametric 95% bootstrap confidence interval of the mean."""
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += values[rng.randrange(n)]
        means.append(sample_sum / n)
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def _compute_api_costs_usd(cached_tokens: int, uncached_tokens: int) -> tuple[float, float]:
    """Return (anthropic_equiv_usd, openai_equiv_usd) for a given cached/uncached input token ledger."""
    anth = (
        (uncached_tokens * ANTHROPIC_WRITE_MULT + cached_tokens * ANTHROPIC_READ_MULT)
        * ANTHROPIC_BASE_PER_M
        / 1_000_000.0
    )
    oai = (
        (uncached_tokens + cached_tokens * OPENAI_READ_MULT)
        * OPENAI_BASE_PER_M
        / 1_000_000.0
    )
    return anth, oai


def _extract_vllm_ttft_ms(output: Any, fallback_ms: float) -> float:
    metrics = getattr(output, "metrics", None)
    if metrics is not None:
        arrival = getattr(metrics, "arrival_time", None)
        first_tok = getattr(metrics, "first_token_time", None)
        if arrival is not None and first_tok is not None and first_tok >= arrival:
            return (first_tok - arrival) * 1000.0
    return fallback_ms


def _evaluate_single_model(
    *,
    cfg: ModelConfig,
    catalog_sizes: list[int],
    strategies: list[StrategyName],
    num_tasks: int,
    turns_per_task: int,
    min_turns: int | None,
    max_turns: int | None,
    tool_output_tokens: int,
    retrieve_top_k: int,
    retriever_mode: RetrieverMode,
    jsonl_path: str | None,
    tools_jsonl_path: str | None,
    extra_tools_jsonl_path: str | None,
    mode: EvalMode,
    block_size: int,
    max_model_len_override: int | None,
    gpu_memory_utilization: float,
    enable_prefix_caching: bool = True,
    seed: int,
    completed_keys: set[tuple[str, int, str]] | None = None,
    on_cell_done: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    skip_keys = completed_keys or set()
    needed = [
        (n, s)
        for n in catalog_sizes
        for s in strategies
        if (cfg.alias, n, s) not in skip_keys
    ]
    if not needed:
        print(f"[RESUME] Skipping {cfg.display_name} — all requested cells already checkpointed.", flush=True)
        return [], [], []

    llm = None
    tokenizer = None
    sampling_params = None
    effective_max_len = max_model_len_override or cfg.max_model_len
    supports_system_role = cfg.supports_system_role

    if mode == "vllm":
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=cfg.model_id,
            enable_prefix_caching=enable_prefix_caching,
            max_model_len=effective_max_len,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
        )
        tokenizer = llm.get_tokenizer()
        supports_system_role = detect_supports_system_role(tokenizer, fallback=cfg.supports_system_role)
        sampling_params = SamplingParams(temperature=0.0, max_tokens=160)
    elif mode == "tokenizer":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=True)
        supports_system_role = detect_supports_system_role(tokenizer, fallback=cfg.supports_system_role)

    summary_rows: list[dict[str, Any]] = []
    per_turn_rows: list[dict[str, Any]] = []
    per_task_rows: list[dict[str, Any]] = []

    try:
        for catalog_size in catalog_sizes:
            if all((cfg.alias, catalog_size, s) in skip_keys for s in strategies):
                continue
            catalog, tasks = load_mcptoolbench_or_synthetic(
                catalog_size=catalog_size,
                num_tasks=num_tasks,
                turns_per_task=turns_per_task,
                min_turns=min_turns,
                max_turns=max_turns,
                tool_output_tokens=tool_output_tokens,
                jsonl_path=jsonl_path,
                tools_jsonl_path=tools_jsonl_path,
                extra_tools_jsonl_path=extra_tools_jsonl_path,
                seed=seed,
            )
            bm25 = BM25ToolRetriever(catalog)
            real_tool_count = sum(1 for t in catalog if t.is_real)
            dataset_source = tasks[0].source if tasks else "synthetic"

            for strategy in strategies:
                if (cfg.alias, catalog_size, strategy) in skip_keys:
                    print(f"[RESUME] Skipping {cfg.display_name} N={catalog_size} {strategy}", flush=True)
                    continue
                cell_t0 = time.perf_counter()
                turn_latencies_ms: list[float] = []
                turn_ttft_ms: list[float] = []
                total_prompt_tokens = 0
                total_cached_prefix_tokens = 0
                total_block_cached_tokens = 0
                total_uncached_prefill_tokens = 0
                late_prompt_tokens = 0
                late_block_cached_tokens = 0
                late_uncached_tokens = 0
                late_turn_count = 0
                invalidation_events = 0
                context_overflows = 0
                retriever_hits = 0

                tool_matches = 0
                strict_tool_matches = 0
                arg_matches = 0
                turn_exact_matches = 0
                task_exact_matches = 0
                total_turns = 0

                # Long-range schema recall buckets
                fresh_turns = 0
                fresh_matches = 0
                reused_turns = 0
                reused_matches = 0
                long_range_turns = 0
                long_range_matches = 0

                # Per-task vectors for 95% bootstrap CIs + per-trajectory persistence for paired CIs
                per_task_uncached_avg: list[float] = []
                per_task_anth_cost: list[float] = []
                per_task_turn_acc: list[float] = []
                cell_per_task: list[dict[str, Any]] = []

                by_turn_idx: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

                for task in tasks:
                    builder = ConversationBuilder(
                        strategy=strategy,
                        catalog=catalog,
                        supports_system_role=supports_system_role,
                    )
                    prev_prompt_ids: list[int] = []
                    task_ok = True
                    task_prompt = 0
                    task_uncached = 0
                    task_block_cached = 0
                    task_invalidations = 0
                    task_overflows = 0
                    task_tool_ok = 0
                    task_strict_tool_ok = 0
                    task_arg_ok = 0
                    task_turns_ok = 0
                    task_lr_turns = 0
                    task_lr_matches = 0
                    task_latencies: list[float] = []
                    task_ttfts: list[float] = []
                    task_turn12_latency: float | None = None

                    for turn_idx, turn in enumerate(task.turns, start=1):
                        retrieved = retrieve_tools_for_turn(
                            catalog=catalog,
                            turn=turn,
                            top_k=retrieve_top_k,
                            mode=retriever_mode,
                            bm25=bm25,
                        )
                        valid_gold = {turn["gold_tool"], *turn.get("similar_tools", [])}
                        retriever_hits += int(any(r in valid_gold for r in retrieved))
                        newly_disclosed = builder.count_newly_disclosed(retrieved)
                        messages = builder.prepare_turn(turn["user"], newly_retrieved_tools=retrieved)
                        schema_age = builder.schema_age_turns(turn["gold_tool"])

                        if mode == "mock":
                            prompt_str = _render_plain(messages)
                            prompt_ids = _simple_tokenize(prompt_str)
                        else:
                            assert tokenizer is not None
                            prompt_str = tokenizer.apply_chat_template(
                                messages, tokenize=False, add_generation_prompt=True
                            )
                            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)

                        prompt_len = len(prompt_ids)
                        cached = shared_prefix_len(prev_prompt_ids, prompt_ids)
                        block_cached = block_aligned_prefix_len(prev_prompt_ids, prompt_ids, block_size=block_size)
                        uncached = prompt_len - block_cached
                        overflow = prompt_len >= effective_max_len
                        if overflow:
                            context_overflows += 1
                            task_overflows += 1

                        invalidated = False
                        if turn_idx >= 2 and prev_prompt_ids:
                            max_expected_blocks = (len(prev_prompt_ids) // block_size) * block_size
                            if block_cached < max_expected_blocks:
                                invalidated = True
                                invalidation_events += 1
                                task_invalidations += 1

                        if mode == "mock":
                            ttft = 8.0 + 0.012 * uncached
                            elapsed_ms = ttft + 12.0
                            reply = json.dumps({"tool": turn["gold_tool"], "arguments": turn["gold_args"]})
                        elif mode == "tokenizer":
                            ttft = None
                            elapsed_ms = None
                            reply = json.dumps({"tool": turn["gold_tool"], "arguments": turn["gold_args"]})
                        else:
                            assert llm is not None and sampling_params is not None
                            if overflow:
                                ttft = None
                                elapsed_ms = None
                                reply = ""
                            else:
                                t0 = time.perf_counter()
                                outputs = llm.generate([prompt_str], sampling_params, use_tqdm=False)
                                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                                ttft = _extract_vllm_ttft_ms(outputs[0], fallback_ms=elapsed_ms)
                                reply = outputs[0].outputs[0].text

                        builder.record_assistant_reply(
                            reply if reply else json.dumps({"tool": turn["gold_tool"], "arguments": turn["gold_args"]}),
                            tool_name=turn["gold_tool"],
                            tool_output=turn.get("tool_output", ""),
                        )
                        prev_prompt_ids = prompt_ids

                        if mode != "tokenizer":
                            pred_tool, pred_args = _parse_tool_call(reply)
                            t_ok, s_ok, a_ok = _evaluate_turn(pred_tool, pred_args, turn)
                            turn_ok = (not overflow) and t_ok and a_ok
                            tool_matches += int((not overflow) and t_ok)
                            strict_tool_matches += int((not overflow) and s_ok)
                            arg_matches += int((not overflow) and a_ok)
                            turn_exact_matches += int(turn_ok)
                            task_tool_ok += int((not overflow) and t_ok)
                            task_strict_tool_ok += int((not overflow) and s_ok)
                            task_arg_ok += int((not overflow) and a_ok)
                            task_turns_ok += int(turn_ok)
                            task_ok = task_ok and turn_ok

                            if schema_age == 0:
                                fresh_turns += 1
                                fresh_matches += int(turn_ok)
                            elif schema_age is not None and schema_age >= 1:
                                reused_turns += 1
                                reused_matches += int(turn_ok)
                                if schema_age >= 4:
                                    long_range_turns += 1
                                    long_range_matches += int(turn_ok)
                                    task_lr_turns += 1
                                    task_lr_matches += int(turn_ok)

                        total_turns += 1
                        total_prompt_tokens += prompt_len
                        total_cached_prefix_tokens += cached
                        total_block_cached_tokens += block_cached
                        total_uncached_prefill_tokens += uncached
                        task_prompt += prompt_len
                        task_uncached += uncached
                        task_block_cached += block_cached

                        if turn_idx >= 2:
                            late_turn_count += 1
                            late_prompt_tokens += prompt_len
                            late_block_cached_tokens += block_cached
                            late_uncached_tokens += uncached

                        if elapsed_ms is not None:
                            turn_latencies_ms.append(elapsed_ms)
                            task_latencies.append(elapsed_ms)
                            if turn_idx == 12:
                                task_turn12_latency = elapsed_ms
                        if ttft is not None:
                            turn_ttft_ms.append(ttft)
                            task_ttfts.append(ttft)

                        bucket = by_turn_idx[turn_idx]
                        bucket["prompt_tokens"].append(float(prompt_len))
                        bucket["cached_tokens"].append(float(cached))
                        bucket["block_cached_tokens"].append(float(block_cached))
                        bucket["uncached_tokens"].append(float(uncached))
                        bucket["newly_disclosed"].append(float(newly_disclosed))
                        bucket["invalidated"].append(float(int(invalidated)))
                        if ttft is not None:
                            bucket["ttft_ms"].append(ttft)
                        if elapsed_ms is not None:
                            bucket["latency_ms"].append(elapsed_ms)

                    n_t = max(len(task.turns), 1)
                    per_task_uncached_avg.append(task_uncached / n_t)
                    anth_t, oai_t = _compute_api_costs_usd(task_block_cached, task_uncached)
                    per_task_anth_cost.append(anth_t)
                    if mode != "tokenizer":
                        task_exact_matches += int(task_ok)
                        per_task_turn_acc.append(task_turns_ok / n_t)

                    cell_per_task.append(
                        {
                            "model_alias": cfg.alias,
                            "model_family": cfg.family,
                            "display_name": cfg.display_name,
                            "mode": mode,
                            "enable_prefix_caching": enable_prefix_caching,
                            "catalog_size": catalog_size,
                            "strategy": strategy,
                            "tool_output_tokens": tool_output_tokens,
                            "retriever": retriever_mode,
                            "task_id": task.task_id,
                            "num_turns": len(task.turns),
                            "avg_prompt_tokens": round(task_prompt / n_t, 2),
                            "avg_uncached_prefill_tokens": round(task_uncached / n_t, 2),
                            "total_uncached_prefill_tokens": task_uncached,
                            "total_block_cached_tokens": task_block_cached,
                            "invalidation_events": task_invalidations,
                            "context_overflows": task_overflows,
                            "anthropic_equiv_cost_usd": round(anth_t, 6),
                            "openai_equiv_cost_usd": round(oai_t, 6),
                            "mean_latency_ms": round(statistics.mean(task_latencies), 2) if task_latencies else None,
                            "p95_latency_ms": round(_percentile(task_latencies, 0.95), 2) if task_latencies else None,
                            "mean_ttft_ms": round(statistics.mean(task_ttfts), 2) if task_ttfts else None,
                            "turn12_latency_ms": round(task_turn12_latency, 2) if task_turn12_latency is not None else None,
                            "tool_match_acc": round(task_tool_ok / n_t, 4) if mode != "tokenizer" else None,
                            "strict_tool_acc": round(task_strict_tool_ok / n_t, 4) if mode != "tokenizer" else None,
                            "arg_match_acc": round(task_arg_ok / n_t, 4) if mode != "tokenizer" else None,
                            "turn_acc": round(task_turns_ok / n_t, 4) if mode != "tokenizer" else None,
                            "task_acc": int(task_ok) if mode != "tokenizer" else None,
                            "long_range_turns": task_lr_turns if mode != "tokenizer" else None,
                            "long_range_matches": task_lr_matches if mode != "tokenizer" else None,
                        }
                    )

                avg_turns = total_turns / max(len(tasks), 1)
                total_anth_usd, total_oai_usd = _compute_api_costs_usd(
                    total_block_cached_tokens, total_uncached_prefill_tokens
                )
                unc_ci_lo, unc_ci_hi = _bootstrap_ci95(per_task_uncached_avg, seed=seed)
                acc_ci_lo, acc_ci_hi = (
                    _bootstrap_ci95(per_task_turn_acc, seed=seed) if mode != "tokenizer" else (None, None)
                )

                cell_summary = {
                    "model": cfg.model_id,
                    "model_alias": cfg.alias,
                    "model_family": cfg.family,
                    "display_name": cfg.display_name,
                    "supports_system_role": supports_system_role,
                    "max_model_len": effective_max_len,
                    "enable_prefix_caching": enable_prefix_caching,
                    "mode": mode,
                    "dataset_source": dataset_source,
                    "catalog_size": catalog_size,
                    "real_tool_count": real_tool_count,
                    "real_tool_pct": round(real_tool_count / max(catalog_size, 1), 4),
                    "strategy": strategy,
                    "num_tasks": len(tasks),
                    "avg_turns_per_task": round(avg_turns, 2),
                    "tool_output_tokens": tool_output_tokens,
                    "retrieve_top_k": retrieve_top_k,
                    "retriever": retriever_mode,
                    "block_size": block_size,
                    "retriever_recall_at_k": round(retriever_hits / max(total_turns, 1), 4),
                    "tool_match_acc": round(tool_matches / max(total_turns, 1), 4) if mode != "tokenizer" else None,
                    "strict_tool_acc": round(strict_tool_matches / max(total_turns, 1), 4) if mode != "tokenizer" else None,
                    "arg_match_acc": round(arg_matches / max(total_turns, 1), 4) if mode != "tokenizer" else None,
                    "turn_acc": round(turn_exact_matches / max(total_turns, 1), 4) if mode != "tokenizer" else None,
                    "turn_acc_ci95": [round(acc_ci_lo, 4), round(acc_ci_hi, 4)] if acc_ci_lo is not None else None,
                    "fresh_turn_acc": round(fresh_matches / max(fresh_turns, 1), 4) if (mode != "tokenizer" and fresh_turns) else None,
                    "reused_turn_acc": round(reused_matches / max(reused_turns, 1), 4) if (mode != "tokenizer" and reused_turns) else None,
                    "long_range_recall_acc": round(long_range_matches / max(long_range_turns, 1), 4) if (mode != "tokenizer" and long_range_turns) else None,
                    "task_acc": round(task_exact_matches / max(len(tasks), 1), 4) if mode != "tokenizer" else None,
                    "avg_prompt_tokens": round(total_prompt_tokens / max(total_turns, 1), 1),
                    "avg_uncached_prefill_tokens": round(total_uncached_prefill_tokens / max(total_turns, 1), 1),
                    "uncached_prefill_ci95": [round(unc_ci_lo, 1), round(unc_ci_hi, 1)],
                    "total_uncached_prefill_tokens": total_uncached_prefill_tokens,
                    "total_block_cached_tokens": total_block_cached_tokens,
                    "prefix_cache_hit_rate": round(total_cached_prefix_tokens / max(total_prompt_tokens, 1), 4),
                    "block_aligned_cache_hit_rate": round(total_block_cached_tokens / max(total_prompt_tokens, 1), 4),
                    "late_turn_cache_hit_rate": round(late_block_cached_tokens / max(late_prompt_tokens, 1), 4),
                    "late_turn_avg_uncached_tokens": round(late_uncached_tokens / max(late_turn_count, 1), 1),
                    "invalidation_events_per_task": round(invalidation_events / max(len(tasks), 1), 2),
                    "context_overflow_rate": round(context_overflows / max(total_turns, 1), 4),
                    "anthropic_equiv_cost_per_task_usd": round(total_anth_usd / max(len(tasks), 1), 5),
                    "openai_equiv_cost_per_task_usd": round(total_oai_usd / max(len(tasks), 1), 5),
                    "mean_ttft_ms": round(statistics.mean(turn_ttft_ms), 2) if turn_ttft_ms else None,
                    "p95_ttft_ms": round(_percentile(turn_ttft_ms, 0.95), 2) if turn_ttft_ms else None,
                    "mean_latency_ms": round(statistics.mean(turn_latencies_ms), 2) if turn_latencies_ms else None,
                    "p95_latency_ms": round(_percentile(turn_latencies_ms, 0.95), 2) if turn_latencies_ms else None,
                }
                summary_rows.append(cell_summary)

                cell_per_turn: list[dict[str, Any]] = []
                for turn_idx in sorted(by_turn_idx.keys()):
                    b = by_turn_idx[turn_idx]
                    sum_prompt = sum(b["prompt_tokens"])
                    cell_per_turn.append(
                        {
                            "model": cfg.model_id,
                            "model_alias": cfg.alias,
                            "model_family": cfg.family,
                            "display_name": cfg.display_name,
                            "mode": mode,
                            "catalog_size": catalog_size,
                            "strategy": strategy,
                            "tool_output_tokens": tool_output_tokens,
                            "turn_idx": turn_idx,
                            "n_samples": len(b["prompt_tokens"]),
                            "mean_prompt_tokens": round(statistics.mean(b["prompt_tokens"]), 1),
                            "mean_cached_tokens": round(statistics.mean(b["cached_tokens"]), 1),
                            "mean_block_cached_tokens": round(statistics.mean(b["block_cached_tokens"]), 1),
                            "mean_uncached_prefill_tokens": round(statistics.mean(b["uncached_tokens"]), 1),
                            "cache_hit_rate": round(sum(b["cached_tokens"]) / max(sum_prompt, 1.0), 4),
                            "block_cache_hit_rate": round(sum(b["block_cached_tokens"]) / max(sum_prompt, 1.0), 4),
                            "invalidation_rate": round(statistics.mean(b["invalidated"]), 4),
                            "mean_ttft_ms": round(statistics.mean(b["ttft_ms"]), 2) if b["ttft_ms"] else None,
                            "mean_latency_ms": round(statistics.mean(b["latency_ms"]), 2) if b["latency_ms"] else None,
                        }
                    )
                per_turn_rows.extend(cell_per_turn)
                per_task_rows.extend(cell_per_task)

                cell_sec = time.perf_counter() - cell_t0
                print(
                    f"[DONE] {cfg.display_name} | N={catalog_size} | {strategy:16s} | "
                    f"unc={cell_summary['avg_uncached_prefill_tokens']:.0f} | "
                    f"hit={cell_summary['late_turn_cache_hit_rate']*100:.1f}% | "
                    f"acc={_fmt_opt(cell_summary['turn_acc'], '.3f')} | "
                    f"ttft={_fmt_opt(cell_summary['mean_ttft_ms'], '.1f')}ms | "
                    f"elapsed={cell_sec:.1f}s",
                    flush=True,
                )
                if on_cell_done is not None:
                    on_cell_done(cell_summary, cell_per_turn, cell_per_task)
    finally:
        if llm is not None:
            del llm
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    return summary_rows, per_turn_rows, per_task_rows


def run_benchmark(
    *,
    model_name: str | None = None,
    models: list[str] | None = None,
    catalog_sizes: list[int],
    strategies: list[StrategyName],
    num_tasks: int,
    turns_per_task: int = 10,
    min_turns: int | None = None,
    max_turns: int | None = None,
    tool_output_tokens: int = 400,
    retrieve_top_k: int = 3,
    retriever_mode: RetrieverMode = "oracle",
    jsonl_path: str | None = None,
    tools_jsonl_path: str | None = None,
    extra_tools_jsonl_path: str | None = None,
    mock: bool = False,
    mode: EvalMode | None = None,
    block_size: int = 16,
    max_model_len: int | None = None,
    gpu_memory_utilization: float = 0.90,
    enable_prefix_caching: bool = True,
    seed: int = 42,
    resume: bool = False,
    output_path: Path = Path("results/eval_results.json"),
    per_turn_output_path: Path | None = None,
    per_task_output_path: Path | None = None,
) -> list[dict[str, Any]]:
    effective_mode: EvalMode = mode if mode is not None else ("mock" if mock else "vllm")
    model_list = models if models else ([model_name] if model_name else ["Qwen/Qwen2.5-7B-Instruct"])
    pt_path = per_turn_output_path or output_path.with_name(f"{output_path.stem}_per_turn.json")
    ptask_path = per_task_output_path or output_path.with_name(f"{output_path.stem}_per_task.json")

    all_summary: list[dict[str, Any]] = []
    all_per_turn: list[dict[str, Any]] = []
    all_per_task: list[dict[str, Any]] = []
    completed_keys: set[tuple[str, int, str]] = set()

    if resume and output_path.is_file():
        all_summary = json.loads(output_path.read_text(encoding="utf-8"))
        for r in all_summary:
            completed_keys.add((r["model_alias"], int(r["catalog_size"]), r["strategy"]))
        if pt_path.is_file():
            all_per_turn = json.loads(pt_path.read_text(encoding="utf-8"))
        if ptask_path.is_file():
            all_per_task = json.loads(ptask_path.read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded {len(completed_keys)} completed cells from {output_path}", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _checkpoint(
        cell_summary: dict[str, Any],
        cell_per_turn: list[dict[str, Any]],
        cell_per_task: list[dict[str, Any]],
    ) -> None:
        all_summary.append(cell_summary)
        all_per_turn.extend(cell_per_turn)
        all_per_task.extend(cell_per_task)
        output_path.write_text(json.dumps(all_summary, indent=2), encoding="utf-8")
        pt_path.write_text(json.dumps(all_per_turn, indent=2), encoding="utf-8")
        ptask_path.write_text(json.dumps(all_per_task, indent=2), encoding="utf-8")

    for m in model_list:
        cfg = resolve_model_config(m)
        _evaluate_single_model(
            cfg=cfg,
            catalog_sizes=catalog_sizes,
            strategies=strategies,
            num_tasks=num_tasks,
            turns_per_task=turns_per_task,
            min_turns=min_turns,
            max_turns=max_turns,
            tool_output_tokens=tool_output_tokens,
            retrieve_top_k=retrieve_top_k,
            retriever_mode=retriever_mode,
            jsonl_path=jsonl_path,
            tools_jsonl_path=tools_jsonl_path,
            extra_tools_jsonl_path=extra_tools_jsonl_path,
            mode=effective_mode,
            block_size=block_size,
            max_model_len_override=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=enable_prefix_caching,
            seed=seed,
            completed_keys=completed_keys,
            on_cell_done=_checkpoint,
        )

    output_path.write_text(json.dumps(all_summary, indent=2), encoding="utf-8")
    pt_path.write_text(json.dumps(all_per_turn, indent=2), encoding="utf-8")
    ptask_path.write_text(json.dumps(all_per_task, indent=2), encoding="utf-8")

    _print_markdown_table(all_summary)
    return all_summary


def _fmt_opt(val: float | None, fmt: str) -> str:
    return "—" if val is None else format(val, fmt)


def _print_markdown_table(rows: list[dict[str, Any]]) -> None:
    header = (
        "| Model | N (Real%) | Strategy | Turns | Avg Prompt | Uncached Prefill | "
        "Late Hit | Inv/Task | Anth $/Task | Ovfl | Turn Acc | TTFT (ms) |"
    )
    sep = "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    print(header)
    print(sep)
    for r in rows:
        print(
            f"| {r['display_name']} | {r['catalog_size']} ({r['real_tool_pct']*100:.0f}%) | `{r['strategy']}` | "
            f"{r['avg_turns_per_task']:.1f} | {r['avg_prompt_tokens']:.0f} | "
            f"{r['avg_uncached_prefill_tokens']:.0f} | "
            f"{r['late_turn_cache_hit_rate'] * 100:.1f}% | "
            f"{r['invalidation_events_per_task']:.1f} | "
            f"${r['anthropic_equiv_cost_per_task_usd']:.4f} | "
            f"{r['context_overflow_rate'] * 100:.0f}% | "
            f"{_fmt_opt(r['turn_acc'], '.3f')} | {_fmt_opt(r['mean_ttft_ms'], '.1f')} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark 4 progressive tool-disclosure strategies across model families on real MCP schemas."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="One or more model IDs or aliases (e.g., qwen2.5-7b llama3.1-8b-ungated gemma2-9b-ungated gemma3-4b-ungated).",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="Single model ID (if --models not set).")
    parser.add_argument("--catalog-sizes", type=int, nargs="+", default=[20, 87, 300, 500, 1000])
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["frontload", "per_turn_replace", "system_mutate", "prefix_stable"],
    )
    parser.add_argument("--num-tasks", type=int, default=100)
    parser.add_argument("--turns-per-task", type=int, default=10)
    parser.add_argument("--min-turns", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--tool-output-tokens", type=int, default=400)
    parser.add_argument("--retrieve-top-k", type=int, default=3)
    parser.add_argument("--retriever", choices=["oracle", "bm25"], default="oracle")
    parser.add_argument("--jsonl-path", default="data/mcptoolbenchpp_tasks.jsonl")
    parser.add_argument("--tools-jsonl-path", default=None)
    parser.add_argument("--extra-tools-jsonl-path", default=None)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument(
        "--disable-prefix-caching",
        action="store_true",
        help="Causal control: disable vLLM automatic prefix caching (enable_prefix_caching=False).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["vllm", "tokenizer", "mock"], default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip cells already saved in --output.")
    parser.add_argument("--output", type=Path, default=Path("results/iclr_eval.json"))
    parser.add_argument("--per-turn-output", type=Path, default=None)
    parser.add_argument("--per-task-output", type=Path, default=None)
    args = parser.parse_args()

    run_benchmark(
        model_name=args.model,
        models=args.models,
        catalog_sizes=args.catalog_sizes,
        strategies=args.strategies,
        num_tasks=args.num_tasks,
        turns_per_task=args.turns_per_task,
        min_turns=args.min_turns,
        max_turns=args.max_turns,
        tool_output_tokens=args.tool_output_tokens,
        retrieve_top_k=args.retrieve_top_k,
        retriever_mode=args.retriever,
        jsonl_path=args.jsonl_path,
        tools_jsonl_path=args.tools_jsonl_path,
        extra_tools_jsonl_path=args.extra_tools_jsonl_path,
        mock=args.mock,
        mode=args.mode,
        block_size=args.block_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=not args.disable_prefix_caching,
        seed=args.seed,
        resume=args.resume,
        output_path=args.output,
        per_turn_output_path=args.per_turn_output,
        per_task_output_path=args.per_task_output,
    )


if __name__ == "__main__":
    main()
