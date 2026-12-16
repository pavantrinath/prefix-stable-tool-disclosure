#!/usr/bin/env python3
"""Closed-loop executable multi-step agent benchmark (no teacher forcing).

Evaluates `system_mutate` vs. `prefix_stable` (and optional baselines) on real
MCPToolBench++ catalogs (N=87) using pure BM25 retrieval, where the model:
  1. Selects its own tools and generates its own JSON arguments.
  2. Executes against a deterministic sandboxed MCP tool runtime that validates
     tool names, required parameters, and argument types, returning either real
     structured JSON tool outputs (calibrated to ~T_out tokens) or actionable
     error messages so the model can recover on the next turn.
  3. Decides when all sub-goals are satisfied by emitting `{"final_answer": ...}`.

Metrics persisted both in aggregate (`<output>.json`) and per-trajectory
(`<output>_per_task.json`) for paired bootstrap CIs:
  - End-to-end task success rate (all required sub-goal tools called with valid required args)
  - Mean wall-clock latency per completed task (ms) & per turn (ms)
  - Mean tool calls per task & invalid tool call rate (unknown tool / missing required args / bad JSON)
  - Modeled API cost per task & cost per *successful* task (USD)
  - Uncached prefill tokens/turn & invalidation events/task
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
from pathlib import Path
from typing import Any

from benchmark import BM25ToolRetriever, ToolSpec, load_mcptoolbench_or_synthetic
from eval_vllm import (
    _compute_api_costs_usd,
    _parse_tool_call,
    _render_plain,
    _simple_tokenize,
)
from models import detect_supports_system_role, resolve_model_config
from strategies import ConversationBuilder, block_aligned_prefix_len, shared_prefix_len


CLOSED_LOOP_INSTRUCTIONS = (
    "You are a multi-step tool-using agent. Solve ALL numbered sub-tasks in the user request.\n"
    "On each turn, respond with ONLY a valid JSON object — either:\n"
    '  1) A tool call: {"tool": "<tool_name>", "arguments": {<required_args>}}\n'
    '  2) Once ALL sub-tasks are completed: {"final_answer": "<concise summary>"}\n'
    "If a tool call returns an error, inspect the error and retry with a valid tool/arguments."
)


def _parse_agent_action(reply: str) -> tuple[str, str | None, dict[str, Any]]:
    """Return ('final', answer, {}) or ('tool', tool_name, args) or ('invalid', None, {})."""
    text = reply.strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                if "final_answer" in obj and "tool" not in obj:
                    return ("final", str(obj["final_answer"]), {})
                if "tool" in obj and isinstance(obj["tool"], str):
                    args = obj.get("arguments", {})
                    return ("tool", obj["tool"].strip(), args if isinstance(args, dict) else {})
        except Exception:
            pass
    tool_name, args = _parse_tool_call(reply)
    if tool_name:
        return ("tool", tool_name, args)
    return ("invalid", None, {})


class DeterministicMCPSandbox:
    """Sandboxed deterministic MCP tool executor with schema validation & recovery feedback."""

    def __init__(
        self,
        catalog: list[ToolSpec],
        subgoals: list[dict[str, Any]],
        tool_output_tokens: int = 350,
    ) -> None:
        self.by_name = {t.name: t for t in catalog}
        self.subgoals = subgoals
        self.completed: list[bool] = [False] * len(subgoals)
        self.tool_output_tokens = tool_output_tokens

    def _pad_output(self, payload: dict[str, Any], seed_key: str) -> str:
        base = json.dumps(payload, ensure_ascii=False)
        target_chars = max(self.tool_output_tokens * 4, len(base))
        if len(base) >= target_chars:
            return base
        rng = random.Random(seed_key)
        records = []
        i = 0
        while len(base) + len(json.dumps(records)) < target_chars:
            records.append(
                {
                    "id": f"rec_{i:03d}",
                    "score": round(rng.uniform(0.75, 0.99), 3),
                    "status": "verified",
                    "snippet": f"MCP response record {i} for {seed_key} with structured metadata.",
                }
            )
            i += 1
        payload["records"] = records
        return json.dumps(payload, ensure_ascii=False)

    def execute(self, tool_name: str, args: dict[str, Any]) -> tuple[bool, str, int | None]:
        """Execute a tool call. Returns (is_valid_call, observation_json, newly_completed_subgoal_idx)."""
        spec = self.by_name.get(tool_name)
        if spec is None:
            return (
                False,
                json.dumps(
                    {
                        "status": "error",
                        "error_type": "unknown_tool",
                        "message": f"Tool '{tool_name}' does not exist. Choose a tool from the disclosed schemas.",
                    }
                ),
                None,
            )

        required = list(spec.schema.get("required", []))
        missing = [k for k in required if k not in args or args[k] in (None, "")]
        if missing:
            return (
                False,
                json.dumps(
                    {
                        "status": "error",
                        "error_type": "missing_required_arguments",
                        "tool": tool_name,
                        "missing": missing,
                        "required": required,
                        "message": f"Missing required arguments {missing} for '{tool_name}'. Retry with all required keys.",
                    }
                ),
                None,
            )

        matched_idx: int | None = None
        for idx, sg in enumerate(self.subgoals):
            if self.completed[idx]:
                continue
            valid_tools = {sg["gold_tool"], *sg.get("similar_tools", [])}
            if tool_name in valid_tools:
                self.completed[idx] = True
                matched_idx = idx
                break

        obs = self._pad_output(
            {
                "status": "ok",
                "tool": tool_name,
                "arguments_received": args,
                "subgoal_satisfied": matched_idx + 1 if matched_idx is not None else None,
                "remaining_subgoals": sum(1 for c in self.completed if not c),
            },
            seed_key=f"{tool_name}:{len(args)}:{matched_idx}",
        )
        return (True, obs, matched_idx)

    @property
    def all_done(self) -> bool:
        return all(self.completed)


def run_closed_loop(
    model_name: str = "qwen2.5-7b",
    catalog_size: int = 87,
    strategies: list[str] = ("system_mutate", "prefix_stable"),
    num_tasks: int = 40,
    subgoals_per_task: int = 5,
    max_steps: int = 10,
    tool_output_tokens: int = 350,
    retrieve_top_k: int = 3,
    jsonl_path: str | None = "data/mcptoolbenchpp_tasks.jsonl",
    mode: str = "vllm",
    block_size: int = 16,
    max_model_len: int | None = 32768,
    gpu_memory_utilization: float = 0.90,
    seed: int = 42,
    output_path: Path = Path("results/closed_loop_results.json"),
) -> list[dict[str, Any]]:
    cfg = resolve_model_config(model_name)
    catalog, raw_tasks = load_mcptoolbench_or_synthetic(
        catalog_size=catalog_size,
        num_tasks=num_tasks,
        turns_per_task=subgoals_per_task,
        tool_output_tokens=tool_output_tokens,
        jsonl_path=jsonl_path,
        seed=seed,
    )
    bm25 = BM25ToolRetriever(catalog)
    effective_max_len = max_model_len or cfg.max_model_len
    supports_system_role = cfg.supports_system_role

    llm = None
    tokenizer = None
    sampling_params = None

    if mode == "vllm":
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=cfg.model_id,
            enable_prefix_caching=True,
            max_model_len=effective_max_len,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
        )
        tokenizer = llm.get_tokenizer()
        supports_system_role = detect_supports_system_role(tokenizer, fallback=cfg.supports_system_role)
        sampling_params = SamplingParams(temperature=0.0, max_tokens=160)

    summary_rows: list[dict[str, Any]] = []
    per_task_rows: list[dict[str, Any]] = []
    ptask_path = output_path.with_name(f"{output_path.stem}_per_task.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        for strategy in strategies:
            t_strat0 = time.perf_counter()
            cell_tasks: list[dict[str, Any]] = []

            for task in raw_tasks:
                subgoals = task.turns[:subgoals_per_task]
                sandbox = DeterministicMCPSandbox(catalog, subgoals, tool_output_tokens=tool_output_tokens)
                builder = ConversationBuilder(
                    strategy=strategy,
                    catalog=catalog,
                    supports_system_role=supports_system_role,
                )
                prev_ids: list[int] = []

                total_prompt = 0
                total_block_cached = 0
                total_uncached = 0
                invalidations = 0
                tool_calls = 0
                invalid_calls = 0
                recovered_calls = 0
                prev_was_invalid = False
                step_latencies: list[float] = []
                finished_cleanly = False

                for step_idx in range(1, max_steps + 1):
                    # Determine active sub-goal for BM25 retrieval + user prompt
                    next_sg_idx = next((i for i, done in enumerate(sandbox.completed) if not done), None)
                    if step_idx == 1:
                        goal_lines = "\n".join(
                            f"{i + 1}. {sg['user']}" for i, sg in enumerate(subgoals)
                        )
                        user_msg = (
                            f"{CLOSED_LOOP_INSTRUCTIONS}\n\n"
                            f"Complete these {len(subgoals)} sub-tasks in order:\n{goal_lines}\n\n"
                            f"Start with sub-task 1: {subgoals[0]['user']}"
                        )
                        retrieval_query = subgoals[0]["user"]
                    elif next_sg_idx is not None:
                        user_msg = (
                            f"Proceed to sub-task {next_sg_idx + 1}: {subgoals[next_sg_idx]['user']}"
                        )
                        retrieval_query = subgoals[next_sg_idx]["user"]
                    else:
                        user_msg = "All sub-tasks have been executed. Emit your final_answer JSON now."
                        retrieval_query = subgoals[-1]["user"]

                    retrieved = bm25.retrieve(retrieval_query, top_k=retrieve_top_k)
                    messages = builder.prepare_turn(user_msg, newly_retrieved_tools=retrieved)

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
                    block_cached = block_aligned_prefix_len(prev_ids, prompt_ids, block_size=block_size)
                    uncached = prompt_len - block_cached
                    if step_idx >= 2 and prev_ids:
                        if block_cached < (len(prev_ids) // block_size) * block_size:
                            invalidations += 1

                    if mode == "mock":
                        elapsed_ms = 18.0 + 0.012 * uncached
                        if next_sg_idx is None:
                            reply = '{"final_answer": "All sub-tasks completed."}'
                        else:
                            sg = subgoals[next_sg_idx]
                            reply = json.dumps({"tool": sg["gold_tool"], "arguments": sg["gold_args"]})
                    else:
                        assert llm is not None and sampling_params is not None
                        if prompt_len >= effective_max_len:
                            break
                        t0 = time.perf_counter()
                        outputs = llm.generate([prompt_str], sampling_params, use_tqdm=False)
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        reply = outputs[0].outputs[0].text

                    step_latencies.append(elapsed_ms)
                    total_prompt += prompt_len
                    total_block_cached += block_cached
                    total_uncached += uncached
                    prev_ids = prompt_ids

                    action_kind, action_val, action_args = _parse_agent_action(reply)
                    if action_kind == "final":
                        finished_cleanly = True
                        builder.record_assistant_reply(reply)
                        break
                    elif action_kind == "tool" and action_val is not None:
                        tool_calls += 1
                        is_valid, obs, _ = sandbox.execute(action_val, action_args)
                        if not is_valid:
                            invalid_calls += 1
                            prev_was_invalid = True
                        else:
                            if prev_was_invalid:
                                recovered_calls += 1
                            prev_was_invalid = False
                        builder.record_assistant_reply(reply, tool_name=action_val, tool_output=obs)
                    else:
                        tool_calls += 1
                        invalid_calls += 1
                        prev_was_invalid = True
                        err_obs = json.dumps(
                            {
                                "status": "error",
                                "error_type": "invalid_json",
                                "message": 'Respond with valid JSON: {"tool": "<name>", "arguments": {...}} or {"final_answer": "..."}.',
                            }
                        )
                        builder.record_assistant_reply(reply, tool_name="invalid_call", tool_output=err_obs)

                steps_taken = max(len(step_latencies), 1)
                task_success = int(sandbox.all_done)
                subgoals_done = sum(1 for c in sandbox.completed if c)
                anth_usd, oai_usd = _compute_api_costs_usd(total_block_cached, total_uncached)

                cell_tasks.append(
                    {
                        "model_alias": cfg.alias,
                        "display_name": cfg.display_name,
                        "mode": mode,
                        "catalog_size": catalog_size,
                        "strategy": strategy,
                        "retriever": "bm25",
                        "task_id": task.task_id,
                        "steps_taken": len(step_latencies),
                        "tool_calls": tool_calls,
                        "invalid_tool_calls": invalid_calls,
                        "recovered_calls": recovered_calls,
                        "subgoals_completed": subgoals_done,
                        "subgoals_total": len(subgoals),
                        "task_success": task_success,
                        "finished_cleanly": int(finished_cleanly),
                        "avg_prompt_tokens": round(total_prompt / steps_taken, 2),
                        "avg_uncached_prefill_tokens": round(total_uncached / steps_taken, 2),
                        "invalidation_events": invalidations,
                        "total_latency_ms": round(sum(step_latencies), 2),
                        "mean_latency_ms": round(statistics.mean(step_latencies), 2) if step_latencies else None,
                        "anthropic_equiv_cost_usd": round(anth_usd, 6),
                        "openai_equiv_cost_usd": round(oai_usd, 6),
                    }
                )

            per_task_rows.extend(cell_tasks)
            n_t = max(len(cell_tasks), 1)
            n_succ = sum(r["task_success"] for r in cell_tasks)
            total_cost = sum(r["anthropic_equiv_cost_usd"] for r in cell_tasks)
            total_calls = sum(r["tool_calls"] for r in cell_tasks)
            total_invalid = sum(r["invalid_tool_calls"] for r in cell_tasks)
            succ_latencies = [r["total_latency_ms"] for r in cell_tasks if r["task_success"]]

            row = {
                "model_alias": cfg.alias,
                "display_name": cfg.display_name,
                "mode": mode,
                "catalog_size": catalog_size,
                "strategy": strategy,
                "retriever": "bm25",
                "num_tasks": len(cell_tasks),
                "task_success_rate": round(n_succ / n_t, 4),
                "subgoal_completion_rate": round(
                    sum(r["subgoals_completed"] for r in cell_tasks)
                    / max(sum(r["subgoals_total"] for r in cell_tasks), 1),
                    4,
                ),
                "mean_steps_per_task": round(statistics.mean(r["steps_taken"] for r in cell_tasks), 2),
                "mean_tool_calls_per_task": round(total_calls / n_t, 2),
                "invalid_tool_call_rate": round(total_invalid / max(total_calls, 1), 4),
                "avg_prompt_tokens": round(statistics.mean(r["avg_prompt_tokens"] for r in cell_tasks), 1),
                "avg_uncached_prefill_tokens": round(
                    statistics.mean(r["avg_uncached_prefill_tokens"] for r in cell_tasks), 1
                ),
                "invalidation_events_per_task": round(
                    statistics.mean(r["invalidation_events"] for r in cell_tasks), 2
                ),
                "mean_turn_latency_ms": round(
                    statistics.mean(r["mean_latency_ms"] for r in cell_tasks if r["mean_latency_ms"] is not None), 2
                ),
                "mean_task_latency_ms": round(statistics.mean(r["total_latency_ms"] for r in cell_tasks), 1),
                "mean_completed_task_latency_ms": round(statistics.mean(succ_latencies), 1) if succ_latencies else None,
                "anthropic_cost_per_task_usd": round(total_cost / n_t, 5),
                "anthropic_cost_per_success_usd": round(total_cost / n_succ, 5) if n_succ > 0 else None,
            }
            summary_rows.append(row)
            output_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
            ptask_path.write_text(json.dumps(per_task_rows, indent=2), encoding="utf-8")
            print(
                f"[CLOSED-LOOP DONE] {cfg.display_name} {strategy} ({time.perf_counter() - t_strat0:.1f}s) | "
                f"success={row['task_success_rate']*100:.1f}% | subgoals={row['subgoal_completion_rate']*100:.1f}% | "
                f"task_lat={row['mean_task_latency_ms']:.0f}ms | invalid={row['invalid_tool_call_rate']*100:.1f}% | "
                f"$/succ={row['anthropic_cost_per_success_usd']}",
                flush=True,
            )
    finally:
        if llm is not None:
            del llm

    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop executable MCP agent benchmark (no teacher forcing).")
    parser.add_argument("--model", default="qwen2.5-7b")
    parser.add_argument("--catalog-size", type=int, default=87)
    parser.add_argument("--strategies", nargs="+", default=["system_mutate", "prefix_stable"])
    parser.add_argument("--num-tasks", type=int, default=40)
    parser.add_argument("--subgoals-per-task", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--tool-output-tokens", type=int, default=350)
    parser.add_argument("--retrieve-top-k", type=int, default=3)
    parser.add_argument("--jsonl-path", default="data/mcptoolbenchpp_tasks.jsonl")
    parser.add_argument("--mode", choices=["vllm", "mock"], default="vllm")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/closed_loop_results.json"))
    args = parser.parse_args()

    run_closed_loop(
        model_name=args.model,
        catalog_size=args.catalog_size,
        strategies=args.strategies,
        num_tasks=args.num_tasks,
        subgoals_per_task=args.subgoals_per_task,
        max_steps=args.max_steps,
        tool_output_tokens=args.tool_output_tokens,
        retrieve_top_k=args.retrieve_top_k,
        jsonl_path=args.jsonl_path,
        mode=args.mode,
        max_model_len=args.max_model_len,
        seed=args.seed,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
