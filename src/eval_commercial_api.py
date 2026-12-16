from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

# Allow running directly via `python src/eval_commercial_api.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark import (
    BM25ToolRetriever,
    RetrieverMode,
    load_mcptoolbench_or_synthetic,
    retrieve_tools_for_turn,
)
from eval_vllm import (
    _bootstrap_ci95,
    _evaluate_turn,
    _parse_tool_call,
    _percentile,
)
from strategies import ConversationBuilder, StrategyName

ProviderName = Literal["anthropic", "gemini"]

# Published per-1M-token USD pricing schedules (Dec 2026).
# Keys: base_in, cache_write_in, cache_read_in, out
MODEL_PRICING_PER_M: dict[str, dict[str, float]] = {
    # Anthropic Claude 5.5 / 4.x family
    "claude-haiku-5-5": {
        "base_in": 0.25,
        "cache_write_in": 0.3125,  # 1.25x
        "cache_read_in": 0.025,    # 0.10x
        "out": 1.25,
    },
    "claude-sonnet-5-5": {
        "base_in": 2.00,
        "cache_write_in": 2.50,    # 1.25x
        "cache_read_in": 0.10,     # 0.05x
        "out": 10.00,
    },
    "claude-haiku-4-5": {
        "base_in": 1.00,
        "cache_write_in": 1.25,
        "cache_read_in": 0.10,
        "out": 5.00,
    },
    "claude-sonnet-4-5": {
        "base_in": 3.00,
        "cache_write_in": 3.75,
        "cache_read_in": 0.30,
        "out": 15.00,
    },
    # Google Gemini 4 family (implicit caching only, 95% read discount, $0 write/storage surcharge)
    "gemini-4-neon": {
        "base_in": 3.00,
        "cache_write_in": 3.00,
        "cache_read_in": 0.15,     # 95% discount
        "out": 15.00,              # includes thoughtsTokenCount
    },
    "gemini-4-hydrogen": {
        "base_in": 1.50,
        "cache_write_in": 1.50,
        "cache_read_in": 0.075,    # 95% discount
        "out": 7.50,
    },
    "gemini-4-carbon": {
        "base_in": 4.00,
        "cache_write_in": 4.00,
        "cache_read_in": 0.20,     # 95% discount
        "out": 20.00,
    },
    # Google Gemini 3.x / 2.5 family
    "gemini-3.8-flash": {
        "base_in": 0.75,
        "cache_write_in": 0.75,
        "cache_read_in": 0.075,    # 90% discount
        "out": 3.75,
    },
    "gemini-3.5-flash-lite": {
        "base_in": 0.20,
        "cache_write_in": 0.20,
        "cache_read_in": 0.02,
        "out": 0.80,
    },
    "gemini-2.5-flash-lite": {
        "base_in": 0.10,
        "cache_write_in": 0.10,
        "cache_read_in": 0.025,    # 75% discount
        "out": 0.40,
    },
    "gemini-2.5-flash": {
        "base_in": 0.30,
        "cache_write_in": 0.30,
        "cache_read_in": 0.075,    # 75% discount
        "out": 2.50,
    },
}


def _get_pricing(model: str) -> dict[str, float]:
    if model in MODEL_PRICING_PER_M:
        return MODEL_PRICING_PER_M[model]
    for prefix, rates in MODEL_PRICING_PER_M.items():
        if model.startswith(prefix):
            return rates
    # Conservative fallback
    if "gemini" in model.lower():
        return MODEL_PRICING_PER_M["gemini-4-neon"]
    return MODEL_PRICING_PER_M["claude-sonnet-5-5"]


def build_anthropic_payload(
    messages: list[dict[str, str]],
    model: str,
    max_tokens: int = 256,
) -> dict[str, Any]:
    """Convert ConversationBuilder messages to Anthropic Messages API payload with optimal sliding-window cache_control.

    Places ephemeral cache breakpoints on:
      1. The system block
      2. The previous user turn (messages[-3], if present) so the growing history prefix hits cache
      3. The current user turn (messages[-1]) to write/extend the cache for the next turn
    This uses at most 3 of Anthropic's 4 allowed breakpoints and is identically fair to every strategy.
    """
    system_text = ""
    chat_msgs: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "system":
            system_text = m["content"]
        else:
            chat_msgs.append({"role": m["role"], "content": [{"type": "text", "text": m["content"]}]})

    if len(chat_msgs) >= 3:
        chat_msgs[-3]["content"][0]["cache_control"] = {"type": "ephemeral"}
    if chat_msgs:
        chat_msgs[-1]["content"][0]["cache_control"] = {"type": "ephemeral"}

    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "stream": True,
        "system": [
            {
                "type": "text",
                "text": system_text,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": chat_msgs,
    }
    # Claude 5.x models with adaptive thinking reject explicit temperature; set temperature=0 only on older 3.x/4.x.
    if not any(tag in model for tag in ("-5-", "-5.", "fable", "mythos")):
        payload["temperature"] = 0.0
    return payload


def build_gemini_payload(
    messages: list[dict[str, str]],
    model: str = "gemini-4-neon",
    max_tokens: int = 256,
    thinking_level: str | None = "LOW",
) -> dict[str, Any]:
    """Convert ConversationBuilder messages to Gemini generateContent REST payload (implicit caching enabled)."""
    system_text = ""
    contents: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "system":
            system_text = m["content"]
        else:
            role = "model" if m["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})

    is_gemini4 = model.startswith("gemini-4")
    # Gemini 4 counts internal thinking tokens toward maxOutputTokens, so ensure enough headroom for JSON output.
    effective_max_tokens = max(max_tokens, 2048) if is_gemini4 else max_tokens
    gen_cfg: dict[str, Any] = {
        "maxOutputTokens": effective_max_tokens,
    }
    if is_gemini4:
        # Gemini 4 ignores temperature/topP and accepts thinkingLevel in {LOW, MEDIUM, HIGH, XHIGH} (MINIMAL -> 400).
        if thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level.upper()}
    else:
        gen_cfg["temperature"] = 0.0

    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_text}]},
        "contents": contents,
        "generationConfig": gen_cfg,
    }
    return payload


def call_anthropic_stream(
    messages: list[dict[str, str]],
    model: str,
    api_key: str,
    max_tokens: int = 256,
    timeout_s: float = 120.0,
    max_retries: int = 4,
) -> dict[str, Any]:
    """Stream a single turn to Anthropic Messages API and return text, TTFT, total latency, and exact cache telemetry."""
    url = "https://api.anthropic.com/v1/messages"
    payload = build_anthropic_payload(messages, model=model, max_tokens=max_tokens)
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[str] = []
        usage: dict[str, int] = {
            "input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 0,
        }
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    evt = json.loads(data_str)
                    etype = evt.get("type")
                    if etype == "message_start":
                        u = evt.get("message", {}).get("usage", {})
                        for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"):
                            if k in u and u[k] is not None:
                                usage[k] = int(u[k])
                    elif etype == "content_block_delta":
                        delta = evt.get("delta", {})
                        if delta.get("type") == "text_delta":
                            text_piece = delta.get("text", "")
                            if text_piece:
                                if ttft_ms is None:
                                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                                chunks.append(text_piece)
                    elif etype == "message_delta":
                        u = evt.get("usage", {})
                        for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"):
                            if k in u and u[k] is not None:
                                usage[k] = int(u[k])
                    elif etype == "error":
                        raise RuntimeError(f"Anthropic SSE error: {evt}")

            total_ms = (time.perf_counter() - t0) * 1000.0
            total_prompt = (
                usage["input_tokens"]
                + usage["cache_creation_input_tokens"]
                + usage["cache_read_input_tokens"]
            )
            return {
                "text": "".join(chunks),
                "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
                "total_ms": total_ms,
                "prompt_tokens": total_prompt,
                "cache_read_tokens": usage["cache_read_input_tokens"],
                "cache_write_tokens": usage["cache_creation_input_tokens"],
                "uncached_base_tokens": usage["input_tokens"],
                "uncached_total_tokens": usage["input_tokens"] + usage["cache_creation_input_tokens"],
                "output_tokens": usage["output_tokens"],
            }
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            last_err = RuntimeError(f"HTTP {exc.code} from Anthropic: {err_body}")
            if exc.code in (429, 500, 502, 503, 529) and attempt + 1 < max_retries:
                time.sleep(min(20.0, 2.0 ** (attempt + 1)))
                continue
            raise last_err from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(20.0, 2.0 ** (attempt + 1)))
                continue
            raise

    raise RuntimeError(f"Anthropic request failed after {max_retries} attempts: {last_err}")


def call_gemini_stream(
    messages: list[dict[str, str]],
    model: str,
    api_key: str,
    max_tokens: int = 256,
    thinking_level: str | None = "LOW",
    timeout_s: float = 120.0,
    max_retries: int = 4,
) -> dict[str, Any]:
    """Stream a single turn to Gemini generateContent SSE API and return text, TTFT, and implicit cache telemetry."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
    payload = build_gemini_payload(
        messages,
        model=model,
        max_tokens=max_tokens,
        thinking_level=thinking_level,
    )
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "x-goog-api-key": api_key,
        "content-type": "application/json",
    }

    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[str] = []
        prompt_tokens = 0
        cached_tokens = 0
        output_tokens = 0
        thought_tokens = 0
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    evt = json.loads(data_str)
                    for cand in evt.get("candidates", []):
                        parts = cand.get("content", {}).get("parts", [])
                        for part in parts:
                            # Record TTFT on first streamed token (thought or text) to measure pure prefill TTFT cleanly
                            text_piece = part.get("text", "")
                            if text_piece:
                                if ttft_ms is None:
                                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                                if not part.get("thought"):
                                    chunks.append(text_piece)
                    um = evt.get("usageMetadata")
                    if um:
                        prompt_tokens = int(um.get("promptTokenCount", prompt_tokens) or 0)
                        cached_tokens = int(um.get("cachedContentTokenCount", cached_tokens) or 0)
                        output_tokens = int(um.get("candidatesTokenCount", output_tokens) or 0)
                        thought_tokens = int(um.get("thoughtsTokenCount", thought_tokens) or 0)

            total_ms = (time.perf_counter() - t0) * 1000.0
            uncached_tokens = max(0, prompt_tokens - cached_tokens)
            return {
                "text": "".join(chunks),
                "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
                "total_ms": total_ms,
                "prompt_tokens": prompt_tokens,
                "cache_read_tokens": cached_tokens,
                "cache_write_tokens": 0,
                "uncached_base_tokens": uncached_tokens,
                "uncached_total_tokens": uncached_tokens,
                "output_tokens": output_tokens + thought_tokens,
            }
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            last_err = RuntimeError(f"HTTP {exc.code} from Gemini: {err_body}")
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(min(20.0, 2.0 ** (attempt + 1)))
                continue
            raise last_err from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(20.0, 2.0 ** (attempt + 1)))
                continue
            raise

    raise RuntimeError(f"Gemini request failed after {max_retries} attempts: {last_err}")


def _dry_run_turn(messages: list[dict[str, str]], prev_full_text: str, gold_tool: str, gold_args: dict[str, Any]) -> dict[str, Any]:
    """Deterministic local dry-run simulating exact-prefix caching over serialized characters (~4 chars/tok)."""
    curr_text = "\n".join(f"{m['role']}:{m['content']}" for m in messages)
    limit = min(len(prev_full_text), len(curr_text))
    matched_chars = 0
    while matched_chars < limit and prev_full_text[matched_chars] == curr_text[matched_chars]:
        matched_chars += 1
    prompt_toks = max(1, len(curr_text) // 4)
    cached_toks = (matched_chars // 4) if prev_full_text else 0
    uncached_toks = max(0, prompt_toks - cached_toks)
    reply = json.dumps({"tool": gold_tool, "arguments": gold_args}, separators=(",", ":"))
    return {
        "text": reply,
        "ttft_ms": 0.0,
        "total_ms": 0.0,
        "prompt_tokens": prompt_toks,
        "cache_read_tokens": cached_toks,
        "cache_write_tokens": uncached_toks,
        "uncached_base_tokens": 0,
        "uncached_total_tokens": uncached_toks,
        "output_tokens": max(1, len(reply) // 4),
        "_full_text": curr_text,
    }


def compute_billed_cost_usd(
    model: str,
    uncached_base_tokens: int,
    cache_write_tokens: int,
    cache_read_tokens: int,
    output_tokens: int,
) -> float:
    rates = _get_pricing(model)
    return (
        uncached_base_tokens * rates["base_in"]
        + cache_write_tokens * rates["cache_write_in"]
        + cache_read_tokens * rates["cache_read_in"]
        + output_tokens * rates["out"]
    ) / 1_000_000.0


def run_commercial_validation(
    *,
    provider: ProviderName,
    model: str,
    catalog_size: int = 87,
    strategies: list[StrategyName] | None = None,
    num_tasks: int = 10,
    min_turns: int = 8,
    max_turns: int = 12,
    tool_output_tokens: int = 400,
    retrieve_top_k: int = 3,
    retriever_mode: RetrieverMode = "oracle",
    jsonl_path: str | None = "data/mcptoolbenchpp_tasks.jsonl",
    max_tokens: int = 256,
    thinking_level: str | None = "LOW",
    seed: int = 42,
    dry_run: bool = False,
    output_path: str | None = None,
    resume: bool = False,
    inter_turn_sleep_s: float = 0.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    strategies = strategies or ["frontload", "per_turn_replace", "system_mutate", "prefix_stable"]

    api_key = ""
    if not dry_run:
        if provider == "anthropic":
            api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY environment variable is required for --provider anthropic")
        elif provider == "gemini":
            api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is required for --provider gemini")

    catalog, tasks = load_mcptoolbench_or_synthetic(
        catalog_size=catalog_size,
        num_tasks=num_tasks,
        turns_per_task=max_turns,
        min_turns=min_turns,
        max_turns=max_turns,
        tool_output_tokens=tool_output_tokens,
        jsonl_path=jsonl_path,
        seed=seed,
    )
    bm25 = BM25ToolRetriever(catalog)
    real_tool_count = sum(1 for t in catalog if t.is_real)

    summary_rows: list[dict[str, Any]] = []
    per_turn_rows: list[dict[str, Any]] = []
    completed_strategies: set[str] = set()

    if resume and output_path and Path(output_path).is_file():
        summary_rows = json.loads(Path(output_path).read_text(encoding="utf-8"))
        completed_strategies = {r["strategy"] for r in summary_rows if r.get("model") == model}
        pt_file = Path(output_path).with_name(Path(output_path).stem + "_per_turn.json")
        if pt_file.is_file():
            per_turn_rows = json.loads(pt_file.read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded {len(completed_strategies)} completed strategies from {output_path}", flush=True)

    for strategy in strategies:
        if strategy in completed_strategies:
            print(f"[RESUME] Skipping {provider}/{model} {strategy}", flush=True)
            continue

        t_strat_start = time.perf_counter()
        ttfts_ms: list[float] = []
        totals_ms: list[float] = []
        per_task_uncached: list[float] = []
        per_task_cost: list[float] = []
        per_task_hit_rates: list[float] = []
        per_task_ttft: list[float] = []

        total_prompt = 0
        total_cache_read = 0
        total_cache_write = 0
        total_uncached_base = 0
        total_uncached = 0
        total_output = 0

        turns2p_prompt = 0
        turns2p_cache_read = 0
        late_prompt = 0
        late_cache_read = 0
        late_uncached = 0
        late_turns = 0
        invalidation_events = 0

        tool_matches = 0
        strict_tool_matches = 0
        arg_matches = 0
        turn_exact_matches = 0
        long_range_turns = 0
        long_range_tool_matches = 0
        long_range_arg_matches = 0
        total_turns = 0

        turn_buckets: dict[int, dict[str, list[float]]] = defaultdict(
            lambda: {"prompt": [], "cache_read": [], "uncached": [], "hit_rate": [], "ttft_ms": []}
        )

        for task_idx, task in enumerate(tasks):
            builder = ConversationBuilder(strategy=strategy, catalog=catalog, supports_system_role=True)
            prev_prompt_tokens = 0
            prev_dry_text = ""

            task_prompt = 0
            task_cache_read = 0
            task_uncached = 0
            task_cost = 0.0
            task_ttfts: list[float] = []

            for turn_idx, turn in enumerate(task.turns, start=1):
                total_turns += 1
                retrieved = retrieve_tools_for_turn(
                    catalog=catalog,
                    turn=turn,
                    top_k=retrieve_top_k,
                    mode=retriever_mode,
                    bm25=bm25,
                )
                messages = builder.prepare_turn(turn["user"], newly_retrieved_tools=retrieved)
                schema_age = builder.schema_age_turns(turn["gold_tool"])

                if dry_run:
                    res = _dry_run_turn(messages, prev_dry_text, turn["gold_tool"], turn["gold_args"])
                    prev_dry_text = res["_full_text"]
                elif provider == "anthropic":
                    res = call_anthropic_stream(messages, model=model, api_key=api_key, max_tokens=max_tokens)
                else:
                    res = call_gemini_stream(
                        messages,
                        model=model,
                        api_key=api_key,
                        max_tokens=max_tokens,
                        thinking_level=thinking_level,
                    )

                prompt_tok = int(res["prompt_tokens"])
                cache_read = int(res["cache_read_tokens"])
                cache_write = int(res["cache_write_tokens"])
                uncached_base = int(res["uncached_base_tokens"])
                uncached_tot = int(res["uncached_total_tokens"])
                out_tok = int(res["output_tokens"])
                ttft = float(res["ttft_ms"])
                tot_ms = float(res["total_ms"])

                turn_cost = compute_billed_cost_usd(
                    model=model,
                    uncached_base_tokens=uncached_base,
                    cache_write_tokens=cache_write,
                    cache_read_tokens=cache_read,
                    output_tokens=out_tok,
                )

                ttfts_ms.append(ttft)
                totals_ms.append(tot_ms)
                task_ttfts.append(ttft)

                total_prompt += prompt_tok
                total_cache_read += cache_read
                total_cache_write += cache_write
                total_uncached_base += uncached_base
                total_uncached += uncached_tot
                total_output += out_tok

                task_prompt += prompt_tok
                task_cache_read += cache_read
                task_uncached += uncached_tot
                task_cost += turn_cost

                if turn_idx >= 2:
                    turns2p_prompt += prompt_tok
                    turns2p_cache_read += cache_read
                    if prev_prompt_tokens > 0 and cache_read < int(0.5 * prev_prompt_tokens):
                        invalidation_events += 1

                if turn_idx >= 5:
                    late_turns += 1
                    late_prompt += prompt_tok
                    late_cache_read += cache_read
                    late_uncached += uncached_tot

                hit_rate_t = cache_read / max(1, prompt_tok)
                b = turn_buckets[turn_idx]
                b["prompt"].append(float(prompt_tok))
                b["cache_read"].append(float(cache_read))
                b["uncached"].append(float(uncached_tot))
                b["hit_rate"].append(hit_rate_t)
                b["ttft_ms"].append(ttft)

                pred_tool, pred_args = _parse_tool_call(res["text"])
                tool_ok, strict_ok, args_ok = _evaluate_turn(pred_tool, pred_args, turn)
                tool_matches += int(tool_ok)
                strict_tool_matches += int(strict_ok)
                arg_matches += int(args_ok)
                turn_exact_matches += int(tool_ok and args_ok)

                if schema_age is not None and schema_age >= 4:
                    long_range_turns += 1
                    long_range_tool_matches += int(tool_ok)
                    long_range_arg_matches += int(args_ok)

                # Feed back gold-canonicalized assistant reply + realistic MCP tool output
                canonical_reply = json.dumps(
                    {"tool": turn["gold_tool"], "arguments": turn["gold_args"]},
                    separators=(",", ":"),
                )
                builder.record_assistant_reply(
                    assistant_text=canonical_reply,
                    tool_name=turn["gold_tool"],
                    tool_output=turn.get("tool_output", ""),
                )
                prev_prompt_tokens = prompt_tok

                if inter_turn_sleep_s > 0 and not dry_run:
                    time.sleep(inter_turn_sleep_s)

            per_task_uncached.append(task_uncached / max(1, len(task.turns)))
            per_task_cost.append(task_cost)
            per_task_hit_rates.append(task_cache_read / max(1, task_prompt))
            per_task_ttft.append(statistics.mean(task_ttfts) if task_ttfts else 0.0)

            if not dry_run:
                print(
                    f"  [{provider}/{model}] {strategy:16s} task {task_idx + 1:02d}/{len(tasks):02d} "
                    f"cache_hit={task_cache_read / max(1, task_prompt) * 100:5.1f}% "
                    f"uncached={task_uncached / max(1, len(task.turns)):7.0f} "
                    f"ttft={statistics.mean(task_ttfts):6.0f}ms cost=${task_cost:.4f}",
                    flush=True,
                )

        uncached_ci = _bootstrap_ci95(per_task_uncached)
        cost_ci = _bootstrap_ci95(per_task_cost)
        hit_ci = _bootstrap_ci95(per_task_hit_rates)
        ttft_ci = _bootstrap_ci95(per_task_ttft)

        total_cost_usd = compute_billed_cost_usd(
            model=model,
            uncached_base_tokens=total_uncached_base,
            cache_write_tokens=total_cache_write,
            cache_read_tokens=total_cache_read,
            output_tokens=total_output,
        )

        row = {
            "provider": provider,
            "model": model,
            "mode": "dry_run" if dry_run else "live_api",
            "catalog_size": catalog_size,
            "real_tool_count": real_tool_count,
            "strategy": strategy,
            "retriever_mode": retriever_mode,
            "num_tasks": len(tasks),
            "avg_turns_per_task": round(total_turns / max(1, len(tasks)), 2),
            "tool_output_tokens": tool_output_tokens,
            "avg_prompt_tokens": round(total_prompt / max(1, total_turns), 2),
            "avg_cache_read_tokens": round(total_cache_read / max(1, total_turns), 2),
            "avg_cache_write_tokens": round(total_cache_write / max(1, total_turns), 2),
            "avg_uncached_input_tokens": round(total_uncached / max(1, total_turns), 2),
            "avg_uncached_ci95": [round(uncached_ci[0], 2), round(uncached_ci[1], 2)],
            "avg_output_tokens": round(total_output / max(1, total_turns), 2),
            "cache_hit_rate": round(total_cache_read / max(1, total_prompt), 4),
            "cache_hit_rate_ci95": [round(hit_ci[0], 4), round(hit_ci[1], 4)],
            "turns2plus_cache_hit_rate": round(turns2p_cache_read / max(1, turns2p_prompt), 4),
            "late_turn_cache_hit_rate": round(late_cache_read / max(1, late_prompt), 4),
            "late_turn_avg_uncached_tokens": round(late_uncached / max(1, late_turns), 2),
            "invalidation_events_per_task": round(invalidation_events / max(1, len(tasks)), 2),
            "avg_ttft_ms": round(statistics.mean(ttfts_ms), 2) if ttfts_ms else 0.0,
            "avg_ttft_ci95_ms": [round(ttft_ci[0], 2), round(ttft_ci[1], 2)],
            "p50_ttft_ms": round(_percentile(ttfts_ms, 0.50), 2),
            "p95_ttft_ms": round(_percentile(ttfts_ms, 0.95), 2),
            "avg_total_latency_ms": round(statistics.mean(totals_ms), 2) if totals_ms else 0.0,
            "billed_cost_usd_per_task": round(total_cost_usd / max(1, len(tasks)), 5),
            "billed_cost_usd_ci95": [round(cost_ci[0], 5), round(cost_ci[1], 5)],
            "total_billed_cost_usd": round(total_cost_usd, 5),
            "tool_accuracy": round(tool_matches / max(1, total_turns), 4),
            "strict_tool_accuracy": round(strict_tool_matches / max(1, total_turns), 4),
            "arg_accuracy": round(arg_matches / max(1, total_turns), 4),
            "turn_exact_match": round(turn_exact_matches / max(1, total_turns), 4),
            "long_range_turns": long_range_turns,
            "long_range_tool_accuracy": round(long_range_tool_matches / max(1, long_range_turns), 4)
            if long_range_turns
            else None,
            "long_range_arg_accuracy": round(long_range_arg_matches / max(1, long_range_turns), 4)
            if long_range_turns
            else None,
            "elapsed_s": round(time.perf_counter() - t_strat_start, 2),
        }
        summary_rows.append(row)

        for turn_idx in sorted(turn_buckets.keys()):
            b = turn_buckets[turn_idx]
            per_turn_rows.append(
                {
                    "provider": provider,
                    "model": model,
                    "catalog_size": catalog_size,
                    "strategy": strategy,
                    "turn": turn_idx,
                    "num_samples": len(b["prompt"]),
                    "avg_prompt_tokens": round(statistics.mean(b["prompt"]), 2),
                    "avg_cache_read_tokens": round(statistics.mean(b["cache_read"]), 2),
                    "avg_uncached_input_tokens": round(statistics.mean(b["uncached"]), 2),
                    "avg_cache_hit_rate": round(statistics.mean(b["hit_rate"]), 4),
                    "avg_ttft_ms": round(statistics.mean(b["ttft_ms"]), 2),
                }
            )

        print(
            f"[DONE] {provider}/{model} N={catalog_size} {strategy:16s} | "
            f"prompt={row['avg_prompt_tokens']:7.0f} cache_read={row['avg_cache_read_tokens']:7.0f} "
            f"uncached={row['avg_uncached_input_tokens']:6.0f} late_hit={row['late_turn_cache_hit_rate']*100:5.1f}% "
            f"inv={row['invalidation_events_per_task']:4.1f} ttft={row['avg_ttft_ms']:6.0f}ms "
            f"tool_acc={row['tool_accuracy']*100:5.1f}% cost=${row['billed_cost_usd_per_task']:.4f}/task "
            f"({row['elapsed_s']:.1f}s)",
            flush=True,
        )

        if output_path:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
            pt_out = out.with_name(out.stem + "_per_turn.json")
            pt_out.write_text(json.dumps(per_turn_rows, indent=2), encoding="utf-8")

    return summary_rows, per_turn_rows


def _print_table(rows: list[dict[str, Any]]) -> None:
    headers = [
        "Provider",
        "Model",
        "Strategy",
        "Prompt",
        "CacheRead",
        "Uncached",
        "Hit%",
        "LateHit%",
        "Inv/T",
        "TTFT(ms)",
        "ToolAcc",
        "$/Task",
    ]
    print(" | ".join(f"{h:>10}" for h in headers))
    print("-" * (len(headers) * 13))
    for r in rows:
        vals = [
            r["provider"],
            r["model"][:16],
            r["strategy"][:14],
            f"{r['avg_prompt_tokens']:.0f}",
            f"{r['avg_cache_read_tokens']:.0f}",
            f"{r['avg_uncached_input_tokens']:.0f}",
            f"{r['cache_hit_rate'] * 100:.1f}%",
            f"{r['late_turn_cache_hit_rate'] * 100:.1f}%",
            f"{r['invalidation_events_per_task']:.1f}",
            f"{r['avg_ttft_ms']:.0f}",
            f"{r['tool_accuracy'] * 100:.1f}%",
            f"${r['billed_cost_usd_per_task']:.4f}",
        ]
        print(" | ".join(f"{v:>10}" for v in vals))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate prefix-stable progressive tool disclosure on commercial prompt-cached APIs (Claude / Gemini)."
    )
    parser.add_argument("--provider", choices=["anthropic", "gemini"], required=True)
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model ID (defaults: claude-haiku-5-5 for anthropic, gemini-4-neon for gemini).",
    )
    parser.add_argument(
        "--thinking-level",
        type=str,
        default="LOW",
        choices=["LOW", "MEDIUM", "HIGH", "XHIGH"],
        help="Gemini 4 thinking level (default: LOW for fast, economical JSON tool calls).",
    )
    parser.add_argument("--catalog-size", type=int, default=87)
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["frontload", "per_turn_replace", "system_mutate", "prefix_stable"],
        choices=["frontload", "per_turn_replace", "system_mutate", "prefix_stable"],
    )
    parser.add_argument("--num-tasks", type=int, default=10)
    parser.add_argument("--min-turns", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--tool-output-tokens", type=int, default=400)
    parser.add_argument("--retrieve-top-k", type=int, default=3)
    parser.add_argument("--retriever", choices=["oracle", "bm25"], default="oracle")
    parser.add_argument("--jsonl-path", type=str, default="data/mcptoolbenchpp_tasks.jsonl")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Run deterministic local dry-run without API calls.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output JSON.")
    parser.add_argument("--inter-turn-sleep", type=float, default=0.0)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    model = args.model or ("claude-haiku-5-5" if args.provider == "anthropic" else "gemini-4-neon")
    rows, _ = run_commercial_validation(
        provider=args.provider,
        model=model,
        catalog_size=args.catalog_size,
        strategies=args.strategies,
        num_tasks=args.num_tasks,
        min_turns=args.min_turns,
        max_turns=args.max_turns,
        tool_output_tokens=args.tool_output_tokens,
        retrieve_top_k=args.retrieve_top_k,
        retriever_mode=args.retriever,
        jsonl_path=args.jsonl_path,
        max_tokens=args.max_tokens,
        thinking_level=args.thinking_level,
        seed=args.seed,
        dry_run=args.dry_run,
        output_path=args.output,
        resume=args.resume,
        inter_turn_sleep_s=args.inter_turn_sleep,
    )
    _print_table(rows)


if __name__ == "__main__":
    main()
