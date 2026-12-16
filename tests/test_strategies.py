from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmark import (
    BM25ToolRetriever,
    build_synthetic_catalog,
    build_synthetic_tasks,
    load_mcptoolbench_or_synthetic,
)
from eval_vllm import _render_plain, _simple_tokenize, run_benchmark
from models import resolve_model_config
from strategies import ConversationBuilder, block_aligned_prefix_len, shared_prefix_len

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_TASKS_JSONL = REPO_ROOT / "data" / "mcptoolbenchpp_tasks.jsonl"


def test_prefix_stable_preserves_kv_prefix_while_system_mutate_invalidates() -> None:
    catalog = build_synthetic_catalog(num_tools=100, seed=0)
    tasks = build_synthetic_tasks(catalog, num_tasks=1, turns_per_task=10, tool_output_tokens=400, seed=0)
    task = tasks[0]

    mut_builder = ConversationBuilder(strategy="system_mutate", catalog=catalog)
    stable_builder = ConversationBuilder(strategy="prefix_stable", catalog=catalog)

    mut_prev: list[int] = []
    stable_prev: list[int] = []
    mut_hits: list[int] = []
    stable_hits: list[int] = []

    mut_uncached: list[int] = []
    stable_uncached: list[int] = []

    for turn in task.turns:
        m_msgs = mut_builder.prepare_turn(turn["user"], [turn["gold_tool"]])
        s_msgs = stable_builder.prepare_turn(turn["user"], [turn["gold_tool"]])

        m_ids = _simple_tokenize(_render_plain(m_msgs))
        s_ids = _simple_tokenize(_render_plain(s_msgs))

        if mut_prev:
            m_hit = shared_prefix_len(mut_prev, m_ids)
            s_hit = shared_prefix_len(stable_prev, s_ids)
            mut_hits.append(m_hit)
            stable_hits.append(s_hit)
            mut_uncached.append(len(m_ids) - m_hit)
            stable_uncached.append(len(s_ids) - s_hit)

        mut_builder.record_assistant_reply(
            '{"tool": "ok", "arguments": {}}',
            tool_name=turn["gold_tool"],
            tool_output=turn["tool_output"],
        )
        stable_builder.record_assistant_reply(
            '{"tool": "ok", "arguments": {}}',
            tool_name=turn["gold_tool"],
            tool_output=turn["tool_output"],
        )
        mut_prev = m_ids
        stable_prev = s_ids

    # Across all 9 subsequent turns (turns 2..10), prefix_stable grows its cached prefix monotonically
    # while system_mutate invalidates all accumulated tool-output history on every new tool disclosure.
    assert len(stable_hits) == 9
    for idx in range(len(stable_hits)):
        assert stable_hits[idx] > mut_hits[idx]
    for idx in range(1, len(stable_hits)):
        assert stable_hits[idx] > stable_hits[idx - 1]
    # By turn 10, realistic tool-output history amplifies the gap substantially (>2x cached prefix, >4x less uncached prefill)
    assert stable_hits[-1] > 2.0 * mut_hits[-1]
    assert mut_uncached[-1] > 4.0 * stable_uncached[-1]


def test_gemma2_folded_system_role_preserves_prefix_stability() -> None:
    """Models without native system role (e.g. Gemma-2) still enforce prefix stability when folded."""
    catalog = build_synthetic_catalog(num_tools=50, seed=1)
    tasks = build_synthetic_tasks(catalog, num_tasks=1, turns_per_task=8, tool_output_tokens=300, seed=1)
    task = tasks[0]

    mut_b = ConversationBuilder(strategy="system_mutate", catalog=catalog, supports_system_role=False)
    stable_b = ConversationBuilder(strategy="prefix_stable", catalog=catalog, supports_system_role=False)

    m_prev: list[int] = []
    s_prev: list[int] = []
    for step, turn in enumerate(task.turns):
        m_msgs = mut_b.prepare_turn(turn["user"], [turn["gold_tool"]])
        s_msgs = stable_b.prepare_turn(turn["user"], [turn["gold_tool"]])

        # Strictly alternating user/assistant, NO system role message!
        for msgs in (m_msgs, s_msgs):
            assert all(m["role"] != "system" for m in msgs)
            expected_roles = ["user" if i % 2 == 0 else "assistant" for i in range(len(msgs))]
            assert [m["role"] for m in msgs] == expected_roles

        m_ids = _simple_tokenize(_render_plain(m_msgs))
        s_ids = _simple_tokenize(_render_plain(s_msgs))
        if step > 0:
            assert block_aligned_prefix_len(s_prev, s_ids, 16) > block_aligned_prefix_len(m_prev, m_ids, 16)

        mut_b.record_assistant_reply('{"tool": "ok", "arguments": {}}', turn["gold_tool"], turn["tool_output"])
        stable_b.record_assistant_reply('{"tool": "ok", "arguments": {}}', turn["gold_tool"], turn["tool_output"])
        m_prev, s_prev = m_ids, s_ids


def test_real_mcptoolbench_jsonl_loading_and_8_to_12_turns() -> None:
    assert REAL_TASKS_JSONL.is_file(), f"Missing real MCPToolBench++ JSONL: {REAL_TASKS_JSONL}"
    catalog, tasks = load_mcptoolbench_or_synthetic(
        catalog_size=87,
        num_tasks=10,
        min_turns=8,
        max_turns=12,
        tool_output_tokens=400,
        jsonl_path=REAL_TASKS_JSONL,
        seed=42,
    )
    assert len(catalog) == 87
    assert all(t.is_real for t in catalog)
    assert len(tasks) == 10
    assert all(t.source == "mcptoolbenchpp" for t in tasks)
    turn_counts = [len(t.turns) for t in tasks]
    assert min(turn_counts) >= 8 and max(turn_counts) <= 12
    # Every turn has a realistic non-empty MCP tool output payload and its gold tool exists in catalog
    cat_names = {t.name for t in catalog}
    for task in tasks:
        for turn in task.turns:
            assert turn["gold_tool"] in cat_names
            assert len(turn["tool_output"]) > 400


def test_raw_embedded_mcptoolbench_jsonl_format(tmp_path: Path) -> None:
    """Verify loader handles single-file raw MCPToolBench++ JSONL with embedded tools + function_call_label."""
    sample_row = {
        "uuid": "test-uuid-1",
        "category": "finance",
        "call_type": "single",
        "tools": [
            {
                "name": "get_stock_price_global_market",
                "description": "Fetch live stock quote for global equities.",
                "input_schema": {
                    "type": "object",
                    "properties": {"symbol_list": {"type": "array"}, "market": {"type": "string"}},
                    "required": ["symbol_list", "market"],
                },
            }
        ],
        "query": "What is the current share price of Tesla?",
        "function_call_label": [
            {
                "name": "get_stock_price_global_market",
                "step": "1",
                "mcp_server": "finance-agent-mcp-server",
                "similar_tools": [],
                "input": {"symbol_list": ["TSLA"], "market": "US"},
            }
        ],
    }
    raw_file = tmp_path / "raw_mcp.jsonl"
    raw_file.write_text(json.dumps(sample_row) + "\n", encoding="utf-8")

    catalog, tasks = load_mcptoolbench_or_synthetic(
        catalog_size=10,
        num_tasks=2,
        turns_per_task=4,
        tool_output_tokens=200,
        jsonl_path=raw_file,
    )
    assert len(catalog) == 10
    assert catalog[0].name == "get_stock_price_global_market"
    assert catalog[0].is_real is True
    assert tasks[0].turns[0]["gold_tool"] == "get_stock_price_global_market"
    assert tasks[0].turns[0]["gold_args"] == {"symbol_list": ["TSLA"], "market": "US"}


def test_bm25_retriever_finds_relevant_real_tool() -> None:
    catalog, _ = load_mcptoolbench_or_synthetic(
        catalog_size=87,
        num_tasks=2,
        turns_per_task=8,
        jsonl_path=REAL_TASKS_JSONL,
    )
    bm25 = BM25ToolRetriever(catalog)
    top3 = bm25.retrieve("What is the current stock price of Tesla in the US market?", top_k=3)
    assert "get_stock_price_global_market" in top3


def test_model_registry_covers_multiple_families() -> None:
    qwen = resolve_model_config("qwen2.5-7b")
    llama = resolve_model_config("llama3.1-8b-ungated")
    gemma2 = resolve_model_config("gemma2-9b-ungated")
    gemma3 = resolve_model_config("gemma3-4b-ungated")
    assert len({qwen.family, llama.family, gemma2.family, gemma3.family}) == 4
    assert qwen.supports_system_role is True
    assert llama.supports_system_role is True
    assert gemma2.supports_system_role is False
    assert gemma3.supports_system_role is True


def test_mock_benchmark_runs_end_to_end(tmp_path: Path) -> None:
    out_file = tmp_path / "results.json"
    rows = run_benchmark(
        models=["qwen2.5-7b", "llama3.1-8b-ungated", "gemma2-9b-ungated"],
        catalog_sizes=[20, 87],
        strategies=["frontload", "system_mutate", "prefix_stable"],
        num_tasks=4,
        min_turns=8,
        max_turns=12,
        tool_output_tokens=400,
        retrieve_top_k=3,
        jsonl_path=str(REAL_TASKS_JSONL),
        mock=True,
        output_path=out_file,
    )
    assert out_file.is_file()
    assert (tmp_path / "results_per_turn.json").is_file()
    assert len(rows) == 3 * 2 * 3

    by_key = {(r["model_alias"], r["catalog_size"], r["strategy"]): r for r in rows}
    for alias in ["qwen2.5-7b", "llama3.1-8b-ungated", "gemma2-9b-ungated"]:
        ps = by_key[(alias, 87, "prefix_stable")]
        sm = by_key[(alias, 87, "system_mutate")]
        fl = by_key[(alias, 87, "frontload")]
        assert ps["avg_uncached_prefill_tokens"] < sm["avg_uncached_prefill_tokens"]
        assert ps["avg_uncached_prefill_tokens"] < fl["avg_uncached_prefill_tokens"]
        assert ps["block_aligned_cache_hit_rate"] > sm["block_aligned_cache_hit_rate"]


def test_generate_paper_assets_end_to_end(tmp_path: Path) -> None:
    import subprocess

    out_file = tmp_path / "main.json"
    run_benchmark(
        models=["qwen2.5-7b", "llama3.1-8b-ungated"],
        catalog_sizes=[20, 87],
        strategies=["frontload", "system_mutate", "prefix_stable"],
        num_tasks=3,
        turns_per_task=8,
        tool_output_tokens=400,
        retrieve_top_k=3,
        jsonl_path=str(REAL_TASKS_JSONL),
        mock=True,
        output_path=out_file,
    )
    paper_dir = tmp_path / "paper"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "generate_paper_assets.py"),
            "--main-results",
            str(out_file),
            "--per-turn-results",
            str(tmp_path / "main_per_turn.json"),
            "--ablation-glob",
            str(tmp_path / "nonexistent_*.json"),
            "--paper-dir",
            str(paper_dir),
        ],
        check=True,
    )
    assert (paper_dir / "figures" / "fig1_turn_invalidation.pdf").is_file()
    assert (paper_dir / "figures" / "fig2_scaling_and_ablation.pdf").is_file()
    assert (paper_dir / "tables" / "main_results.tex").is_file()
    assert (paper_dir / "tables" / "metrics_macros.tex").is_file()


def test_real_mcp_catalog_100_percent_real_up_to_n1000() -> None:
    """Verify 87 MCPToolBench++ + 1,200 MCP-Flow tools yield 100% real MCP schemas at N=1000."""
    catalog, tasks = load_mcptoolbench_or_synthetic(
        catalog_size=1000,
        num_tasks=5,
        min_turns=8,
        max_turns=12,
        tool_output_tokens=400,
        jsonl_path=REAL_TASKS_JSONL,
        seed=42,
    )
    assert len(catalog) == 1000
    assert all(t.is_real for t in catalog)
    assert len(tasks) == 5


def test_per_turn_replace_invalidates_more_than_prefix_stable_and_costs_more(tmp_path: Path) -> None:
    out_file = tmp_path / "four_strats.json"
    rows = run_benchmark(
        models=["qwen2.5-7b"],
        catalog_sizes=[87],
        strategies=["frontload", "per_turn_replace", "system_mutate", "prefix_stable"],
        num_tasks=6,
        min_turns=8,
        max_turns=12,
        tool_output_tokens=400,
        retrieve_top_k=3,
        jsonl_path=str(REAL_TASKS_JSONL),
        mock=True,
        output_path=out_file,
    )
    by_s = {r["strategy"]: r for r in rows}
    ps = by_s["prefix_stable"]
    ptr = by_s["per_turn_replace"]
    sm = by_s["system_mutate"]
    fl = by_s["frontload"]

    assert ps["invalidation_events_per_task"] == 0.0
    assert ptr["invalidation_events_per_task"] >= sm["invalidation_events_per_task"] > 0.0
    assert ps["avg_uncached_prefill_tokens"] < sm["avg_uncached_prefill_tokens"]
    assert ps["avg_uncached_prefill_tokens"] < ptr["avg_uncached_prefill_tokens"]
    assert ps["anthropic_equiv_cost_per_task_usd"] < ptr["anthropic_equiv_cost_per_task_usd"]
    assert ps["anthropic_equiv_cost_per_task_usd"] < sm["anthropic_equiv_cost_per_task_usd"]
    assert ps["anthropic_equiv_cost_per_task_usd"] < fl["anthropic_equiv_cost_per_task_usd"]
    assert len(ps["uncached_prefill_ci95"]) == 2
    assert ps["uncached_prefill_ci95"][0] <= ps["avg_uncached_prefill_tokens"] <= ps["uncached_prefill_ci95"][1]


def test_resume_skips_completed_cells(tmp_path: Path) -> None:
    out_file = tmp_path / "ckpt.json"
    rows1 = run_benchmark(
        models=["qwen2.5-7b"],
        catalog_sizes=[20],
        strategies=["frontload", "prefix_stable"],
        num_tasks=2,
        turns_per_task=4,
        tool_output_tokens=100,
        jsonl_path=str(REAL_TASKS_JSONL),
        mock=True,
        output_path=out_file,
    )
    assert len(rows1) == 2
    rows2 = run_benchmark(
        models=["qwen2.5-7b"],
        catalog_sizes=[20],
        strategies=["frontload", "system_mutate", "prefix_stable"],
        num_tasks=2,
        turns_per_task=4,
        tool_output_tokens=100,
        jsonl_path=str(REAL_TASKS_JSONL),
        mock=True,
        resume=True,
        output_path=out_file,
    )
    assert len(rows2) == 3
    assert {r["strategy"] for r in rows2} == {"frontload", "system_mutate", "prefix_stable"}


def test_commercial_api_payloads_and_dry_run(tmp_path: Path) -> None:
    from eval_commercial_api import (
        build_anthropic_payload,
        build_gemini_payload,
        run_commercial_validation,
    )

    sample_msgs = [
        {"role": "system", "content": "sys prompt"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "u3"},
    ]
    anth_p = build_anthropic_payload(sample_msgs, model="claude-haiku-5-5")
    assert "temperature" not in anth_p  # Claude 5.x rejects explicit temperature
    assert anth_p["system"][0]["cache_control"] == {"type": "ephemeral"}
    # Sliding window breakpoints on previous user turn (-3) and current user turn (-1)
    assert anth_p["messages"][-3]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert anth_p["messages"][-1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in anth_p["messages"][0]["content"][0]

    gem_p = build_gemini_payload(sample_msgs, model="gemini-4-neon", thinking_level="LOW")
    assert gem_p["systemInstruction"]["parts"][0]["text"] == "sys prompt"
    assert [c["role"] for c in gem_p["contents"]] == ["user", "model", "user", "model", "user"]
    assert gem_p["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "LOW"}
    assert "temperature" not in gem_p["generationConfig"]
    assert gem_p["generationConfig"]["maxOutputTokens"] >= 2048

    out_file = tmp_path / "commercial_dry.json"
    rows, per_turn = run_commercial_validation(
        provider="anthropic",
        model="claude-haiku-5-5",
        catalog_size=87,
        strategies=["frontload", "per_turn_replace", "system_mutate", "prefix_stable"],
        num_tasks=3,
        min_turns=8,
        max_turns=10,
        tool_output_tokens=400,
        jsonl_path=str(REAL_TASKS_JSONL),
        dry_run=True,
        output_path=str(out_file),
    )
    assert len(rows) == 4
    assert len(per_turn) > 0
    by_s = {r["strategy"]: r for r in rows}
    assert by_s["prefix_stable"]["invalidation_events_per_task"] == 0.0
    assert by_s["prefix_stable"]["avg_uncached_input_tokens"] < by_s["system_mutate"]["avg_uncached_input_tokens"]
    assert by_s["prefix_stable"]["billed_cost_usd_per_task"] < by_s["frontload"]["billed_cost_usd_per_task"]


def test_per_task_persistence_resume_and_paired_bootstrap(tmp_path: Path) -> None:
    import subprocess

    out_file = tmp_path / "paired_ckpt.json"
    ptask_file = tmp_path / "paired_ckpt_per_task.json"

    run_benchmark(
        models=["qwen2.5-7b"],
        catalog_sizes=[87],
        strategies=["system_mutate", "prefix_stable"],
        num_tasks=6,
        min_turns=8,
        max_turns=12,
        tool_output_tokens=400,
        jsonl_path=str(REAL_TASKS_JSONL),
        mock=True,
        output_path=out_file,
    )
    assert ptask_file.is_file()
    pt1 = json.loads(ptask_file.read_text(encoding="utf-8"))
    assert len(pt1) == 2 * 6
    required_keys = {
        "model_alias",
        "catalog_size",
        "strategy",
        "task_id",
        "avg_uncached_prefill_tokens",
        "anthropic_equiv_cost_usd",
        "mean_latency_ms",
        "tool_match_acc",
        "turn_acc",
        "long_range_turns",
        "long_range_matches",
    }
    assert required_keys.issubset(pt1[0].keys())

    # Resuming with an extra strategy preserves existing per-task records and appends new ones
    run_benchmark(
        models=["qwen2.5-7b"],
        catalog_sizes=[87],
        strategies=["frontload", "system_mutate", "prefix_stable"],
        num_tasks=6,
        min_turns=8,
        max_turns=12,
        tool_output_tokens=400,
        jsonl_path=str(REAL_TASKS_JSONL),
        mock=True,
        resume=True,
        output_path=out_file,
    )
    pt2 = json.loads(ptask_file.read_text(encoding="utf-8"))
    assert len(pt2) == 3 * 6

    paired_out = tmp_path / "paired_summary.json"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "paired_bootstrap.py"),
            str(ptask_file),
            "--n-resamples",
            "500",
            "--output",
            str(paired_out),
        ],
        check=True,
    )
    paired = json.loads(paired_out.read_text(encoding="utf-8"))
    ps_vs_sm = next(p for p in paired if p["treatment"] == "prefix_stable" and p["baseline"] == "system_mutate")
    assert ps_vs_sm["shared_tasks"] == 6
    unc = ps_vs_sm["metrics"]["avg_uncached_prefill_tokens"]
    assert unc["mean_diff"] < 0
    assert unc["diff_ci95"][1] < 0
    assert unc["p_value"] < 0.05


def test_closed_loop_sandbox_and_did_interaction(tmp_path: Path) -> None:
    from eval_closed_loop import run_closed_loop

    out_cl = tmp_path / "closed_loop.json"
    rows = run_closed_loop(
        model_name="qwen2.5-7b",
        catalog_size=87,
        strategies=["system_mutate", "prefix_stable"],
        num_tasks=4,
        subgoals_per_task=4,
        max_steps=8,
        tool_output_tokens=200,
        jsonl_path=str(REAL_TASKS_JSONL),
        mode="mock",
        output_path=out_cl,
    )
    assert len(rows) == 2
    assert (tmp_path / "closed_loop_per_task.json").is_file()
    by_s = {r["strategy"]: r for r in rows}
    assert by_s["prefix_stable"]["task_success_rate"] == 1.0
    assert by_s["prefix_stable"]["invalidation_events_per_task"] == 0.0
    assert by_s["prefix_stable"]["avg_uncached_prefill_tokens"] < by_s["system_mutate"]["avg_uncached_prefill_tokens"]
    assert by_s["prefix_stable"]["anthropic_cost_per_success_usd"] < by_s["system_mutate"]["anthropic_cost_per_success_usd"]

