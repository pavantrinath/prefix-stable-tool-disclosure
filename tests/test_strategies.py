from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmark import build_synthetic_catalog, build_synthetic_tasks
from eval_vllm import _render_plain, _simple_tokenize, run_benchmark
from strategies import ConversationBuilder, shared_prefix_len


def test_prefix_stable_preserves_kv_prefix_while_system_mutate_invalidates() -> None:
    catalog = build_synthetic_catalog(num_tools=100, seed=0)
    tasks = build_synthetic_tasks(catalog, num_tasks=1, turns_per_task=3, seed=0)
    task = tasks[0]

    mut_builder = ConversationBuilder(strategy="system_mutate", catalog=catalog)
    stable_builder = ConversationBuilder(strategy="prefix_stable", catalog=catalog)

    mut_prev: list[int] = []
    stable_prev: list[int] = []
    mut_hits: list[int] = []
    stable_hits: list[int] = []

    for turn in task.turns:
        m_msgs = mut_builder.prepare_turn(turn["user"], [turn["gold_tool"]])
        s_msgs = stable_builder.prepare_turn(turn["user"], [turn["gold_tool"]])

        m_ids = _simple_tokenize(_render_plain(m_msgs))
        s_ids = _simple_tokenize(_render_plain(s_msgs))

        if mut_prev:
            mut_hits.append(shared_prefix_len(mut_prev, m_ids))
            stable_hits.append(shared_prefix_len(stable_prev, s_ids))

        mut_builder.record_assistant_reply('{"tool": "ok", "arguments": {}}')
        stable_builder.record_assistant_reply('{"tool": "ok", "arguments": {}}')
        mut_prev = m_ids
        stable_prev = s_ids

    # On turn 2+, prefix_stable preserves the entire previous conversation prefix,
    # whereas system_mutate invalidates the KV cache right at the end of the system prompt.
    assert stable_hits[0] > mut_hits[0]
    assert stable_hits[1] > mut_hits[1]
    assert stable_hits[1] > stable_hits[0]  # grows monotonically with conversation history


def test_mock_benchmark_runs_end_to_end(tmp_path: Path) -> None:
    out_file = tmp_path / "results.json"
    rows = run_benchmark(
        model_name="mock",
        catalog_sizes=[20, 100],
        strategies=["frontload", "system_mutate", "prefix_stable"],
        num_tasks=5,
        turns_per_task=3,
        retrieve_top_k=2,
        jsonl_path=None,
        mock=True,
        output_path=out_file,
    )
    assert out_file.is_file()
    assert len(rows) == 6

    by_key = {(r["catalog_size"], r["strategy"]): r for r in rows}
    # At N=100, prefix_stable must have strictly fewer uncached prefill tokens than both frontload and system_mutate
    assert by_key[(100, "prefix_stable")]["avg_uncached_prefill_tokens"] < by_key[(100, "system_mutate")]["avg_uncached_prefill_tokens"]
    assert by_key[(100, "prefix_stable")]["avg_uncached_prefill_tokens"] < by_key[(100, "frontload")]["avg_uncached_prefill_tokens"]
