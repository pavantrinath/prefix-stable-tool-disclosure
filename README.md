# Prefix-Stable Progressive Tool Disclosure

Weekend-1 experimental harness comparing **three tool-disclosure strategies** for multi-turn MCP LLM agents across scaling tool catalogs ($N \in \{20, 100, 500, 1000+\}$):

1. **`frontload`** — All $N$ tool JSON schemas placed in the system prompt upfront.
2. **`system_mutate`** — Standard progressive disclosure: compact catalog upfront, newly discovered tool schemas injected into the **system prompt** mid-trajectory (invalidates the KV prefix cache).
3. **`prefix_stable`** — Append-only progressive disclosure: immutable system prompt across all turns; newly discovered tool schemas appended as structured blocks in the tool-response turn (preserves the KV prefix cache).

## Metrics
- **Accuracy:** Tool name match, required-argument match, multi-turn task success.
- **Systems / Efficiency:** TTFT (mean / p95 ms), shared KV-prefix token ratio, uncached prefill tokens, total prompt tokens.

## Quick Local CPU Sanity Check
```bash
python -m pytest tests/ -v
python src/eval_vllm.py --mock --catalog-sizes 20 100 500 --num-tasks 10
```

## Run on Google Colab Pro (1x A100 / L4)
Open `notebooks/colab_smoke_test.ipynb` in Google Colab with an **A100** or **L4** runtime and run all cells.
