# Prefix-Stable Progressive Tool Disclosure

Research codebase and **ICLR 2027 Workshop** draft comparing three multi-turn tool-disclosure strategies for MCP LLM agents across scaling tool catalogs ($N \in \{20, 87, 300, 500\}$), **multiple open model families** (`Qwen2.5-7B-Instruct`, `Llama-3.1-8B-Instruct`, `Gemma-2-9B-IT`, `Gemma-3-4B-IT`), and **8–12 turn trajectories with realistic MCP tool output histories**:

1. **`frontload`** — All $N$ tool JSON schemas placed in the system prompt upfront. Preserves prefix caching after turn 1, but incurs massive cold-start prefill, high KV-cache memory pressure, and context-window overflow at large $N$.
2. **`system_mutate`** — Standard progressive disclosure: compact catalog upfront, newly discovered tool schemas injected into the **system prompt** mid-trajectory. Every new disclosure mutates the prefix *before* the conversation history, invalidating the KV cache across all accumulated multi-turn tool outputs.
3. **`prefix_stable`** — Append-only progressive disclosure: strictly immutable system prompt (or folded turn-0 prefix for Gemma-2) across all turns; newly discovered tool schemas are appended inline in the current turn, achieving near-100% PagedAttention block-aligned KV prefix reuse across 8–12 turns.

## Repository Layout
- `data/mcptoolbenchpp_tools.jsonl` & `data/mcptoolbenchpp_tasks.jsonl` — Canonical JSONL export of **MCPToolBench++** (6 domains: `browser`, `filesystem`, `finance`, `map`, `pay`, `search`; 87 real MCP tool schemas, 1,449 English tasks).
- `scripts/prepare_mcptoolbench.py` — Reproducibly downloads/converts upstream `mcp-tool-bench/MCPToolBenchPP` into canonical JSONL.
- `src/benchmark.py` — Real MCPToolBench++ JSONL/JSON loader, 8–12 turn cross-domain trajectory composer, domain-authentic MCP tool output generator, and oracle / BM25 retrievers.
- `src/models.py` — Multi-family model registry (`qwen2.5-7b`, `llama3.1-8b`, `gemma2-9b`, `gemma3-4b`, plus ungated mirrors) with automatic `system`-role chat-template detection.
- `src/strategies.py` — `ConversationBuilder` with realistic tool-output history tracking, Gemma-2 system-role folding, and PagedAttention block-aligned ($B=16$) KV prefix hit metrics.
- `src/eval_vllm.py` — Unified evaluation harness supporting `--mode vllm` (GPU), `--mode tokenizer` (exact HF tokenizer/chat-template KV-cache eval on CPU), and `--mode mock` (offline CI dry-run).
- `notebooks/colab_iclr_eval.ipynb` — End-to-end Google Colab Pro (A100 / L4) runner for multi-family vLLM experiments.
- `scripts/generate_paper_assets.py` — Auto-generates publication PDF figures, LaTeX tables, and prose metric macros from result JSONs.
- `paper/main.tex` — 4-page ICLR 2027 Workshop manuscript (`make -C paper` builds `paper/main.pdf`).

## Quickstart

### 1. Unit & Integration Tests (CPU)
```bash
python3 -m pytest tests/ -v
```

### 2. Exact Real-Tokenizer Multi-Family KV-Cache Sweep (CPU, No GPU Required)
```bash
python3 src/eval_vllm.py \
  --mode tokenizer \
  --models qwen2.5-7b llama3.1-8b-ungated gemma2-9b-ungated gemma3-4b-ungated \
  --jsonl-path data/mcptoolbenchpp_tasks.jsonl \
  --catalog-sizes 20 87 300 500 \
  --num-tasks 25 --min-turns 8 --max-turns 12 --tool-output-tokens 400 \
  --output results/tokenizer_exact_main.json
```

### 3. Full GPU vLLM Evaluation (Google Colab Pro A100 / L4 — Resumable)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pavantrinath/prefix-stable-tool-disclosure/blob/main/notebooks/colab_iclr_eval.ipynb)

`src/eval_vllm.py` prints live progress and checkpoints to disk after every `(model, N, strategy)` cell; pass `--resume` to continue after a disconnect without losing completed work.

### 4. Headless Cloud GPU Runner on Modal (Close Your Laptop!)
Run all 3 model families (`Qwen2.5-7B`, `Llama-3.1-8B`, `Gemma-3-4B`) + ablations + concurrent vLLM serving **in parallel on A100-40GB GPUs** (~35–45 min total, detached from your laptop):
```bash
pip install modal
modal run --detach scripts/run_modal_vllm.py
modal volume get pstd-iclr-results / results/
```

Once `results/gpu_vllm_main.json` is generated:
```bash
python3 scripts/generate_paper_assets.py \
  --main-results results/gpu_vllm_main.json \
  --per-turn-results results/gpu_vllm_main_per_turn.json \
  --ablation-glob 'results/gpu_ablation_toolout_*.json'
make -C paper pdf
```
