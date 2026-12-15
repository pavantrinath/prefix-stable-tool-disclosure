#!/usr/bin/env python3
"""Headless cloud-GPU runner on Modal (runs completely detached from your laptop!).

Launches all 3 model families (`qwen2.5-7b`, `llama3.1-8b-ungated`, `gemma3-4b-ungated`)
IN PARALLEL on separate A100-40GB GPUs with persistent Volume checkpointing (`--resume`),
finishing the entire 100-trajectory 4-strategy ICLR 2027 Workshop sweep in ~35-45 minutes.

Usage:
    pip install modal
    modal run --detach scripts/run_modal_vllm.py
    # Pull results back from Modal Volume anytime:
    modal volume get pstd-iclr-results / results/
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("prefix-stable-tool-disclosure-iclr")
vol = modal.Volume.from_name("pstd-iclr-results", create_if_missing=True)
hf_cache = modal.Volume.from_name("pstd-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm", "transformers", "jinja2", "huggingface_hub")
    .add_local_dir(REPO_ROOT / "src", remote_path="/workspace/src")
    .add_local_dir(REPO_ROOT / "data", remote_path="/workspace/data")
)


@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=4 * 3600,
    volumes={"/results": vol, "/root/.cache/huggingface": hf_cache},
)
def run_model_sweep(
    model_alias: str,
    catalog_sizes: list[int],
    num_tasks: int = 100,
    retriever: str = "oracle",
    tool_output_tokens: int = 400,
    tag: str = "main",
) -> str:
    out_file = f"/results/gpu_{tag}_{model_alias}_t{tool_output_tokens}_{retriever}.json"
    cmd = [
        "python",
        "/workspace/src/eval_vllm.py",
        "--mode",
        "vllm",
        "--models",
        model_alias,
        "--jsonl-path",
        "/workspace/data/mcptoolbenchpp_tasks.jsonl",
        "--catalog-sizes",
        *[str(n) for n in catalog_sizes],
        "--strategies",
        "frontload",
        "per_turn_replace",
        "system_mutate",
        "prefix_stable",
        "--num-tasks",
        str(num_tasks),
        "--min-turns",
        "8",
        "--max-turns",
        "12",
        "--tool-output-tokens",
        str(tool_output_tokens),
        "--retrieve-top-k",
        "3",
        "--retriever",
        retriever,
        "--max-model-len",
        "32768",
        "--resume",
        "--output",
        out_file,
    ]
    print(f"[MODAL] Launching: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd="/workspace", check=True)
    vol.commit()
    hf_cache.commit()
    return out_file


@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=2 * 3600,
    volumes={"/results": vol, "/root/.cache/huggingface": hf_cache},
)
def run_concurrent_bench(model_id: str = "Qwen/Qwen2.5-7B-Instruct", catalog_size: int = 87) -> str:
    import time
    import urllib.request

    out_file = "/results/gpu_concurrent_vllm.json"
    srv = subprocess.Popen(
        [
            "vllm",
            "serve",
            model_id,
            "--enable-prefix-caching",
            "--max-model-len",
            "32768",
            "--port",
            "8000",
        ]
    )
    try:
        for _ in range(150):
            try:
                urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2)
                print("[MODAL] vLLM server ready!", flush=True)
                break
            except Exception:
                time.sleep(2)
        else:
            raise RuntimeError("vLLM server did not become ready in 300s")

        subprocess.run(
            [
                "python",
                "/workspace/src/bench_concurrent_vllm.py",
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--model",
                model_id,
                "--catalog-size",
                str(catalog_size),
                "--concurrencies",
                "1",
                "4",
                "8",
                "16",
                "--output",
                out_file,
            ],
            cwd="/workspace",
            check=True,
        )
        vol.commit()
    finally:
        srv.terminate()
        srv.wait(timeout=30)
    return out_file


@app.function(image=image, volumes={"/results": vol})
def merge_main_results(files: list[str], merged_name: str = "gpu_vllm_main.json") -> None:
    vol.reload()
    summary, per_turn = [], []
    for f in files:
        p = Path(f)
        if p.is_file():
            summary.extend(json.loads(p.read_text(encoding="utf-8")))
            pt = p.with_name(f"{p.stem}_per_turn.json")
            if pt.is_file():
                per_turn.extend(json.loads(pt.read_text(encoding="utf-8")))
    out = Path("/results") / merged_name
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    out.with_name(f"{out.stem}_per_turn.json").write_text(json.dumps(per_turn, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[MODAL] Merged {len(summary)} summary rows and {len(per_turn)} per-turn rows into {out}", flush=True)


@app.local_entrypoint()
def main(
    num_tasks: int = 100,
    run_ablations: bool = True,
    run_concurrency: bool = True,
) -> None:
    # 1) Launch all 3 model families in parallel on 3 A100-40GB GPUs!
    main_handles = [
        run_model_sweep.spawn(m, [87, 300], num_tasks=num_tasks, retriever="oracle", tool_output_tokens=400, tag="main")
        for m in ["qwen2.5-7b", "llama3.1-8b-ungated", "gemma3-4b-ungated"]
    ]

    extra_handles = []
    if run_ablations:
        # 2) BM25 non-oracle retrieval ablation
        extra_handles.append(
            run_model_sweep.spawn("qwen2.5-7b", [87], num_tasks=50, retriever="bm25", tool_output_tokens=400, tag="bm25")
        )
        # 3) Tool-output history length ablation (0, 200, 400, 600)
        for tok in [0, 200, 400, 600]:
            extra_handles.append(
                run_model_sweep.spawn("qwen2.5-7b", [87], num_tasks=40, retriever="oracle", tool_output_tokens=tok, tag="ablation")
            )
    if run_concurrency:
        extra_handles.append(run_concurrent_bench.spawn("Qwen/Qwen2.5-7B-Instruct", 87))

    main_files = [h.get() for h in main_handles]
    merge_main_results.remote(main_files, "gpu_vllm_main.json")

    for h in extra_handles:
        print("[MODAL] Completed extra job:", h.get(), flush=True)

    print("[MODAL] All GPU sweeps complete! Download results with: modal volume get pstd-iclr-results / results/")
