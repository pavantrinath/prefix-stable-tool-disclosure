#!/usr/bin/env python3
"""Paired bootstrap 95% CIs and paired sign-flip permutation tests over per-trajectory records.

Reads one or more `*_per_task.json` files produced by `src/eval_vllm.py`, aligns identical
`task_id` trajectories across strategy pairs (default: `prefix_stable` vs `system_mutate`,
`per_turn_replace`, and `frontload`), and computes:
  - Paired mean difference (treatment - baseline) and relative % change
  - 95% paired percentile bootstrap confidence intervals (default 10,000 resamples)
  - Two-sided paired sign-flip permutation p-values (default 10,000 permutations)
  - Long-range schema recall (`age >= 4`) paired difference & pooled Wilson 95% CIs

Usage:
    python3 scripts/paired_bootstrap.py results/gpu_live/gpu_main_*_per_task.json \
        --output results/paired_ci_summary.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_METRICS: list[tuple[str, str]] = [
    ("avg_uncached_prefill_tokens", "Uncached Tok/Turn"),
    ("anthropic_equiv_cost_usd", "Modeled Cost ($/Task)"),
    ("mean_latency_ms", "Mean Latency (ms)"),
    ("turn12_latency_ms", "Turn-12 Latency (ms)"),
    ("tool_match_acc", "Tool Acc"),
    ("turn_acc", "Exact-Turn Acc"),
    ("long_range_acc", "Long-Range Acc (age>=4)"),
]

DEFAULT_PAIRS: list[tuple[str, str]] = [
    ("prefix_stable", "system_mutate"),
    ("prefix_stable", "per_turn_replace"),
    ("prefix_stable", "frontload"),
    ("system_mutate", "frontload"),
    ("per_turn_replace", "frontload"),
]


def _wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def paired_bootstrap_ci(
    treat_vals: list[float],
    base_vals: list[float],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired mean difference, relative % diff, 95% bootstrap CI, and sign-flip p-value."""
    n = len(treat_vals)
    if n == 0 or n != len(base_vals):
        raise ValueError("Paired lists must be non-empty and of equal length.")

    diffs = [t - b for t, b in zip(treat_vals, base_vals)]
    mean_treat = sum(treat_vals) / n
    mean_base = sum(base_vals) / n
    obs_diff = sum(diffs) / n
    rel_pct = ((mean_treat - mean_base) / mean_base * 100.0) if abs(mean_base) > 1e-12 else None

    if n == 1:
        return {
            "n_pairs": 1,
            "mean_treatment": round(mean_treat, 6),
            "mean_baseline": round(mean_base, 6),
            "mean_diff": round(obs_diff, 6),
            "diff_ci95": [round(obs_diff, 6), round(obs_diff, 6)],
            "rel_pct": round(rel_pct, 2) if rel_pct is not None else None,
            "rel_pct_ci95": [round(rel_pct, 2), round(rel_pct, 2)] if rel_pct is not None else None,
            "p_value": 1.0,
        }

    rng = random.Random(seed)
    boot_diffs: list[float] = []
    boot_rels: list[float] = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        s_t = sum(treat_vals[i] for i in idxs)
        s_b = sum(base_vals[i] for i in idxs)
        boot_diffs.append((s_t - s_b) / n)
        if abs(s_b) > 1e-12:
            boot_rels.append((s_t - s_b) / s_b * 100.0)

    boot_diffs.sort()
    lo_idx = int(0.025 * (n_resamples - 1))
    hi_idx = int(0.975 * (n_resamples - 1))
    diff_ci = [round(boot_diffs[lo_idx], 6), round(boot_diffs[hi_idx], 6)]

    rel_ci: list[float] | None = None
    if len(boot_rels) == n_resamples:
        boot_rels.sort()
        rel_ci = [round(boot_rels[lo_idx], 2), round(boot_rels[hi_idx], 2)]

    # Two-sided paired sign-flip permutation test
    perm_rng = random.Random(seed + 1)
    obs_abs = abs(obs_diff)
    extreme = 0
    for _ in range(n_resamples):
        s = 0.0
        for d in diffs:
            s += d if perm_rng.getrandbits(1) else -d
        if abs(s / n) >= obs_abs - 1e-12:
            extreme += 1
    p_val = (extreme + 1) / (n_resamples + 1)

    return {
        "n_pairs": n,
        "mean_treatment": round(mean_treat, 6),
        "mean_baseline": round(mean_base, 6),
        "mean_diff": round(obs_diff, 6),
        "diff_ci95": diff_ci,
        "rel_pct": round(rel_pct, 2) if rel_pct is not None else None,
        "rel_pct_ci95": rel_ci,
        "p_value": round(p_val, 6),
    }


def _extract_metric(row: dict[str, Any], metric: str) -> float | None:
    if metric == "long_range_acc":
        turns = row.get("long_range_turns")
        matches = row.get("long_range_matches")
        if turns is None or matches is None or turns <= 0:
            return None
        return float(matches) / float(turns)
    val = row.get(metric)
    return float(val) if val is not None else None


def compute_paired_summary(
    rows: list[dict[str, Any]],
    pairs: list[tuple[str, str]] = DEFAULT_PAIRS,
    metrics: list[tuple[str, str]] = DEFAULT_METRICS,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Group per-task records by (model_alias, catalog_size, enable_prefix_caching, retriever) and pair tasks."""
    grouped: dict[tuple[str, int, bool, str], dict[str, dict[str, dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    meta_map: dict[tuple[str, int, bool, str], dict[str, Any]] = {}

    for r in rows:
        key = (
            str(r["model_alias"]),
            int(r["catalog_size"]),
            bool(r.get("enable_prefix_caching", True)),
            str(r.get("retriever", "oracle")),
        )
        grouped[key][str(r["strategy"])][str(r["task_id"])] = r
        meta_map.setdefault(
            key,
            {
                "model_alias": key[0],
                "display_name": r.get("display_name", key[0]),
                "catalog_size": key[1],
                "enable_prefix_caching": key[2],
                "retriever": key[3],
                "mode": r.get("mode", "unknown"),
            },
        )

    results: list[dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        by_strat = grouped[key]
        meta = meta_map[key]
        for treat, base in pairs:
            if treat not in by_strat or base not in by_strat:
                continue
            shared_ids = sorted(set(by_strat[treat].keys()) & set(by_strat[base].keys()))
            if not shared_ids:
                continue
            entry: dict[str, Any] = {
                **meta,
                "treatment": treat,
                "baseline": base,
                "shared_tasks": len(shared_ids),
                "metrics": {},
            }
            for metric_key, _ in metrics:
                t_vals: list[float] = []
                b_vals: list[float] = []
                for tid in shared_ids:
                    tv = _extract_metric(by_strat[treat][tid], metric_key)
                    bv = _extract_metric(by_strat[base][tid], metric_key)
                    if tv is not None and bv is not None:
                        t_vals.append(tv)
                        b_vals.append(bv)
                if not t_vals:
                    continue
                stat = paired_bootstrap_ci(t_vals, b_vals, n_resamples=n_resamples, seed=seed)
                if metric_key == "long_range_acc":
                    t_k = sum(int(by_strat[treat][tid].get("long_range_matches") or 0) for tid in shared_ids)
                    t_n = sum(int(by_strat[treat][tid].get("long_range_turns") or 0) for tid in shared_ids)
                    b_k = sum(int(by_strat[base][tid].get("long_range_matches") or 0) for tid in shared_ids)
                    b_n = sum(int(by_strat[base][tid].get("long_range_turns") or 0) for tid in shared_ids)
                    stat["pooled_treatment"] = round(t_k / t_n, 4) if t_n else None
                    stat["pooled_treatment_wilson95"] = list(_wilson_ci95(t_k, t_n) or [])
                    stat["pooled_baseline"] = round(b_k / b_n, 4) if b_n else None
                    stat["pooled_baseline_wilson95"] = list(_wilson_ci95(b_k, b_n) or [])
                    stat["pooled_turns"] = t_n
                entry["metrics"][metric_key] = stat
            results.append(entry)
    return results


def _print_markdown(results: list[dict[str, Any]]) -> None:
    print("| Model | N | Cache | Pair (Treat vs Base) | Metric | n | Diff [95% CI] | Rel % [95% CI] | p-val |")
    print("| :--- | ---: | :---: | :--- | :--- | ---: | ---: | ---: | ---: |")
    for item in results:
        cache_lbl = "ON" if item["enable_prefix_caching"] else "OFF"
        pair_lbl = f"`{item['treatment']}` vs `{item['baseline']}`"
        for m_key, m_lbl in DEFAULT_METRICS:
            s = item["metrics"].get(m_key)
            if not s:
                continue
            d_lo, d_hi = s["diff_ci95"]
            if m_key in ("tool_match_acc", "turn_acc", "long_range_acc"):
                diff_str = f"{s['mean_diff']*100:+.2f}pp [{d_lo*100:+.2f}, {d_hi*100:+.2f}]"
            elif m_key == "anthropic_equiv_cost_usd":
                diff_str = f"{s['mean_diff']:+.4f} [{d_lo:+.4f}, {d_hi:+.4f}]"
            else:
                diff_str = f"{s['mean_diff']:+.1f} [{d_lo:+.1f}, {d_hi:+.1f}]"
            if s["rel_pct"] is not None and s["rel_pct_ci95"] is not None:
                r_lo, r_hi = s["rel_pct_ci95"]
                rel_str = f"{s['rel_pct']:+.1f}% [{r_lo:+.1f}, {r_hi:+.1f}]"
            else:
                rel_str = "—"
            p_str = "<0.0001" if s["p_value"] < 0.0001 else f"{s['p_value']:.4f}"
            print(
                f"| {item['display_name']} | {item['catalog_size']} | {cache_lbl} | {pair_lbl} | "
                f"{m_lbl} | {s['n_pairs']} | {diff_str} | {rel_str} | {p_str} |"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute paired bootstrap 95% CIs and permutation p-values from *_per_task.json files."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Paths or globs to *_per_task.json files produced by src/eval_vllm.py.",
    )
    parser.add_argument("--n-resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON path to save paired CI summary.")
    args = parser.parse_args()

    paths: list[Path] = []
    for pattern in args.inputs:
        matched = sorted(glob.glob(pattern))
        if matched:
            paths.extend(Path(p) for p in matched)
        else:
            p = Path(pattern)
            if p.is_file():
                paths.append(p)

    if not paths:
        raise SystemExit("No per-task JSON files matched the provided paths.")

    all_rows: list[dict[str, Any]] = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            all_rows.extend(data)

    summary = compute_paired_summary(all_rows, n_resamples=args.n_resamples, seed=args.seed)
    _print_markdown(summary)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved paired bootstrap summary ({len(summary)} comparisons) to {args.output}")


if __name__ == "__main__":
    main()
