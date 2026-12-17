#!/usr/bin/env python3
"""Generate publication-quality PDF figures, LaTeX tables, and prose metric macros from eval JSONs.

Supports all 4 strategies (`frontload`, `per_turn_replace`, `system_mutate`, `prefix_stable`),
100% real MCP catalogs up to N=1,000, API-equivalent cost metrics, and seamless population of
GPU vLLM TTFT / accuracy columns once GPU JSONs are supplied.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STRAT_ORDER = ["frontload", "per_turn_replace", "system_mutate", "prefix_stable"]

STRAT_META = {
    "frontload": {"label": "Frontload (all N)", "color": "#C44E52", "marker": "s", "ls": ":"},
    "per_turn_replace": {"label": "Per-Turn Replace", "color": "#8172B3", "marker": "D", "ls": "-."},
    "system_mutate": {"label": "System-Mutate (PD)", "color": "#DD8452", "marker": "^", "ls": "--"},
    "prefix_stable": {"label": "Prefix-Stable (ours)", "color": "#2B6CB0", "marker": "o", "ls": "-"},
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.0,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.0,
            "legend.fontsize": 7.6,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def _fmt_int(val: float | int | None) -> str:
    if val is None:
        return r"\pending"
    return f"{int(round(val)):,}"


def _fmt_pct(val: float | None, decimals: int = 1) -> str:
    if val is None:
        return r"\pending"
    return f"{val * 100:.{decimals}f}\\%"


def _fmt_ms(val: float | None) -> str:
    if val is None:
        return r"\pending"
    return f"{val:.1f}"


def _fmt_usd(val: float | None) -> str:
    if val is None:
        return r"\pending"
    return f"\\${val:.3f}"


def _plot_fig1_turn_invalidation(per_turn_rows: list[dict[str, Any]], out_path: Path, catalog_size: int = 87) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.05))

    models_present = list(dict.fromkeys(r["model_alias"] for r in per_turn_rows if r["catalog_size"] == catalog_size))
    primary = next((m for m in models_present if "qwen" in m), models_present[0])
    secondary = next((m for m in models_present if "llama" in m), models_present[1] if len(models_present) > 1 else None)

    for strat in STRAT_ORDER:
        meta = STRAT_META[strat]
        p_rows = sorted(
            [
                r
                for r in per_turn_rows
                if r["model_alias"] == primary and r["catalog_size"] == catalog_size and r["strategy"] == strat
            ],
            key=lambda x: x["turn_idx"],
        )
        if not p_rows:
            continue
        turns_t2 = [r["turn_idx"] for r in p_rows if r["turn_idx"] >= 2]
        unc_t2 = [r["mean_uncached_prefill_tokens"] / 1000.0 for r in p_rows if r["turn_idx"] >= 2]
        hit_t2 = [r["block_cache_hit_rate"] * 100.0 for r in p_rows if r["turn_idx"] >= 2]

        axes[0].plot(
            turns_t2,
            unc_t2,
            label=meta["label"],
            color=meta["color"],
            marker=meta["marker"],
            linestyle=meta["ls"],
            linewidth=1.7,
            markersize=3.8,
        )
        axes[1].plot(
            turns_t2,
            hit_t2,
            label=meta["label"],
            color=meta["color"],
            marker=meta["marker"],
            linestyle=meta["ls"],
            linewidth=1.7,
            markersize=3.8,
        )

        if secondary is not None and strat in {"system_mutate", "prefix_stable"}:
            s_rows = sorted(
                [
                    r
                    for r in per_turn_rows
                    if r["model_alias"] == secondary and r["catalog_size"] == catalog_size and r["strategy"] == strat
                ],
                key=lambda x: x["turn_idx"],
            )
            if s_rows:
                s_turns = [r["turn_idx"] for r in s_rows if r["turn_idx"] >= 2]
                s_unc = [r["mean_uncached_prefill_tokens"] / 1000.0 for r in s_rows if r["turn_idx"] >= 2]
                s_hit = [r["block_cache_hit_rate"] * 100.0 for r in s_rows if r["turn_idx"] >= 2]
                axes[0].plot(s_turns, s_unc, color=meta["color"], alpha=0.35, linestyle="-", linewidth=1.0)
                axes[1].plot(s_turns, s_hit, color=meta["color"], alpha=0.35, linestyle="-", linewidth=1.0)

    fl_t1 = [
        r["mean_uncached_prefill_tokens"]
        for r in per_turn_rows
        if r["model_alias"] == primary and r["catalog_size"] == catalog_size and r["strategy"] == "frontload" and r["turn_idx"] == 1
    ]
    ps_t1 = [
        r["mean_uncached_prefill_tokens"]
        for r in per_turn_rows
        if r["model_alias"] == primary and r["catalog_size"] == catalog_size and r["strategy"] == "prefix_stable" and r["turn_idx"] == 1
    ]
    if fl_t1 and ps_t1:
        axes[0].text(
            0.03,
            0.94,
            f"Turn-1 cold prefill:\nFrontload = {fl_t1[0]/1000:.1f}k\nPrefix-Stable = {ps_t1[0]/1000:.1f}k",
            transform=axes[0].transAxes,
            va="top",
            fontsize=6.9,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF8F0", "edgecolor": "#C44E52", "alpha": 0.9},
        )

    axes[0].set_title(f"(a) Uncached Prefill / Turn ($N={catalog_size}$ Real MCP)")
    axes[0].set_xlabel("Conversation Turn $t$ (Turns 2\u201312)")
    axes[0].set_ylabel("Uncached Prefill (k tok)")
    axes[0].set_xticks(range(2, 13, 2))

    axes[1].set_title("(b) Block-Aligned KV Hit Rate ($B=16$)")
    axes[1].set_xlabel("Conversation Turn $t$ (Turns 2\u201312)")
    axes[1].set_ylabel("KV Cache Hit Rate (%)")
    axes[1].set_xticks(range(2, 13, 2))
    axes[1].set_ylim(0, 103)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_fig2_scaling_and_ablation(
    summary_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.05))

    models_present = list(dict.fromkeys(r["model_alias"] for r in summary_rows))
    primary = next((m for m in models_present if "qwen" in m), models_present[0])

    # Panel A: 100% Real MCP Catalog Scaling (N=20..1000)
    for strat in STRAT_ORDER:
        meta = STRAT_META[strat]
        rows = sorted(
            [r for r in summary_rows if r["model_alias"] == primary and r["strategy"] == strat],
            key=lambda x: x["catalog_size"],
        )
        if not rows:
            continue
        xs = [r["catalog_size"] for r in rows]
        ys = [r["avg_uncached_prefill_tokens"] / 1000.0 for r in rows]
        axes[0].plot(
            xs,
            ys,
            label=meta["label"],
            color=meta["color"],
            marker=meta["marker"],
            linestyle=meta["ls"],
            linewidth=1.7,
            markersize=4.0,
        )

    axes[0].set_xscale("log")
    axes[0].set_title("(a) 100% Real MCP Scaling ($N=20\\to 1000$)")
    axes[0].set_xlabel("Real MCP Catalog Size $N$ (log scale)")
    axes[0].set_ylabel("Avg Uncached Prefill (k tok)")

    # Panel B: Tool-Output History Ablation (0 -> 600 tokens/turn)
    if ablation_rows:
        ab_model = next(
            (m for m in dict.fromkeys(r["model_alias"] for r in ablation_rows) if "qwen" in m),
            ablation_rows[0]["model_alias"],
        )
        for strat in STRAT_ORDER:
            meta = STRAT_META[strat]
            rows = sorted(
                [r for r in ablation_rows if r["model_alias"] == ab_model and r["strategy"] == strat],
                key=lambda x: x["tool_output_tokens"],
            )
            if not rows:
                continue
            xs = [r["tool_output_tokens"] for r in rows]
            ys = [r["avg_uncached_prefill_tokens"] / 1000.0 for r in rows]
            axes[1].plot(
                xs,
                ys,
                label=meta["label"],
                color=meta["color"],
                marker=meta["marker"],
                linestyle=meta["ls"],
                linewidth=1.7,
                markersize=4.0,
            )
        axes[1].set_title(r"(b) Tool-Output Ablation ($N=87$)")
        axes[1].set_xlabel(r"Tool Output Budget $T_{\mathrm{out}}$ (tok/turn)")
        axes[1].set_ylabel("Avg Uncached Prefill (k tok)")
    else:
        axes[1].text(0.5, 0.5, "No ablation data provided", ha="center", va="center")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _write_main_table(summary_rows: list[dict[str, Any]], out_path: Path) -> None:
    """Write Table 1: 4-strategy cross-model-family comparison at N=87 (100% real MCPToolBench++)."""
    preferred_order = [
        "qwen2.5-7b",
        "llama3.1-8b-ungated",
        "llama3.1-8b",
        "gemma2-9b-ungated",
        "gemma2-9b",
        "gemma3-4b-ungated",
        "gemma3-4b",
    ]
    present_aliases = list(dict.fromkeys(r["model_alias"] for r in summary_rows))
    ordered_aliases = [a for a in preferred_order if a in present_aliases]
    for a in present_aliases:
        if a not in ordered_aliases:
            ordered_aliases.append(a)

    seen_disp: set[str] = set()
    selected_aliases: list[str] = []
    for a in ordered_aliases:
        disp = next(r["display_name"] for r in summary_rows if r["model_alias"] == a)
        if disp not in seen_disp:
            seen_disp.add(disp)
            selected_aliases.append(a)

    by_key = {(r["model_alias"], r["catalog_size"], r["strategy"]): r for r in summary_rows}
    target_n = 87 if any(r["catalog_size"] == 87 for r in summary_rows) else sorted({r["catalog_size"] for r in summary_rows})[0]

    # When 3+ model families have executed GPU metrics, keep Table 1 clean (no pending placeholders)
    gpu_aliases = [
        a
        for a in selected_aliases
        if any(
            by_key.get((a, target_n, s), {}).get("mean_latency_ms") is not None
            for s in STRAT_ORDER
        )
    ]
    if len(gpu_aliases) >= 3:
        selected_aliases = gpu_aliases

    # Check which strategies exist
    strats_present = [s for s in STRAT_ORDER if any(r["strategy"] == s for r in summary_rows)]
    n_tasks = next((r["num_tasks"] for r in summary_rows if r["catalog_size"] == target_n), 25)
    has_partial_ovf = any(
        0.0 < by_key.get((a, target_n, s), {}).get("context_overflow_rate", 0.0) < 0.999
        and by_key.get((a, target_n, s), {}).get("mean_latency_ms") is not None
        for a in selected_aliases
        for s in strats_present
    )
    has_pending = any(
        by_key.get((a, target_n, s), {}).get("mean_latency_ms") is None
        and by_key.get((a, target_n, s), {}).get("mean_ttft_ms") is None
        and by_key.get((a, target_n, s), {}).get("context_overflow_rate", 0.0) < 0.999
        for a in selected_aliases
        for s in strats_present
    )

    n_models_word = {1: "one", 2: "two", 3: "three", 4: "four"}.get(len(selected_aliases), str(len(selected_aliases)))
    caption_notes: list[str] = []
    if has_partial_ovf:
        caption_notes.append(r"$^*$21\% of turns exceed 32{,}768 tokens and are excluded from latency")
    if has_pending:
        caption_notes.append(r"\pending{} = pending GPU run")
    note_suffix = f" ({'; '.join(caption_notes)})." if caption_notes else "."

    lines = [
        r"\begin{table}[t!]",
        r"\centering",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\setlength{\tabcolsep}{3.0pt}",
        rf"\caption{{Comparison of four disclosure strategies across {n_models_word} model families on MCPToolBench++ ($N={target_n}$, {n_tasks} trajectories, 8--12 turns, $T_{{\mathrm{{out}}}}=400$, $B=16$, 32{{,}}768-token context limit). "
        r"Left: tokenizer-derived KV estimates and modeled Anthropic-tier cost (\$3/1M, 1.25$\times$ write, 0.1$\times$ read). Right: measured A100-40GB vLLM V1 mean turn latency (ms) and Tool / Exact-Turn accuracy"
        + note_suffix
        + "}",
        r"\label{tab:main-results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l l r r r r r r | r r@{}}",
        r"\toprule",
        r"Model & Strategy & Prompt & Uncached & Late Hit & Inv. & API \$ & Ovfl & GPU Lat & Tool / Turn \\",
        r" & & (tok) & Prefill & ($t\ge 2$) & /Task & /Task & (\%) & (ms) & Acc (\%) \\",
        r"\midrule",
    ]

    strat_label = {
        "frontload": r"\texttt{frontload}",
        "per_turn_replace": r"\texttt{turn\_replace}",
        "system_mutate": r"\texttt{sys\_mutate}",
        "prefix_stable": r"\textbf{\texttt{pref\_stable}}",
    }

    for m_idx, alias in enumerate(selected_aliases):
        disp = next(r["display_name"] for r in summary_rows if r["model_alias"] == alias)
        short_disp = disp.replace("-Instruct", "").replace("-IT", "")
        for s_idx, strat in enumerate(strats_present):
            row = by_key.get((alias, target_n, strat))
            if row is None:
                continue
            m_cell = short_disp if s_idx == 0 else ""
            unc_str = _fmt_int(row["avg_uncached_prefill_tokens"])
            hit_str = _fmt_pct(row["late_turn_cache_hit_rate"])
            cost_str = _fmt_usd(row.get("anthropic_equiv_cost_per_task_usd"))
            ovf_rate = row.get("context_overflow_rate", 0.0)
            is_ovf = ovf_rate >= 0.999
            lat_val = row.get("mean_latency_ms") if row.get("mean_latency_ms") is not None else row.get("mean_ttft_ms")
            if is_ovf:
                lat_str = r"\textit{N/A (ovf)}"
                acc_str = r"\textit{N/A (ovf)}"
            else:
                lat_str = _fmt_ms(lat_val)
                if 0.0 < ovf_rate < 0.999 and lat_val is not None:
                    lat_str = f"{lat_str}$^*$"
                t_acc = row.get("tool_match_acc")
                e_acc = row.get("turn_acc")
                if t_acc is not None and e_acc is not None:
                    acc_str = f"{t_acc*100:.1f} / {e_acc*100:.1f}"
                elif e_acc is not None:
                    acc_str = _fmt_pct(e_acc)
                else:
                    acc_str = r"\pending{}"
            if strat == "prefix_stable":
                unc_str = rf"\textbf{{{unc_str}}}"
                hit_str = rf"\textbf{{{hit_str}}}"
                cost_str = rf"\textbf{{{cost_str}}}"
                if lat_val is not None and not is_ovf:
                    lat_str = rf"\textbf{{{lat_str}}}"
                if row.get("turn_acc") is not None and not is_ovf:
                    acc_str = rf"\textbf{{{acc_str}}}"
            lines.append(
                f"{m_cell} & {strat_label[strat]} & "
                f"{_fmt_int(row['avg_prompt_tokens'])} & {unc_str} & {hit_str} & "
                f"{row['invalidation_events_per_task']:.1f} & {cost_str} & "
                f"{ovf_rate*100:.0f}\\% & "
                f"{lat_str} & {acc_str} \\\\"
            )
        if m_idx < len(selected_aliases) - 1:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_ablation_table(ablation_rows: list[dict[str, Any]], out_path: Path) -> None:
    """Write Table 2: Tool-output history length ablation (0, 200, 400, 600 tok/turn)."""
    if not ablation_rows:
        return
    ab_model = next(
        (m for m in dict.fromkeys(r["model_alias"] for r in ablation_rows) if "qwen" in m),
        ablation_rows[0]["model_alias"],
    )
    disp = next(r["display_name"] for r in ablation_rows if r["model_alias"] == ab_model)
    toks = sorted({r["tool_output_tokens"] for r in ablation_rows if r["model_alias"] == ab_model})
    by_key = {(r["tool_output_tokens"], r["strategy"]): r for r in ablation_rows if r["model_alias"] == ab_model}

    lines = [
        r"\begin{table}[h!]",
        r"\centering",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{0.86}",
        r"\setlength{\tabcolsep}{3.8pt}",
        rf"\caption{{Tool-output history ablation on {disp} ($N=87$ real MCP tools, 8--12 turns). Realistic tool outputs sharply amplify KV-invalidation penalties for both \texttt{{turn\_replace}} and \texttt{{sys\_mutate}}.}}",
        r"\label{tab:ablation-toolout}",
        r"\begin{tabular}{@{}r r r r r r@{}}",
        r"\toprule",
        r"$T_{\mathrm{out}}$ & \texttt{turn\_rep} & \texttt{sys\_mut} & \texttt{pref\_stb} & Savings vs.\ SM & Late Hit (\texttt{SM}$\rightarrow$\texttt{PS}) \\",
        r"\midrule",
    ]
    for tok in toks:
        sm = by_key.get((tok, "system_mutate"))
        ps = by_key.get((tok, "prefix_stable"))
        ptr = by_key.get((tok, "per_turn_replace"))
        if sm is None or ps is None:
            continue
        red = (1.0 - ps["avg_uncached_prefill_tokens"] / max(sm["avg_uncached_prefill_tokens"], 1.0)) * 100.0
        ptr_str = _fmt_int(ptr["avg_uncached_prefill_tokens"]) if ptr else "—"
        lines.append(
            f"{tok} & {ptr_str} & {_fmt_int(sm['avg_uncached_prefill_tokens'])} & "
            rf"\textbf{{{_fmt_int(ps['avg_uncached_prefill_tokens'])}}} & "
            rf"\textbf{{-{red:.1f}\%}} & "
            f"{sm['late_turn_cache_hit_rate']*100:.1f}\\% $\\rightarrow$ "
            rf"\textbf{{{ps['late_turn_cache_hit_rate']*100:.1f}\%}} \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_metrics_macros(
    summary_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    macros: list[str] = ["% Auto-generated by scripts/generate_paper_assets.py — do not edit manually"]
    by_fam = {(r["model_family"], r["catalog_size"], r["strategy"]): r for r in summary_rows}

    for fam, prefix in [("qwen2.5", "Qwen"), ("llama3.1", "Llama"), ("gemma2", "GemmaTwo"), ("gemma3", "GemmaThree")]:
        sm87 = by_fam.get((fam, 87, "system_mutate"))
        ps87 = by_fam.get((fam, 87, "prefix_stable"))
        fl87 = by_fam.get((fam, 87, "frontload"))
        ptr87 = by_fam.get((fam, 87, "per_turn_replace"))
        if sm87 and ps87 and fl87:
            red_sm = (1.0 - ps87["avg_uncached_prefill_tokens"] / max(sm87["avg_uncached_prefill_tokens"], 1.0)) * 100.0
            red_fl = (1.0 - ps87["avg_uncached_prefill_tokens"] / max(fl87["avg_uncached_prefill_tokens"], 1.0)) * 100.0
            macros.append(rf"\newcommand{{\{prefix}UncachedSM}}{{{int(round(sm87['avg_uncached_prefill_tokens'])):,}}}")
            macros.append(rf"\newcommand{{\{prefix}UncachedPS}}{{{int(round(ps87['avg_uncached_prefill_tokens'])):,}}}")
            macros.append(rf"\newcommand{{\{prefix}UncachedFL}}{{{int(round(fl87['avg_uncached_prefill_tokens'])):,}}}")
            macros.append(rf"\newcommand{{\{prefix}RedVsSM}}{{{red_sm:.1f}\%}}")
            macros.append(rf"\newcommand{{\{prefix}RedVsFL}}{{{red_fl:.1f}\%}}")
            macros.append(rf"\newcommand{{\{prefix}LateHitSM}}{{{sm87['late_turn_cache_hit_rate']*100:.1f}\%}}")
            macros.append(rf"\newcommand{{\{prefix}LateHitPS}}{{{ps87['late_turn_cache_hit_rate']*100:.1f}\%}}")
            macros.append(rf"\newcommand{{\{prefix}InvPerTaskSM}}{{{sm87['invalidation_events_per_task']:.1f}}}")
            macros.append(rf"\newcommand{{\{prefix}OvflFL}}{{{fl87['context_overflow_rate']*100:.0f}\%}}")
            if sm87.get("anthropic_equiv_cost_per_task_usd") and ps87.get("anthropic_equiv_cost_per_task_usd"):
                cost_red_sm = (1.0 - ps87["anthropic_equiv_cost_per_task_usd"] / sm87["anthropic_equiv_cost_per_task_usd"]) * 100.0
                cost_red_fl = (1.0 - ps87["anthropic_equiv_cost_per_task_usd"] / fl87["anthropic_equiv_cost_per_task_usd"]) * 100.0
                macros.append(rf"\newcommand{{\{prefix}CostRedVsSM}}{{{cost_red_sm:.1f}\%}}")
                macros.append(rf"\newcommand{{\{prefix}CostRedVsFL}}{{{cost_red_fl:.1f}\%}}")
        if ptr87 and ps87:
            red_ptr = (1.0 - ps87["avg_uncached_prefill_tokens"] / max(ptr87["avg_uncached_prefill_tokens"], 1.0)) * 100.0
            macros.append(rf"\newcommand{{\{prefix}UncachedPTR}}{{{int(round(ptr87['avg_uncached_prefill_tokens'])):,}}}")
            macros.append(rf"\newcommand{{\{prefix}RedVsPTR}}{{{red_ptr:.1f}\%}}")
            macros.append(rf"\newcommand{{\{prefix}InvPerTaskPTR}}{{{ptr87['invalidation_events_per_task']:.1f}}}")

        fl300 = by_fam.get((fam, 300, "frontload"))
        ps300 = by_fam.get((fam, 300, "prefix_stable"))
        sm300 = by_fam.get((fam, 300, "system_mutate"))
        if fl300 and ps300 and sm300:
            macros.append(rf"\newcommand{{\{prefix}OvflFLThree}}{{{fl300['context_overflow_rate']*100:.0f}\%}}")

        ps1000 = by_fam.get((fam, 1000, "prefix_stable"))
        sm1000 = by_fam.get((fam, 1000, "system_mutate"))
        fl1000 = by_fam.get((fam, 1000, "frontload"))
        if ps1000 and sm1000 and fl1000:
            red_sm1k = (1.0 - ps1000["avg_uncached_prefill_tokens"] / max(sm1000["avg_uncached_prefill_tokens"], 1.0)) * 100.0
            macros.append(rf"\newcommand{{\{prefix}PromptFLOneK}}{{{int(round(fl1000['avg_prompt_tokens'])):,}}}")
            macros.append(rf"\newcommand{{\{prefix}PromptPSOneK}}{{{int(round(ps1000['avg_prompt_tokens'])):,}}}")
            macros.append(rf"\newcommand{{\{prefix}RedVsSMOneK}}{{{red_sm1k:.1f}\%}}")

    if ablation_rows:
        ab_qwen = {(r["tool_output_tokens"], r["strategy"]): r for r in ablation_rows if r["model_family"] == "qwen2.5"}
        if (0, "system_mutate") in ab_qwen and (0, "prefix_stable") in ab_qwen:
            r0 = (1.0 - ab_qwen[(0, "prefix_stable")]["avg_uncached_prefill_tokens"] / ab_qwen[(0, "system_mutate")]["avg_uncached_prefill_tokens"]) * 100.0
            macros.append(rf"\newcommand{{\AblRedZero}}{{{r0:.1f}\%}}")
        if (600, "system_mutate") in ab_qwen and (600, "prefix_stable") in ab_qwen:
            r600 = (1.0 - ab_qwen[(600, "prefix_stable")]["avg_uncached_prefill_tokens"] / ab_qwen[(600, "system_mutate")]["avg_uncached_prefill_tokens"]) * 100.0
            macros.append(rf"\newcommand{{\AblRedSix}}{{{r600:.1f}\%}}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(macros) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper PDF figures and LaTeX tables from eval results.")
    parser.add_argument("--main-results", type=Path, default=Path("results/tokenizer_exact_main.json"))
    parser.add_argument("--per-turn-results", type=Path, default=Path("results/tokenizer_exact_main_per_turn.json"))
    parser.add_argument("--gpu-overlay", type=Path, nargs="*", default=[], help="Executed vLLM GPU JSON(s) to overlay.")
    parser.add_argument("--ablation-glob", default="results/tokenizer_ablation_toolout_*.json")
    parser.add_argument("--paper-dir", type=Path, default=Path("paper"))
    args = parser.parse_args()

    _configure_matplotlib()

    summary_rows = json.loads(args.main_results.read_text(encoding="utf-8"))
    per_turn_rows = json.loads(args.per_turn_results.read_text(encoding="utf-8"))

    if args.gpu_overlay:
        gpu_by_key: dict[tuple[str, int, str], dict[str, Any]] = {}
        for gpath in args.gpu_overlay:
            if gpath.is_file():
                for gr in json.loads(gpath.read_text(encoding="utf-8")):
                    gpu_by_key[(gr["model_alias"], int(gr["catalog_size"]), gr["strategy"])] = gr
        merged: list[dict[str, Any]] = []
        for row in summary_rows:
            k = (row["model_alias"], int(row["catalog_size"]), row["strategy"])
            merged.append(gpu_by_key.get(k, row))
        summary_rows = merged

    ablation_rows: list[dict[str, Any]] = []
    for f in sorted(glob.glob(args.ablation_glob)):
        if f.endswith("_per_turn.json"):
            continue
        ablation_rows.extend(json.loads(Path(f).read_text(encoding="utf-8")))

    _plot_fig1_turn_invalidation(per_turn_rows, args.paper_dir / "figures" / "fig1_turn_invalidation.pdf")
    _plot_fig2_scaling_and_ablation(summary_rows, ablation_rows, args.paper_dir / "figures" / "fig2_scaling_and_ablation.pdf")
    _write_main_table(summary_rows, args.paper_dir / "tables" / "main_results.tex")
    _write_ablation_table(ablation_rows, args.paper_dir / "tables" / "ablation_toolout.tex")
    _write_metrics_macros(summary_rows, ablation_rows, args.paper_dir / "tables" / "metrics_macros.tex")
    print(f"Generated 4-strategy figures and LaTeX tables in {args.paper_dir}/")


if __name__ == "__main__":
    main()
