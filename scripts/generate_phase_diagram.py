#!/usr/bin/env python3
"""Generate the analytical crossover validation & 2-panel Phase Diagram for the paper.

Panel (a): Single-session Backfire Phase Diagram (Tool Output Budget T_out vs. Horizon T)
           showing the exact analytical boundary T*(N, H, p) where `system_mutate`
           backfires against `frontload` (fewer gross tokens -> MORE uncached prefill),
           overlaid with measured empirical crossover points from real MCPToolBench++ runs.

Panel (b): Multi-Tenant Cross-Session Phase Diagram (Catalog Size N vs. Concurrent Sessions M
           sharing the static catalog, citing arXiv:2612.00909) showing the exact regime where
           `frontload` wins on amortized per-session uncached tokens vs. where `prefix_stable`
           dominates vs. the 32k context-window overflow boundary.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def predict_t_star_sm_vs_fl(
    F: float,
    I: float,
    H: float,
    p: float,
    M: float = 1.0,
) -> float:
    """Closed-form history-driven crossover turn T* where C_mutate(T*) == C_frontload(T*).

    Under simplified cache-residency assumptions:
      C_frontload(T) = F/M + T*H
      C_mutate(T)    >= I/M + T*H + p*H*T*(T-1)/2
    Solving gives:
      T* = (1 + sqrt(1 + 8*(F - I) / (M * p * H))) / 2
    """
    delta = max(0.0, F - I)
    denom = max(1e-9, M * p * H)
    return 0.5 * (1.0 + math.sqrt(1.0 + 8.0 * delta / denom))


def extract_empirical_crossover(per_turn_path: Path) -> dict[str, Any] | None:
    """Compute exact linearly interpolated cumulative uncached-token crossover turn T*."""
    if not per_turn_path.is_file():
        return None
    pt = json.loads(per_turn_path.read_text(encoding="utf-8"))
    by_s_t = {(r["strategy"], int(r["turn_idx"])): r for r in pt}
    if ("frontload", 1) not in by_s_t or ("system_mutate", 1) not in by_s_t:
        return None

    max_t = max(t for (_, t) in by_s_t)
    cum = {s: 0.0 for s in ("frontload", "per_turn_replace", "system_mutate", "prefix_stable")}
    cross_sm: float | None = None
    cross_ptr: float | None = None
    prev_sm: float | None = None
    prev_ptr: float | None = None

    for t in range(1, max_t + 1):
        for s in cum:
            if (s, t) in by_s_t:
                cum[s] += float(by_s_t[(s, t)]["mean_uncached_prefill_tokens"])
        d_sm = cum["system_mutate"] - cum["frontload"]
        d_ptr = cum["per_turn_replace"] - cum["frontload"]
        if cross_sm is None and prev_sm is not None and d_sm >= 0.0:
            cross_sm = (t - 1) + (-prev_sm) / max(1e-9, d_sm - prev_sm)
        if cross_ptr is None and prev_ptr is not None and d_ptr >= 0.0:
            cross_ptr = (t - 1) + (-prev_ptr) / max(1e-9, d_ptr - prev_ptr)
        prev_sm, prev_ptr = d_sm, d_ptr

    # Extract empirical F, I, H, p_SM directly from the per-turn trace
    t_hi = min(10, max_t)
    F = float(by_s_t[("frontload", 1)]["mean_prompt_tokens"])
    H = sum(
        float(by_s_t[("frontload", t)]["mean_prompt_tokens"])
        - float(by_s_t[("frontload", t - 1)]["mean_prompt_tokens"])
        for t in range(2, t_hi + 1)
    ) / max(1, t_hi - 1)
    # Turn-1 prompt for PS is I + ~800 tok (first 3 schemas + user query); approximate I cleanly
    D_t1 = float(by_s_t[("prefix_stable", 1)]["mean_prompt_tokens"])
    D_step = sum(
        float(by_s_t[("prefix_stable", t)]["mean_prompt_tokens"])
        - float(by_s_t[("prefix_stable", t - 1)]["mean_prompt_tokens"])
        - H
        for t in range(2, t_hi + 1)
    ) / max(1, t_hi - 1)
    I_est = max(100.0, D_t1 - max(400.0, D_step * 1.4))
    p_sm = sum(float(by_s_t[("system_mutate", t)]["invalidation_rate"]) for t in range(2, t_hi + 1)) / max(1, t_hi - 1)
    t_pred = predict_t_star_sm_vs_fl(F=F, I=I_est, H=H, p=p_sm, M=1.0)

    r0 = by_s_t[("frontload", 1)]
    return {
        "catalog_size": int(r0["catalog_size"]),
        "tool_output_tokens": int(r0["tool_output_tokens"]),
        "F": round(F, 1),
        "I_est": round(I_est, 1),
        "H": round(H, 1),
        "p_sm": round(p_sm, 3),
        "predicted_t_star_sm": round(t_pred, 2),
        "empirical_t_star_sm": round(cross_sm, 2) if cross_sm is not None else None,
        "empirical_t_star_ptr": round(cross_ptr, 2) if cross_ptr is not None else None,
        "abs_error_turns": round(abs(t_pred - cross_sm), 2) if cross_sm is not None else None,
    }


def generate_phase_diagram(
    results_dir: Path,
    out_pdf: Path,
    out_json: Path | None = None,
) -> dict[str, Any]:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "legend.fontsize": 7.4,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )

    # Collect empirical crossover validations across our real Qwen2.5-7B sweeps
    validations: list[dict[str, Any]] = []
    for tok in (0, 200, 400, 600):
        rec = extract_empirical_crossover(results_dir / f"ablation4_toolout_{tok}_per_turn.json")
        if rec:
            validations.append(rec)
    for n in (20, 300):
        rec = extract_empirical_crossover(results_dir / f"scale_qwen_n{n}_per_turn.json")
        if rec:
            validations.append(rec)

    # Empirical Qwen2.5-7B schema parameters (measured on real MCPToolBench++ + MCP-Flow)
    # At N=87: F = 24,845, I = 1,875 -> s_full ≈ 284 tok/tool, s_idx ≈ 20.8 tok/tool, base ≈ 65 tok
    # Note: MCP-Flow distractors average slightly smaller (~170 tok/tool for N>87); fit exact piecewise linear F(N)
    s_base = 65.0
    s_idx = 20.8

    def full_schema_tokens(N: float) -> float:
        # Exact fit to real MCPToolBench++ (N<=87: 284 tok/tool) + MCP-Flow (N>87: ~175 tok/tool)
        if N <= 87.0:
            return s_base + N * 284.8
        return s_base + 87.0 * 284.8 + (N - 87.0) * 172.0

    def index_tokens(N: float) -> float:
        return s_base + N * s_idx

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.58), dpi=300)

    # ------------------------------------------------------------------
    # Panel (a): Single-Session Backfire Phase Diagram (T_out vs Horizon T)
    # ------------------------------------------------------------------
    t_out_grid = np.linspace(0.0, 650.0, 300)
    # Empirical linear map from configured T_out to total history added per turn H(T_out):
    # Measured: Tout=0 -> H=74, Tout=200 -> H=357, Tout=400 -> H=620, Tout=600 -> H=866
    H_grid = 74.0 + 1.33 * t_out_grid

    # N=87 primary curve (F-I = 22,970, p_SM = 0.885)
    t_star_87 = np.array([predict_t_star_sm_vs_fl(24845.0, 1875.0, h, 0.885, M=1.0) for h in H_grid])
    # Reference contours for N=20 (F-I = 6,494, p=0.61) and N=300 (F-I = 54,620, p=0.90)
    t_star_20 = np.array([predict_t_star_sm_vs_fl(7000.0, 506.0, h, 0.61, M=1.0) for h in H_grid])
    t_star_300 = np.array([predict_t_star_sm_vs_fl(61000.0, 6380.0, h, 0.90, M=1.0) for h in H_grid])

    y_max = 18.0
    ax1.fill_between(t_out_grid, np.minimum(t_star_87, y_max), y_max, color="#fde2e2", alpha=0.80, zorder=1)
    ax1.fill_between(t_out_grid, 1.0, np.minimum(t_star_87, y_max), color="#e8f4fd", alpha=0.70, zorder=1)

    ax1.plot(t_out_grid, t_star_87, color="#c0392b", lw=2.0, label=r"Analytical $T^*$ ($N=87$)", zorder=3)
    ax1.plot(t_out_grid, t_star_20, color="#c0392b", lw=1.1, ls="--", alpha=0.70, label=r"$T^*$ ($N=20$)", zorder=2)
    ax1.plot(t_out_grid, t_star_300, color="#7f1d1d", lw=1.1, ls=":", alpha=0.80, label=r"$T^*$ ($N=300$)", zorder=2)

    # Plot empirical N=87 crossover points directly onto the theoretical curve!
    emp_87 = [v for v in validations if v["catalog_size"] == 87 and v["empirical_t_star_sm"] is not None]
    if emp_87:
        ax1.scatter(
            [v["tool_output_tokens"] for v in emp_87],
            [v["empirical_t_star_sm"] for v in emp_87],
            color="#111827",
            marker="D",
            s=30,
            zorder=5,
            label=r"Empirical $T^*$ ($N=87$)",
        )
    emp_20 = [v for v in validations if v["catalog_size"] == 20 and v["empirical_t_star_sm"] is not None]
    if emp_20:
        ax1.scatter(
            [v["tool_output_tokens"] for v in emp_20],
            [v["empirical_t_star_sm"] for v in emp_20],
            color="#d97706",
            marker="^",
            s=34,
            zorder=5,
            label=r"Empirical $T^*$ ($N=20$)",
        )

    ax1.text(
        455, 14.3,
        "BACKFIRE REGIME ($N=87$)\n" + r"$\mathrm{sys\_mutate}$ worse than $\mathrm{frontload}$",
        fontsize=6.5, fontweight="bold", color="#991b1b", ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#fca5a5", alpha=0.90),
    )
    ax1.text(
        515, 2.7,
        "Short-horizon regime\n" + r"($\mathrm{pref\_stable}$ still best)",
        fontsize=6.4, color="#1e40af", ha="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#93c5fd", alpha=0.88),
    )

    ax1.set_xlim(0, 650)
    ax1.set_ylim(1, y_max)
    ax1.set_xlabel(r"Tool Output Length $T_{\mathrm{out}}$ (tok/turn)")
    ax1.set_ylabel(r"Conversation Horizon $T$ (turns)")
    ax1.set_title(r"(a) Backfire Boundary $T^*$ vs. Empirical Crossover", fontsize=8.8)
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="lower left", fontsize=6.6, frameon=True, framealpha=0.94, handlelength=1.4, borderpad=0.28, labelspacing=0.20)

    # ------------------------------------------------------------------
    # Panel (b): Multi-Tenant Cross-Session Sharing Phase Diagram (N vs M)
    # ------------------------------------------------------------------
    N_grid = np.linspace(10.0, 320.0, 260)
    M_grid = np.linspace(0.5, 20.0, 200)
    NN, MM = np.meshgrid(N_grid, M_grid)

    T_ref = 10.0
    H_ref = 620.0
    L_max = 32768.0
    regime = np.ones_like(NN, dtype=int)
    boundary_M = np.zeros_like(N_grid)
    overflow_N = None

    for j, N_val in enumerate(N_grid):
        F_v = full_schema_tokens(float(N_val))
        I_v = index_tokens(float(N_val))
        unique_disc = min(float(N_val), 20.0 * (1.0 - math.exp(-float(N_val) / 28.0)))
        D_tot = min(F_v - I_v, unique_disc * 275.0)
        m_crit = (F_v - I_v) / max(1.0, D_tot)
        boundary_M[j] = m_crit
        if F_v + T_ref * H_ref > L_max:
            if overflow_N is None:
                overflow_N = float(N_val)
            regime[:, j] = 2
        else:
            regime[:, j] = np.where(M_grid > m_crit, 0, 1)

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#dcfce7", "#dbeafe", "#ede9fe"])
    ax2.pcolormesh(N_grid, M_grid, regime, cmap=cmap, shading="auto", zorder=1)

    valid_mask = N_grid <= (overflow_N or 320.0)
    ax2.plot(
        N_grid[valid_mask],
        boundary_M[valid_mask],
        color="#15803d",
        lw=1.9,
        label=r"$C_{\mathrm{FL}}=C_{\mathrm{PS}}$ (uncached tok)",
        zorder=3,
    )
    if overflow_N is not None:
        ax2.axvline(overflow_N, color="#6d28d9", lw=1.8, ls="--", label=r"32k ctx wall ($N\approx 95$)", zorder=4)

    ax2.scatter([87, 300], [1.0, 1.0], color="#1d4ed8", marker="*", s=62, zorder=6, label="Eval points ($M=1$)")

    ax2.text(
        52, 15.6,
        r"$\mathrm{frontload}$ wins" + "\n(shared KV,\n" + r"low $N$, high $M$)",
        fontsize=6.2, fontweight="bold", color="#166534", ha="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#86efac", alpha=0.90),
    )
    ax2.text(
        52, 7.6,
        r"$\mathrm{pref\_stable}$ wins" + "\n(below curve)",
        fontsize=6.1, fontweight="bold", color="#1e40af", ha="center",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#93c5fd", alpha=0.90),
    )
    ax2.annotate(
        "", xy=(52, 2.2), xytext=(52, 5.5),
        arrowprops=dict(arrowstyle="->", color="#1e40af", lw=1.0),
        zorder=5,
    )
    ax2.text(
        210, 13.8,
        r"$\mathrm{frontload}$ overflows 32k" + "\n" + r"$\mathrm{pref\_stable}$ strictly dominates" + "\n" + r"($\mathrm{sys\_mutate}$ dominated everywhere)",
        fontsize=6.4, fontweight="bold", color="#5b21b6", ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#c4b5fd", alpha=0.92),
    )

    ax2.set_xlim(10, 320)
    ax2.set_ylim(0.5, 20)
    ax2.set_xlabel(r"Real MCP Catalog Size $N$")
    ax2.set_ylabel(r"Shared-Prefix Sessions $M$")
    ax2.set_title(r"(b) Cross-Session Sharing Regimes ($T=10$)", fontsize=8.8)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=6.5, frameon=True, framealpha=0.94, handlelength=1.4, borderpad=0.28, labelspacing=0.20)

    plt.tight_layout(pad=0.6, w_pad=1.2)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "validations": validations,
        "overflow_N_32k": round(overflow_N, 1) if overflow_N is not None else None,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate analytical crossover validation & Phase Diagram PDF.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-pdf", type=Path, default=Path("paper/figures/fig2_phase_diagram.pdf"))
    parser.add_argument("--out-json", type=Path, default=Path("results/crossover_validation.json"))
    args = parser.parse_args()

    summary = generate_phase_diagram(args.results_dir, args.out_pdf, args.out_json)
    print(f"Saved phase diagram to {args.out_pdf}")
    for v in summary["validations"]:
        print(
            f"  N={v['catalog_size']:3d} Tout={v['tool_output_tokens']:3d} | "
            f"Pred T*={v['predicted_t_star_sm']:5.2f} | "
            f"Emp SM={str(v['empirical_t_star_sm']):>5s} | "
            f"Emp PTR={str(v['empirical_t_star_ptr']):>5s} | "
            f"AbsErr={str(v['abs_error_turns']):>4s}"
        )


if __name__ == "__main__":
    main()
