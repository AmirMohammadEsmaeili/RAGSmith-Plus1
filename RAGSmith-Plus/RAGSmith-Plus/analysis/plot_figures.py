"""
CPU-only figure generation script producing all 6 publication-quality figures (300 DPI)
consistent with the final thesis report (AnsAlign labels, clean error-bar spacing,
full index rebuilds with per-method linear extrapolation, and B=16 vs B=32 scaling).

Usage:
    python analysis/plot_figures.py
"""
import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    ALGO_ORDER,
    COLORS,
    DATA_DIR,
    DISPLAY_NAMES,
    FIGURES_DIR,
    OPT_ALGOS,
    RESULTS_B16_DIR,
    RESULTS_B32_DIR,
    SCALING_ALGOS,
    SEEDS,
    WEIGHT_PROFILES,
)
from analysis.statistical_tests import get_q_vec


def setup_style():
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        plt.style.use("ggplot")
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5})


def plot_convergence(naive_opt):
    budget_grid = np.arange(1, 17)
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    for algo in OPT_ALGOS:
        curves = []
        for s in SEEDS:
            with open(os.path.join(RESULTS_B16_DIR, f"opt_{algo}_seed{s}.json"), "r", encoding="utf-8") as f:
                hist = json.load(f)["history"]
            c = []
            for b in budget_grid:
                elig = [h["best_5obj"] for h in hist if h["budget_used"] <= b + 1e-6]
                c.append(elig[-1] if elig else hist[0]["best_5obj"])
            curves.append(c)
        arr = np.array(curves)
        ax.plot(budget_grid, arr.mean(axis=0), marker="o", markersize=4, linewidth=2.2,
                color=COLORS[algo], label=DISPLAY_NAMES[algo])
        ax.fill_between(budget_grid, arr.mean(axis=0) - arr.std(axis=0), arr.mean(axis=0) + arr.std(axis=0),
                        color=COLORS[algo], alpha=0.12)

    ax.axhline(naive_opt["fitness"], linestyle="--", color=COLORS["Naive_RAG"],
               linewidth=1.8, label=f"Naive RAG Baseline ({naive_opt['fitness']:.3f})")
    ax.set_xlabel("Evaluation Budget Used ($B$)")
    ax.set_ylabel("5-Criteria Loss of Selected Config (Lower is Better)")
    ax.set_title("Optimization Convergence Curves on OPT Split (Mean ± Std across 3 Seeds)")
    ax.set_xticks(budget_grid)
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig1_convergence.png"), dpi=300)
    plt.close()


def plot_pareto(df_master):
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    offsets = {
        "Naive RAG": (8, 5), "Random Search": (8, 5), "RAGSmith-GA": (8, 5),
        "RAGSmith+-GA": (8, -14), "Memetic GA-SA": (9, 4),
        "RAGSmith GA-PSO": (10, 5), "RAGSmith IA-SA": (8, 5),
    }
    for _, row in df_master.iterrows():
        m = row["Method"]
        algo_key = [k for k, v in DISPLAY_NAMES.items() if v == m][0]
        y_val = 0.5 * (row["Faithfulness"] + row["Answer_Rel"])
        mk = "*" if algo_key == "Memetic_GA_SA" else ("D" if algo_key == "RAGSmith_GA_PSO" else "o")
        sz = 260 if mk == "*" else (150 if mk == "D" else 120)
        ax.scatter(row["Tokens"], y_val, s=sz, color=COLORS[algo_key], marker=mk,
                   edgecolors="black", linewidth=1.0, zorder=4)
        dx, dy = offsets.get(m, (8, 5))
        ax.annotate(m, (row["Tokens"], y_val), xytext=(dx, dy),
                    textcoords="offset points", fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Average Token Consumption per Query (Lower is Cheaper)")
    ax.set_ylabel("Generation Quality: Mean(Faithfulness, AnsAlign)")
    ax.set_title("Quality vs. Cost Trade-Off on Unseen TEST Split (Qwen2.5-7B)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig2_pareto_quality_cost.png"), dpi=300)
    plt.close()


def plot_test_bars(df_master):
    methods = df_master["Method"].tolist()
    colors = [COLORS[[k for k, v in DISPLAY_NAMES.items() if v == m][0]] for m in methods]
    x = np.arange(len(methods))
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6))
    fig.suptitle("Unseen TEST Performance Comparison Across All 7 Methods", fontsize=14, fontweight="bold", y=0.98)

    specs = [
        ("TEST_Fitness_Mean", "TEST_Fitness_Std", "5-Criteria Loss (Lower is Better)", axes[0, 0], 0.355, "{:.3f}"),
        ("Faithfulness", None, "Faithfulness Score (Higher is Better)", axes[0, 1], 0.92, "{:.3f}"),
        ("Answer_Rel", None, "AnsAlign Score — Reference Alignment (Higher is Better)", axes[1, 0], 1.05, "{:.3f}"),
        ("Tokens", None, "Average Tokens per Query (Lower is Better)", axes[1, 1], 960, "{:.0f}"),
    ]
    for col, err_col, title, ax, ylim, fmt in specs:
        vals = df_master[col].values
        errs = df_master[err_col].values if err_col else np.zeros_like(vals)
        ax.bar(x, vals, yerr=errs if err_col else None, capsize=4, color=colors, edgecolor="black", linewidth=0.8)
        pad = 0.008 if col == "TEST_Fitness_Mean" else (16 if col == "Tokens" else 0.016)
        for xi, v, e in zip(x, vals, errs):
            ax.text(xi, v + e + pad, fmt.format(v), ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(methods, rotation=28, ha="right", fontsize=9)
        ax.set_ylim(0, ylim)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(FIGURES_DIR, "fig3_test_comparison_bars.png"), dpi=300)
    plt.close()


def plot_weight_sensitivity(test16, bounds):
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    labels = [f"{k}\n{list(v)}" for k, v in WEIGHT_PROFILES.items()]
    x = np.arange(len(labels))
    width = 0.115
    for i, algo in enumerate(ALGO_ORDER):
        vals = [float(get_q_vec(test16, algo, bounds, "q_fitness", weights=pw).mean()) for pw in WEIGHT_PROFILES.values()]
        ax.bar(x + (i - 3) * width, vals, width, label=DISPLAY_NAMES[algo], color=COLORS[algo], edgecolor="black", linewidth=0.65)
    ax.set_ylabel("5-Criteria Objective Loss on TEST (Lower is Better)")
    ax.set_title("Weight Sensitivity Analysis Across User Preference Profiles (Unseen TEST Split)", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylim(0, 0.58)
    ax.legend(ncol=4, loc="upper left", fontsize=8.8, frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig5_weight_sensitivity.png"), dpi=300)
    plt.close()


def plot_rebuilds_and_extrapolation(df_opt):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0))
    rows = []
    for algo in OPT_ALGOS:
        sub = df_opt[df_opt["algorithm"] == algo]
        misses = sub["idx_misses"].mean()
        idx_t = sub["total_index_time_s"].mean()
        wall_t = sub["wall_time_s"].mean()
        rows.append((algo, DISPLAY_NAMES[algo], misses, idx_t, idx_t / wall_t * 100.0, idx_t / misses))

    x_opt = np.arange(len(rows))
    ax1.bar(x_opt, [r[2] for r in rows], color=[COLORS[r[0]] for r in rows], edgecolor="black", linewidth=0.85)
    for xi, r in enumerate(rows):
        ax1.text(xi, r[2] + 0.25, f"{r[2]:.2f}\n({r[4]:.1f}% time)", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax1.set_ylabel("Average Full Index Rebuilds per Run (Lower is Better)")
    ax1.set_title("(a) Full Index Rebuilds & Wall-Time Share on OPT ($B_{max}=16$)", fontweight="bold")
    ax1.set_xticks(x_opt); ax1.set_xticklabels([r[1] for r in rows], rotation=24, ha="right", fontsize=9.2)
    ax1.set_ylim(0, 12.8)

    scales = np.array([100, 1000, 5000, 10000])
    styles = ["-", "-", "--", ":", "-", "--"]
    markers = ["s", "o", "^", "D", "s", "o"]
    for (algo, disp, misses, idx_t, share, spm), ls, mk in zip(rows, styles, markers):
        mins = idx_t * (scales / 5.0) / 60.0
        ax2.plot(scales, mins, linestyle=ls, marker=mk, linewidth=2.3, markersize=6,
                 color=COLORS[algo], label=f"{disp} ({misses:.1f} rebuilds, {spm:.2f}s/each)")
    ax2.set_xlabel("Projected Corpus Size (Number of Documents)")
    ax2.set_ylabel("Linearly Extrapolated Indexing Time (Minutes)")
    ax2.set_title("(b) Linear Extrapolation of Indexing Time (Per-Method Rate)", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.1, frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_cache_and_scalability.png"), dpi=300)
    plt.close()


def plot_budget_scaling(test16):
    comp_path = os.path.join(RESULTS_B32_DIR, "budget_scaling_B16_vs_B32.csv")
    if not os.path.exists(comp_path):
        print("Skipping fig6 (results_B32/budget_scaling_B16_vs_B32.csv not found).")
        return
    df_comp = pd.read_csv(comp_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3))
    b_grid = np.arange(1, 33)

    for algo in SCALING_ALGOS:
        curves = []
        for s in SEEDS:
            with open(os.path.join(RESULTS_B32_DIR, f"opt_{algo}_seed{s}.json"), "r", encoding="utf-8") as f:
                hist = json.load(f)["history"]
            c = []
            for b in b_grid:
                elig = [h["best_5obj"] for h in hist if h["budget_used"] <= b + 1e-6]
                c.append(elig[-1] if elig else hist[0]["best_5obj"])
            curves.append(c)
        arr = np.array(curves)
        ax1.plot(b_grid, arr.mean(axis=0), linewidth=2.4, color=COLORS[algo], label=DISPLAY_NAMES[algo])
        ax1.fill_between(b_grid, arr.mean(axis=0) - arr.std(axis=0), arr.mean(axis=0) + arr.std(axis=0),
                         color=COLORS[algo], alpha=0.14)
    ax1.axvline(16, linestyle=":", color="black", linewidth=1.6, label="Initial Horizon ($B_{max}=16$)")
    ax1.set_xlabel("Evaluation Budget Used ($B$)")
    ax1.set_ylabel("Best 5-Criteria Loss on OPT (Lower is Better)")
    ax1.set_title("(a) Optimization Trajectory Across Extended Horizon ($B_{max}=32$)", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=9, frameon=True)

    x = np.arange(len(SCALING_ALGOS)); w = 0.34
    l16 = [df_comp[(df_comp["Method"] == DISPLAY_NAMES[a]) & (df_comp["Budget"] == "B=16")]["TEST_Loss_Mean"].values[0] for a in SCALING_ALGOS]
    s16 = [df_comp[(df_comp["Method"] == DISPLAY_NAMES[a]) & (df_comp["Budget"] == "B=16")]["TEST_Loss_Std"].values[0] for a in SCALING_ALGOS]
    l32 = [df_comp[(df_comp["Method"] == DISPLAY_NAMES[a]) & (df_comp["Budget"] == "B=32")]["TEST_Loss_Mean"].values[0] for a in SCALING_ALGOS]
    s32 = [df_comp[(df_comp["Method"] == DISPLAY_NAMES[a]) & (df_comp["Budget"] == "B=32")]["TEST_Loss_Std"].values[0] for a in SCALING_ALGOS]

    b1 = ax2.bar(x - w / 2, l16, w, yerr=s16, capsize=4, label="$B_{max}=16$ (Cold-Start)", color="#9ecae1", edgecolor="black", linewidth=0.8)
    b2 = ax2.bar(x + w / 2, l32, w, yerr=s32, capsize=4, label="$B_{max}=32$ (Warm-Start)", color="#08519c", edgecolor="black", linewidth=0.8)
    naive_loss = test16["Naive_RAG"]["test_eval"]["fitness"]
    ax2.axhline(naive_loss, linestyle="--", color="#7f7f7f", linewidth=1.6, label=f"Naive RAG ({naive_loss:.3f})")
    for bars, errs in [(b1, s16), (b2, s32)]:
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + err + 0.007, f"{h:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Unseen TEST 5-Criteria Loss (Lower is Better)")
    ax2.set_title("(b) Generalization Comparison on Unseen TEST Split", fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels([DISPLAY_NAMES[a] for a in SCALING_ALGOS], fontsize=10)
    ax2.set_ylim(0, 0.35); ax2.legend(loc="upper right", fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig6_budget_scaling_B16_vs_B32.png"), dpi=300)
    plt.close()


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    setup_style()

    bounds = json.load(open(os.path.join(DATA_DIR, "calibration.json"), "r", encoding="utf-8"))
    naive_opt = json.load(open(os.path.join(RESULTS_B16_DIR, "opt_Naive_RAG.json"), "r", encoding="utf-8"))
    test16 = json.load(open(os.path.join(RESULTS_B16_DIR, "test_full_results.json"), "r", encoding="utf-8"))
    df_opt = pd.read_csv(os.path.join(RESULTS_B16_DIR, "opt_summary.csv"))
    df_master = pd.read_csv(os.path.join(RESULTS_B16_DIR, "final_paper_table.csv"))

    plot_convergence(naive_opt)
    plot_pareto(df_master)
    plot_test_bars(df_master)
    plot_weight_sensitivity(test16, bounds)
    plot_rebuilds_and_extrapolation(df_opt)
    plot_budget_scaling(test16)
    print(f"All figures generated in: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
