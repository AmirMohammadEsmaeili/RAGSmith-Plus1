"""
CPU-only nonparametric statistical validation script:
  1. Friedman omnibus tests across all 7 methods (30 unseen TEST questions)
  2. Full 21-pair Wilcoxon signed-rank tests with Holm-Bonferroni correction (B=16)
  3. 8-pair Wilcoxon signed-rank tests with Holm-Bonferroni correction (B=32)
  4. 7-pair Faithfulness paired bootstrap 95% CI (10,000 resamples) + Holm-Bonferroni
  5. Weight sensitivity analysis across 4 user preference profiles

Usage:
    python analysis/statistical_tests.py
"""
import json
import os
import sys
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    ALGO_ORDER,
    DATA_DIR,
    DEFAULT_WEIGHTS,
    DISPLAY_NAMES,
    RESULTS_B16_DIR,
    RESULTS_B32_DIR,
    SCALING_ALGOS,
    SEEDS,
    WEIGHT_PROFILES,
)


def holm_bonferroni(p_values):
    """Applies step-down Holm-Bonferroni adjustment to a sorted list of p-values."""
    m = len(p_values)
    adjusted, prev = [], 0.0
    for idx, p in enumerate(p_values):
        adj = min(1.0, max(prev, float(p) * (m - idx)))
        prev = adj
        adjusted.append(adj)
    return adjusted


def compute_q_fitness(q, bounds, weights=DEFAULT_WEIGHTS):
    lat_n = float(np.clip(
        (q["latency_s"] - bounds["lat_min"]) / max(1e-6, bounds["lat_max"] - bounds["lat_min"]),
        0.0, 1.5,
    ))
    tok_n = float(np.clip(
        (q["tokens"] - bounds["tok_min"]) / max(1e-6, bounds["tok_max"] - bounds["tok_min"]),
        0.0, 1.5,
    ))
    return (
        weights[0] * (1.0 - q["faithfulness"])
        + weights[1] * (1.0 - q["retrieval"])
        + weights[2] * (1.0 - q["answer_rel"])
        + weights[3] * lat_n
        + weights[4] * tok_n
    )


def get_q_vec(test_dict, algo, bounds, metric="q_fitness", weights=DEFAULT_WEIGHTS):
    if algo == "Naive_RAG":
        qs = test_dict["Naive_RAG"]["test_eval"]["per_question"]
        return np.array([
            compute_q_fitness(q, bounds, weights) if metric == "q_fitness" else q[metric]
            for q in qs
        ])
    mat = []
    for s in SEEDS:
        qs = test_dict[f"{algo}_seed{s}"]["test_eval"]["per_question"]
        mat.append([
            compute_q_fitness(q, bounds, weights) if metric == "q_fitness" else q[metric]
            for q in qs
        ])
    return np.mean(mat, axis=0)


def main():
    bounds = json.load(open(os.path.join(DATA_DIR, "calibration.json"), "r", encoding="utf-8"))
    test16 = json.load(open(os.path.join(RESULTS_B16_DIR, "test_full_results.json"), "r", encoding="utf-8"))
    b32_path = os.path.join(RESULTS_B32_DIR, "test_full_results_B32.json")
    test32 = json.load(open(b32_path, "r", encoding="utf-8")) if os.path.exists(b32_path) else None

    # 1. Friedman Omnibus Tests (B=16)
    vecs_fit = {a: get_q_vec(test16, a, bounds, "q_fitness") for a in ALGO_ORDER}
    vecs_tok = {a: get_q_vec(test16, a, bounds, "tokens") for a in ALGO_ORDER}
    chi2_fit, p_fit = stats.friedmanchisquare(*[vecs_fit[a] for a in ALGO_ORDER])
    chi2_tok, p_tok = stats.friedmanchisquare(*[vecs_tok[a] for a in ALGO_ORDER])
    print("=== 1. FRIEDMAN OMNIBUS TESTS (B=16, 30 TEST QUESTIONS) ===")
    print(f"5-Criteria Loss : chi2 = {chi2_fit:.2f}, p = {p_fit:.3e}")
    print(f"Token Cost      : chi2 = {chi2_tok:.2f}, p = {p_tok:.3e}")

    # 2. Full 21-Pair Wilcoxon + Holm-Bonferroni (B=16)
    rows_21 = []
    for a1, a2 in combinations(ALGO_ORDER, 2):
        x, y = vecs_fit[a1], vecs_fit[a2]
        diff = x - y
        wins, losses = int(np.sum(diff < -1e-9)), int(np.sum(diff > 1e-9))
        try:
            w_stat, p_raw = stats.wilcoxon(x, y, alternative="two-sided")
        except ValueError:
            w_stat, p_raw = 0.0, 1.0
        rows_21.append({
            "Pair": f"{DISPLAY_NAMES[a1]} vs {DISPLAY_NAMES[a2]}",
            "Mean_Diff": round(float(np.mean(diff)), 5),
            "W_L": f"{wins}-{losses}",
            "W_Stat": round(float(w_stat), 1),
            "p_raw": float(p_raw),
        })
    df21 = pd.DataFrame(rows_21).sort_values("p_raw").reset_index(drop=True)
    df21["p_holm_21"] = holm_bonferroni(df21["p_raw"].tolist())
    df21["Sig_0.05"] = df21["p_holm_21"] < 0.05
    df21.to_csv(os.path.join(RESULTS_B16_DIR, "wilcoxon_21pairs_holm.csv"), index=False)
    print("\n=== 2. ALL 21 PAIRS WILCOXON + HOLM-BONFERRONI (B=16) ===")
    print(df21.to_string(index=False, float_format=lambda v: f"{v:.6f}"))

    # 3. 8-Pair Wilcoxon + Holm-Bonferroni (B=32) and 4. 7-Pair Faithfulness Bootstrap
    if test32 is not None:
        q_naive = vecs_fit["Naive_RAG"]
        q_rs16, q_mem16, q_pso16 = vecs_fit["Random_Search"], vecs_fit["Memetic_GA_SA"], vecs_fit["RAGSmith_GA_PSO"]
        q_rs32 = get_q_vec(test32, "Random_Search", bounds, "q_fitness")
        q_mem32 = get_q_vec(test32, "Memetic_GA_SA", bounds, "q_fitness")
        q_pso32 = get_q_vec(test32, "RAGSmith_GA_PSO", bounds, "q_fitness")

        pairs_b32 = [
            ("Memetic GA-SA (B=32) vs Naive RAG", q_mem32, q_naive),
            ("RAGSmith GA-PSO (B=32) vs Naive RAG", q_pso32, q_naive),
            ("Random Search (B=32) vs Random Search (B=16)", q_rs32, q_rs16),
            ("Memetic GA-SA (B=32) vs Random Search (B=32)", q_mem32, q_rs32),
            ("RAGSmith GA-PSO (B=32) vs Random Search (B=32)", q_pso32, q_rs32),
            ("Memetic GA-SA (B=32) vs Memetic GA-SA (B=16)", q_mem32, q_mem16),
            ("RAGSmith GA-PSO (B=32) vs RAGSmith GA-PSO (B=16)", q_pso32, q_pso16),
            ("Memetic GA-SA (B=32) vs RAGSmith GA-PSO (B=32)", q_mem32, q_pso32),
        ]
        rows_b32 = []
        for lbl, x, y in pairs_b32:
            diff = x - y
            _, p_raw = stats.wilcoxon(x, y, alternative="two-sided")
            rows_b32.append({
                "Comparison": lbl,
                "Mean_Diff": round(float(np.mean(diff)), 5),
                "W_L": f"{int(np.sum(diff < -1e-9))}-{int(np.sum(diff > 1e-9))}",
                "p_raw": float(p_raw),
            })
        df32_stat = pd.DataFrame(rows_b32).sort_values("p_raw").reset_index(drop=True)
        df32_stat["p_holm_8"] = holm_bonferroni(df32_stat["p_raw"].tolist())
        df32_stat["Sig_0.05"] = df32_stat["p_holm_8"] < 0.05
        df32_stat.to_csv(os.path.join(RESULTS_B32_DIR, "wilcoxon_B32_holm.csv"), index=False)
        print("\n=== 3. B=32 WILCOXON + HOLM-BONFERRONI (8 PAIRS) ===")
        print(df32_stat.to_string(index=False, float_format=lambda v: f"{v:.6f}"))

        rng = np.random.default_rng(42)
        f16 = {a: get_q_vec(test16, a, bounds, "faithfulness") for a in ALGO_ORDER}
        f32 = {a: get_q_vec(test32, a, bounds, "faithfulness") for a in SCALING_ALGOS}
        faith_pairs = [
            ("Memetic GA-SA (B16) - Random Search (B16)", f16["Memetic_GA_SA"], f16["Random_Search"]),
            ("Memetic GA-SA (B16) - RAGSmith+-GA (B16)", f16["Memetic_GA_SA"], f16["RAGSmithPlus_GA"]),
            ("Memetic GA-SA (B32) - Random Search (B32)", f32["Memetic_GA_SA"], f32["Random_Search"]),
            ("RAGSmith GA-PSO (B32) - Random (B32)", f32["RAGSmith_GA_PSO"], f32["Random_Search"]),
            ("Memetic GA-SA (B16) - Naive RAG", f16["Memetic_GA_SA"], f16["Naive_RAG"]),
            ("Memetic GA-SA (B16) - RAGSmith-GA (B16)", f16["Memetic_GA_SA"], f16["RAGSmith_GA"]),
            ("Memetic GA-SA (B32) - Naive RAG", f32["Memetic_GA_SA"], f16["Naive_RAG"]),
        ]
        f_rows = []
        for lbl, x, y in faith_pairs:
            diff = x - y
            idx = rng.integers(0, len(diff), size=(10000, len(diff)))
            means = diff[idx].mean(axis=1)
            lo, hi = np.percentile(means, [2.5, 97.5])
            _, p_raw = stats.wilcoxon(x, y, alternative="two-sided")
            f_rows.append({
                "Comparison": lbl,
                "Mean_Diff": round(float(diff.mean()), 4),
                "CI_95": f"[{lo:+.4f}, {hi:+.4f}]",
                "p_raw": float(p_raw),
            })
        df_faith = pd.DataFrame(f_rows).sort_values("p_raw").reset_index(drop=True)
        df_faith["p_holm_7"] = holm_bonferroni(df_faith["p_raw"].tolist())
        df_faith.to_csv(os.path.join(RESULTS_B16_DIR, "faithfulness_bootstrap_holm.csv"), index=False)
        print("\n=== 4. FAITHFULNESS PAIRED BOOTSTRAP 95% CI + HOLM (7 PAIRS) ===")
        print(df_faith.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 5. Weight Sensitivity Table (Recomputed from Per-Question TEST)
    sens_rows = []
    for a in ALGO_ORDER:
        row = {"Method": DISPLAY_NAMES[a]}
        for p_name, pw in WEIGHT_PROFILES.items():
            row[p_name] = round(float(get_q_vec(test16, a, bounds, "q_fitness", weights=pw).mean()), 4)
        sens_rows.append(row)
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(os.path.join(RESULTS_B16_DIR, "weight_sensitivity_B16.csv"), index=False)
    print("\n=== 5. WEIGHT SENSITIVITY ANALYSIS (UNSEEN TEST) ===")
    print(df_sens.to_string(index=False))


if __name__ == "__main__":
    main()
