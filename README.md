<div align="center">

# RAGSmith+: Cost-Aware Multi-Criteria Optimization for Modular RAG Pipelines

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C.svg?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LLM](https://img.shields.io/badge/LLM-Qwen2.5--7B--Instruct-6f42c1.svg?style=flat-square)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
[![Colab](https://img.shields.io/badge/Open%20in-Google%20Colab-F9AB00.svg?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/<YOUR_USERNAME>/RAGSmith-Plus/blob/main/notebooks/RAGSmith_Plus_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

*A reproducible, leakage-free benchmarking framework for joint discrete–continuous hyperparameter optimization of modular Retrieval-Augmented Generation (RAG) pipelines under matched evaluation budgets.*

</div>

---

## Overview

Hyperparameter tuning in Retrieval-Augmented Generation (RAG) is a noisy, multi-criteria black-box optimization problem: modifying offline indexing parameters (chunk size $C$, overlap $O$) triggers full corpus re-indexing, while online retrieval and context parameters jointly affect **answer quality** and **token/latency costs**.

**RAGSmith+** extends accuracy-only RAG configuration search along four axes:

1. **5-Criteria Cost-Aware Objective:** Jointly optimizes **Faithfulness**, **Span-Level Retrieval (`Ret@5`)**, **Reference-Answer Alignment (`AnsAlign`)**, **Latency**, and **Token Consumption** using `DEV`-calibrated min–max normalization.
2. **8D Mixed Discrete–Continuous Search Space (118,800 valid configs):** Tunes chunking, hybrid Dense+BM25 fusion, Cross-Encoder reranking, similarity thresholding, U-shaped prompt ordering, and lightweight sentence-level compression.
3. **Two-Layer Caching Architecture ($C_{\text{idx}} + C_{\text{eval}}$):** Separates offline index caching from online evaluation caching so inner-loop continuous refinement avoids repeated index rebuilds.
4. **Two Hybrid Metaheuristics + Index-Aware SA:** Evaluates **Memetic GA-SA** and **RAGSmith GA-PSO** (two hybrid algorithms) alongside **RAGSmith IA-SA** (a single-solution, cost-aware Simulated Annealing algorithm) against four baselines (`Naive RAG`, `Random Search`, accuracy-only `RAGSmith-GA`, and `RAGSmith+-GA`) across two budget horizons ($B_{\max}=16$ and $B_{\max}=32$).

---

## Modular RAG Architecture & Search Space

| Layer | Parameter | Domain / Type | Role in Pipeline |
| :--- | :---: | :--- | :--- |
| **Offline (Indexing)** | $C$ | $\{128, 256, 384, 512\}$ (Discrete) | Fixed token chunk size (`cl100k_base`) |
| **Offline (Indexing)** | $O$ | $\{0, 32, 64, 128\},\; 0 \le O < C$ (Discrete) | Inter-chunk token overlap |
| **Online (Retrieval)** | $K$ | $\{1, 2, 3, 4, 5\}$ (Discrete) | Number of retrieved passages passed to LLM |
| **Online (Retrieval)** | $R$ | $\{0, 1\}$ (Binary) | Chunk-level Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`) |
| **Online (Retrieval)** | $\alpha$ | $[0.0, 1.0]$ (Continuous, step $0.1$) | Hybrid fusion weight ($\alpha \cdot \text{FAISS} + (1-\alpha)\cdot \text{BM25}$) |
| **Online (Post-Proc)** | $\tau$ | $[0.0, 0.5]$ (Continuous, step $0.1$) | Minimum relevance threshold for passage filtering |
| **Online (Context)** | $P_o$ | $\{\text{desc}, \text{u\_shape}\}$ (Categorical) | Passage ordering to mitigate *Lost-in-the-Middle* |
| **Online (Context)** | $\rho$ | $[0.0, 0.5]$ (Continuous, step $0.1$) | Extractive sentence compression ratio *(uses MiniLM Cross-Encoder when $\rho > 0.05$, even if $R=0$)* |

### 5-Criteria Objective Function (Minimized)

$$\mathcal{L}(x) = 0.30\,(1 - \text{Faithfulness}) + 0.25\,(1 - \text{Ret@5}) + 0.25\,(1 - \text{AnsAlign}) + 0.10\,\widehat{\text{Latency}} + 0.10\,\widehat{\text{Tokens}}$$

- **Generator & Judge:** `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 quantized, deterministic greedy decoding)
- **Dense Retriever:** `BAAI/bge-small-en-v1.5` + `FAISS IndexFlatIP` (exact inner product)
- **Sparse Retriever:** `BM25Okapi`
- **Reranker & Compressor:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Leakage-Free Protocol:** Document-level split (`seed=42`) into `DEV` (2 docs / 20 Qs, calibration only), `OPT` (5 docs / 50 Qs; fixed `qs[:2]` = 10 Qs for full eval and `qs[:1]` = 5 Qs for fast eval), and unseen `TEST` (3 docs / 30 Qs, evaluated across 3 random seeds: `42, 100, 2025`).

---

## Main Results (Unseen `TEST` Split, $B_{\max} = 16$)

All metrics are averaged across 3 independent random seeds on 30 unseen test questions. Only the best value per column is bolded (among search methods for `Rebuilds` and cache columns).

| Method | TEST Loss ($\downarrow$) | Faithfulness ($\uparrow$) | Ret@5 ($\uparrow$) | AnsAlign ($\uparrow$) | Avg Tokens ($\downarrow$) | Latency (s) ($\downarrow$) | Rebuilds ($\downarrow$) | $C_{\text{idx}}$ Hit % | $C_{\text{eval}}$ Hit % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive RAG** *(Baseline)* | 0.2931 ± 0.0000 | 0.7333 | **0.9667** | 0.8791 | 839.6 | 4.122 | 1.00 *(fixed)* | 0.0% | 0.0% |
| **RAGSmith-GA** *(Accuracy-Only)* | 0.2546 ± 0.0073 | 0.7622 | 0.9639 | 0.9007 | 715.0 | 3.823 | 6.33 | 60.4% | 24.8% |
| **RAGSmith+-GA** | 0.2380 ± 0.0267 | 0.7444 | 0.9523 | 0.8700 | 478.4 | 3.614 | 6.33 | 60.4% | 7.2% |
| **RAGSmith IA-SA** *(Single-Sol.)* | 0.2397 ± 0.0298 | 0.7445 | 0.9482 | 0.8774 | 496.0 | 3.632 | **4.00** | 75.0% | 15.2% |
| **RAGSmith GA-PSO** *(Hybrid)* | 0.2177 ± 0.0193 | 0.7511 | 0.9472 | 0.8807 | 410.8 | 3.375 | **4.00** | **81.7%** | **26.3%** |
| **Memetic GA-SA** *(Hybrid)* | 0.2103 ± 0.0118 | **0.7755** | 0.9496 | **0.9058** | 439.3 | 3.468 | 6.00 | 71.4% | 18.5% |
| **Random Search** | **0.2089 ± 0.0111** | 0.7489 | 0.9574 | 0.8885 | **375.1** | **3.343** | 10.67 | 33.3% | 0.0% |

### Supplementary Budget Horizon Scaling ($B_{\max} = 32$, Warm-Start for Hybrid Methods)

| Method | Budget / Init | OPT Loss ($\downarrow$) | TEST Loss ($\downarrow$) | Gen Gap | Faithfulness ($\uparrow$) | Avg Tokens ($\downarrow$) | Rebuilds ($\downarrow$) | $C_{\text{idx}}$ / $C_{\text{eval}}$ Hit % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Search** | $B=32$ *(Cold)* | 0.1107 | **0.1960 ± 0.0128** | 0.0853 | 0.7478 | **328.5** | 14.00 | 56.2% / 0.0% |
| **Memetic GA-SA** | $B=32$ *(Warm)* | **0.1019** | 0.2109 ± 0.0231 | 0.1090 | **0.7633** | 380.2 | **7.00** | 82.7% / **34.2%** |
| **RAGSmith GA-PSO** | $B=32$ *(Warm)* | 0.1075 | 0.2082 ± 0.0090 | 0.1007 | **0.7633** | 482.0 | **7.00** | **85.0%** / 29.2% |

---

## Key Empirical Takeaways

- **Cost-Aware Objective Drives the Primary Gains:** All five cost-aware methods significantly outperform `Naive RAG` on 5-criteria loss ($p_{\text{holm}} \le 0.0174$ across all 21 pairs on the 30 paired test questions; Friedman omnibus $\chi^2 = 77.06,\; p = 1.45 \times 10^{-14}$ for loss and $\chi^2 = 173.94,\; p = 6.55 \times 10^{-35}$ for tokens). Under this normalization and weight configuration, **81.8%** of `Memetic GA-SA`'s loss reduction vs. `Naive RAG` (`-28.25%` loss, `-47.68%` tokens) comes from latency/token savings and **18.2%** from quality improvements.
- **Rigorous 21-Pair Statistical Picture ($B_{\max}=16$):** Across all 21 pairwise Wilcoxon signed-rank tests (Holm–Bonferroni corrected, comparing final configurations across 30 unseen questions at $n=3$ algorithm seeds), `Memetic GA-SA` significantly beats `Naive RAG` (`28–2`, $p_{\text{holm}} = 6.2 \times 10^{-5}$) and `RAGSmith-GA` (`24–6`, $p_{\text{holm}} = 0.0057$), while differences vs. `RAGSmith+-GA` and `IA-SA` are borderline non-significant ($p_{\text{holm}} = 0.0551$) and it ties `Random Search` ($p_{\text{holm}} = 0.7636$).
- **Exploratory Faithfulness & Weight Sensitivity:** At $B_{\max}=16$, `Memetic GA-SA` records the highest numerical Faithfulness (`0.7755`; $+0.0267$ vs. `Random Search`, 95% bootstrap CI `[+0.0033, +0.0522]`, $p_{\text{raw}}=0.0450$, Holm-adjusted $p_{\text{holm}}=0.3150$ across 7 pairs—an exploratory observation subject to self-judge bias) and ranks **#1 numerically** in *Accuracy-Focused* (`0.1794`) and *Faithfulness-First* (`0.1946`) profiles, whereas `Random Search` leads numerically in *Balanced* (`0.2089`) and *Low-Cost / Edge* (`0.3110`).
- **HPO Overfitting at $B_{\max}=32$:** Extending the budget with warm-start improves `Memetic GA-SA` on `OPT` by 17.8% (`0.1019`) without improving `TEST` (`0.2109`, $p_{\text{holm}}=0.616$), while `Random Search` achieves the lowest `TEST` loss (`0.1960`; significant vs. `Memetic` at $p_{\text{holm}}=0.0193$ and borderline vs. `GA-PSO` at $p_{\text{holm}}=0.0547$ across 8 comparisons). This underscores the need for dynamic `OPT` resampling when exploiting small optimization splits.
- **Re-Indexing Reduction & Caveats:** `GA-PSO` and `IA-SA` cut full index rebuilds by **62.5%** at $B=16$ (`4.00` vs. `10.67`), and `Memetic`/`GA-PSO` by **50.0%** at $B=32$ (`7.00` vs. `14.00`). However, no cache-off ablation was run to separate caching from operator design, `C_eval` hits without budget deduction may make effective evaluation counts unequal, and indexing accounted for only `0.8%–2.3%` of wall time on the 5-document `OPT` split.

---

## Visual Summary

| Optimization Convergence (`OPT`, $B_{\max}=16$) | Quality vs. Token Cost Trade-Off (`TEST`) |
| :---: | :---: |
| ![Convergence](figures/fig1_convergence.png) | ![Pareto](figures/fig2_pareto_quality_cost.png) |

| Unseen `TEST` Performance Breakdown | Full Index Rebuilds & Linear Extrapolation |
| :---: | :---: |
| ![Test Bars](figures/fig3_test_comparison_bars.png) | ![Cache Scalability](figures/fig4_cache_and_scalability.png) |

<details>
<summary><b>Click to view Weight Sensitivity Analysis (Figure 5)</b></summary>
<br>
<p align="center">
  <img src="figures/fig5_weight_sensitivity.png" alt="Weight Sensitivity Analysis" width="85%">
</p>
</details>

<details>
<summary><b>Click to view Budget Horizon Scaling Study: B=16 vs. B=32 (Figure 6)</b></summary>
<br>
<p align="center">
  <img src="figures/fig6_budget_scaling_B16_vs_B32.png" alt="Budget Horizon Scaling" width="85%">
</p>
</details>

---

## Repository Structure

```text
RAGSmith-Plus/
├── config.py                           # Search space, objective weights, seeds, models, and paths
├── requirements.txt                    # Python dependencies
├── src/                                # Core modular package
│   ├── models.py                       # Lazy loaders for BGE, MiniLM, tiktoken, and 4-bit Qwen2.5-7B
│   ├── data_utils.py                   # Leakage-free document-level splits (DEV/OPT/TEST) & qs[:per_doc]
│   ├── indexing.py                     # Fixed-token chunking with spans & Layer-1 IndexCache (C_idx)
│   ├── rag_pipeline.py                 # Hybrid FAISS+BM25 retrieval, reranking, U-shape & compression
│   ├── evaluator.py                    # FastEvalRAG (Layer-2 C_eval, batched LLM gen/judge, Ret@5)
│   └── optimizers.py                   # BudgetTracker & all 6 optimization algorithms (B=16 & B=32)
├── experiments/                        # End-to-end experiment scripts (GPU required)
│   ├── 01_prepare_and_calibrate.py     # Build DEV/OPT/TEST splits & calibrate DEV bounds
│   ├── 02_run_benchmark_B16.py         # Primary B_max = 16 benchmark (7 methods x 3 seeds)
│   └── 03_run_scaling_B32.py           # Supplementary B_max = 32 scaling study (warm-start)
├── analysis/                           # Statistical validation & plotting (CPU only)
│   ├── statistical_tests.py            # Friedman, 21-pair & 8-pair Wilcoxon-Holm, 7-pair bootstrap CI
│   └── plot_figures.py                 # Generates all 6 publication figures (300 DPI)
├── notebooks/
│   └── RAGSmith_Plus_Colab.ipynb       # Original Google Colab notebook (cleaned for GitHub rendering)
├── data/                               # DEV/OPT/TEST JSON splits & calibration.json
├── results/                            # B_max = 16 JSON/CSV outputs & statistical tables
├── results_B32/                        # B_max = 32 JSON/CSV outputs & scaling comparison
├── figures/                            # 300 DPI publication figures (fig1–fig6)
└── README.md
