# RAGSmith+: Cost-Aware Multi-Criteria Optimization of Modular RAG Pipelines

This repository contains the modular Python implementation, experimental runners, nonparametric statistical validation pipeline, figure generation scripts, and original Google Colab notebook for the bachelor's thesis:

> **Cost-Aware Multi-Criteria Optimization of Modular RAG Pipelines via Two Hybrid Algorithms (`Memetic GA-SA` and `GA-PSO`) and a Cost-Aware Simulated Annealing Algorithm (`IA-SA`)**
>
> *Author:* Amirmohammad Esmaeili (B.Sc. in Computer Science)

---

## Overview

**RAGSmith+** formulates modular Retrieval-Augmented Generation (RAG) hyperparameter tuning as a constrained, noisy, 5-criteria black-box optimization problem over an **8-dimensional mixed search space** (118,800 valid discretized configurations):

* **Offline indexing variables ($M_{\text{off}}$):** Chunk Size $C \in \{128, 256, 384, 512\}$, Chunk Overlap $O \in \{0, 32, 64, 128\}$ ($0 \le O < C$).
* **Online discrete variables ($M_{\text{on}}$):** Top-$K \in \{1..5\}$, Chunk-Level Cross-Encoder Reranker $R \in \{0, 1\}$, Prompt Ordering $P_o \in \{\text{desc}, \text{u\_shape}\}$.
* **Online continuous variables ($\theta$, step $0.1$):** Hybrid Fusion Weight $\alpha \in [0, 1]$, Similarity Threshold $\tau \in [0, 0.5]$, Lightweight Sentence Compression Ratio $\rho \in [0, 0.5]$.

### Evaluated Methods (7 Total)
* **Baselines:** `Naive RAG` (fixed), `Random Search`, accuracy-only `RAGSmith-GA`, and cost-aware `RAGSmith+-GA`.
* **Two hybrid algorithms:** `Memetic GA-SA` (outer GA + inner multi-fidelity SA) and `RAGSmith GA-PSO` (outer GA + inner multi-fidelity PSO).
* **One single-solution cost-aware algorithm:** `RAGSmith IA-SA` (Index-Aware Simulated Annealing with asymmetric neighborhood $p_{\text{fast}}=0.80$).

---

## Repository Structure

```text
RAGSmith-Plus/
├── config.py                           # Global search space, weights, seeds, models, and paths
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
├── analysis/                           # Statistical analysis & plotting (CPU only)
│   ├── statistical_tests.py            # Friedman, 21-pair & 8-pair Wilcoxon-Holm, 7-pair bootstrap CI
│   └── plot_figures.py                 # Reproduces all 6 publication figures (300 DPI)
├── notebooks/
│   └── RAGSmith_Plus_Colab.ipynb       # Original Google Colab notebook (cleaned for GitHub rendering)
├── data/                               # Place dev.json, opt.json, test.json, calibration.json here
├── results/                            # Place B=16 JSON/CSV outputs here
├── results_B32/                        # Place B=32 JSON/CSV outputs here
└── figures/                            # Generated 300 DPI figures
```

---

## Summary of Main Results (Unseen TEST Split, 30 Questions, 3 Seeds)

### Primary Benchmark ($B_{\max} = 16$, Cold-Start)

| Method | OPT Loss (↓) | TEST Loss (↓) | Faithfulness (↑) | Ret@5 (↑) | AnsAlign (↑) | Tokens (↓) | Latency s (↓) | Full Rebuilds (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive RAG | 0.3121 | 0.2931 ± 0.0000 | 0.7333 | **0.9667** | 0.8791 | 839.6 | 4.122 | 1.00 (fixed) |
| Random Search | 0.1276 | **0.2089 ± 0.0111** | 0.7489 | 0.9574 | 0.8885 | **375.1** | **3.343** | 10.67 |
| RAGSmith-GA | 0.1569 | 0.2546 ± 0.0073 | 0.7622 | 0.9639 | 0.9007 | 715.0 | 3.823 | 6.33 |
| RAGSmith+-GA | **0.1178** | 0.2380 ± 0.0267 | 0.7444 | 0.9523 | 0.8700 | 478.4 | 3.614 | 6.33 |
| Memetic GA-SA | 0.1239 | 0.2103 ± 0.0118 | **0.7755** | 0.9496 | **0.9058** | 439.3 | 3.468 | 6.00 |
| RAGSmith GA-PSO | 0.1211 | 0.2177 ± 0.0193 | 0.7511 | 0.9472 | 0.8807 | 410.8 | 3.375 | **4.00** |
| RAGSmith IA-SA | 0.1374 | 0.2397 ± 0.0298 | 0.7445 | 0.9482 | 0.8774 | 496.0 | 3.632 | **4.00** |

### Key Empirical Findings
* **Cost-aware objective drives the primary gains:** All five cost-aware methods significantly outperform `Naive RAG` on 5-criteria scalar loss ($p_{\text{holm}} \le 0.0174$ across all 21 pairs). Under this normalization and weight configuration, 81.8% of `Memetic GA-SA`'s loss reduction over `Naive RAG` comes from latency/token savings and 18.2% from quality improvements.
* **Comparison with Random Search:** On scalar loss, `Random Search` ties `Memetic GA-SA` at $B=16$ ($p_{\text{holm}} = 0.7636$) and achieves the lowest loss at $B=32$ (`0.1960` vs. `0.2109` for `Memetic GA-SA`, $p_{\text{holm}} = 0.0193$; and `0.2082` for `GA-PSO`, borderline $p_{\text{holm}} = 0.0547$ across 8 pairs), illustrating **HPO overfitting** when exploiting a small fixed OPT subset (10 questions).
* **Strengths of the proposed methods:** `Memetic GA-SA` achieves the highest numerical Faithfulness at $B=16$ (`0.7755`; exploratory $+0.0267$ over `Random Search`, $p_{\text{raw}}=0.0450$, $p_{\text{holm}}=0.3150$ across 7 pairs) and ranks #1 numerically in Accuracy-Focused (`0.1794`) and Faithfulness-First (`0.1946`) profiles. Meanwhile, `GA-PSO` and `IA-SA` cut full index rebuilds by 62.5% at $B=16$ (and 50.0% at $B=32$), although the causal contribution of caching was not isolated from algorithm operator design.

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset & Calibrate on DEV (GPU required)
Clone the benchmark dataset from [RAGSmith](https://github.com/yAquila/RAGSmith) (`programming_10` folder) and run:
```bash
python experiments/01_prepare_and_calibrate.py --raw-dir /path/to/RAGSmith/rag_pipeline/default_datasets/programming_10
```

### 3. Run Experiments (GPU required — tested on NVIDIA T4 16GB)
```bash
# Primary 7-method benchmark (B_max = 16)
python experiments/02_run_benchmark_B16.py

# Supplementary budget horizon scaling study (B_max = 32, warm-start)
python experiments/03_run_scaling_B32.py
```

### 4. Statistical Analysis & Figure Generation (CPU only)
With saved JSON/CSV results placed in `data/`, `results/`, and `results_B32/`:
```bash
python analysis/statistical_tests.py
python analysis/plot_figures.py
```

To point scripts at a Google Drive directory in Colab:
```bash
export RAGSMITH_BASE_DIR="/content/drive/MyDrive/RAGSmith_Plus_Project"
```
