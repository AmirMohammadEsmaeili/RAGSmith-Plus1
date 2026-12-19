"""
Global configuration, 8D mixed search space, models, objective weights, and paths for RAGSmith+.
Override the base directory by setting the environment variable RAGSMITH_BASE_DIR.
"""
import os

# Base directory (defaults to repository root; set RAGSMITH_BASE_DIR for Google Drive / Colab)
BASE_DIR = os.environ.get("RAGSMITH_BASE_DIR", os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_B16_DIR = os.path.join(BASE_DIR, "results")
RESULTS_B32_DIR = os.path.join(BASE_DIR, "results_B32")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")

# Pretrained Models
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
TIKTOKEN_ENCODING = "cl100k_base"

# Pipeline & Batching Settings
CONTEXT_TOKEN_LIMIT = 1400
LLM_MAX_INPUT_LENGTH = 3072
GEN_MAX_NEW_TOKENS = 64
JUDGE_MAX_NEW_TOKENS = 20
GEN_BATCH_SIZE = 2
JUDGE_BATCH_SIZE = 4

# Reproducibility & Evaluation Budgets
SPLIT_SEED = 42
SEEDS = [42, 100, 2025]
B_MAX_PRIMARY = 16.0
B_MAX_SCALING = 32.0
PER_DOC_FULL = 2
PER_DOC_FAST = 1

# 5-Criteria Objective Weights: (Faithfulness, Ret@5, AnsAlign, Latency, Tokens)
DEFAULT_WEIGHTS = (0.30, 0.25, 0.25, 0.10, 0.10)

WEIGHT_PROFILES = {
    "Balanced (Default)": (0.30, 0.25, 0.25, 0.10, 0.10),
    "Accuracy-Focused": (0.40, 0.25, 0.25, 0.05, 0.05),
    "Faithfulness-First": (0.50, 0.20, 0.20, 0.05, 0.05),
    "Low-Cost / Edge": (0.20, 0.15, 0.15, 0.25, 0.25),
}

# 8-Dimensional Mixed Search Space (118,800 valid discretized configurations)
SEARCH_SPACE = {
    "C": [128, 256, 384, 512],          # Offline: Chunk size (tokens)
    "O": [0, 32, 64, 128],              # Offline: Chunk overlap (0 <= O < C)
    "K": [1, 2, 3, 4, 5],               # Online discrete: Top-K passages
    "R": [0, 1],                        # Online discrete: Chunk-level Cross-Encoder reranker
    "P_o": ["desc", "u_shape"],         # Online discrete: Prompt ordering policy
    "alpha": (0.0, 1.0),                # Continuous (step 0.1): Dense vs BM25 fusion weight
    "tau": (0.0, 0.5),                  # Continuous (step 0.1): Similarity threshold
    "rho": (0.0, 0.5),                  # Continuous (step 0.1): Lightweight sentence compression ratio
}

# Fixed Baselines & DEV Calibration Extremes
NAIVE_RAG_CONFIG = {
    "C": 256, "O": 32, "K": 3, "R": 0, "P_o": "desc",
    "alpha": 1.0, "tau": 0.0, "rho": 0.0,
}

CALIBRATION_LIGHT_CONFIG = {
    "C": 128, "O": 0, "K": 1, "R": 0, "P_o": "desc",
    "alpha": 0.5, "tau": 0.0, "rho": 0.5,
}

CALIBRATION_HEAVY_CONFIG = {
    "C": 512, "O": 64, "K": 5, "R": 1, "P_o": "u_shape",
    "alpha": 0.5, "tau": 0.0, "rho": 0.0,
}

# Algorithm Metadata for Analysis & Plotting
ALGO_ORDER = [
    "Naive_RAG", "Random_Search", "RAGSmith_GA",
    "RAGSmithPlus_GA", "Memetic_GA_SA", "RAGSmith_GA_PSO", "RAGSmith_IA_SA",
]
OPT_ALGOS = [a for a in ALGO_ORDER if a != "Naive_RAG"]
SCALING_ALGOS = ["Random_Search", "Memetic_GA_SA", "RAGSmith_GA_PSO"]

DISPLAY_NAMES = {
    "Naive_RAG": "Naive RAG",
    "Random_Search": "Random Search",
    "RAGSmith_GA": "RAGSmith-GA",
    "RAGSmithPlus_GA": "RAGSmith+-GA",
    "Memetic_GA_SA": "Memetic GA-SA",
    "RAGSmith_GA_PSO": "RAGSmith GA-PSO",
    "RAGSmith_IA_SA": "RAGSmith IA-SA",
}

COLORS = {
    "Naive_RAG": "#7f7f7f",
    "Random_Search": "#bcbd22",
    "RAGSmith_GA": "#d62728",
    "RAGSmithPlus_GA": "#ff7f0e",
    "Memetic_GA_SA": "#1f77b4",
    "RAGSmith_GA_PSO": "#2ca02c",
    "RAGSmith_IA_SA": "#9467bd",
}
