"""
Step 1: Prepare leakage-free document-level splits (DEV / OPT / TEST) from raw RAGSmith
JSON files (optional) and calibrate min/max latency & token normalization bounds on DEV.

Usage:
    python experiments/01_prepare_and_calibrate.py --raw-dir /path/to/programming_10
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    CALIBRATION_HEAVY_CONFIG,
    CALIBRATION_LIGHT_CONFIG,
    CONTEXT_TOKEN_LIMIT,
    DATA_DIR,
    GEN_BATCH_SIZE,
    JUDGE_BATCH_SIZE,
)
from src.data_utils import load_split, prepare_dataset_splits
from src.evaluator import FastEvalRAG


def main():
    parser = argparse.ArgumentParser(description="Prepare DEV/OPT/TEST splits and calibrate DEV bounds.")
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help="Path to raw RAGSmith `programming_10` folder (omit if data/dev.json already exists).",
    )
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    if args.raw_dir:
        prepare_dataset_splits(args.raw_dir, DATA_DIR)

    dev_docs = load_split(DATA_DIR, "dev")
    print(f"Running DEV calibration on {len(dev_docs)} docs ({sum(len(d['questions']) for d in dev_docs)} questions)...")

    t0 = time.perf_counter()
    evaluator = FastEvalRAG(
        dev_docs,
        gen_batch_size=GEN_BATCH_SIZE,
        judge_batch_size=JUDGE_BATCH_SIZE,
        context_token_limit=CONTEXT_TOKEN_LIMIT,
    )

    res_light = evaluator.evaluate(CALIBRATION_LIGHT_CONFIG)
    res_heavy = evaluator.evaluate(CALIBRATION_HEAVY_CONFIG)

    bounds = {
        "lat_min": min(res_light["latency_s"], res_heavy["latency_s"]),
        "lat_max": max(res_light["latency_s"], res_heavy["latency_s"]),
        "tok_min": min(res_light["tokens"], res_heavy["tokens"]),
        "tok_max": max(res_light["tokens"], res_heavy["tokens"]),
    }

    cal_path = os.path.join(DATA_DIR, "calibration.json")
    with open(cal_path, "w", encoding="utf-8") as f:
        json.dump(bounds, f, indent=2)

    print(f"Calibration finished in {time.perf_counter() - t0:.1f}s -> saved to {cal_path}")
    print("Bounds:", bounds)


if __name__ == "__main__":
    main()
