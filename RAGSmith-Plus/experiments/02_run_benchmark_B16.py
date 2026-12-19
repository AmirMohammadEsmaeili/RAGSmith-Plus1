"""
Step 2: Run the primary B_max = 16 benchmark (Naive RAG + 6 optimizers x 3 seeds)
on OPT with per-run checkpointing, then evaluate all frozen winning configs on the
30 unseen TEST questions.

Usage:
    python experiments/02_run_benchmark_B16.py
"""
import gc
import json
import os
import sys
import time
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    B_MAX_PRIMARY,
    CONTEXT_TOKEN_LIMIT,
    DATA_DIR,
    DEFAULT_WEIGHTS,
    GEN_BATCH_SIZE,
    JUDGE_BATCH_SIZE,
    NAIVE_RAG_CONFIG,
    RESULTS_B16_DIR,
    SEEDS,
)
from src.data_utils import load_split
from src.evaluator import FastEvalRAG, attach_per_question_fitness
from src.optimizers import ALGORITHMS_B16


def save_opt_summary(results_dir):
    rows = []
    for seed in SEEDS:
        for algo_name in ALGORITHMS_B16.keys():
            fpath = os.path.join(results_dir, f"opt_{algo_name}_seed{seed}.json")
            if os.path.exists(fpath):
                with open(fpath, "r", encoding="utf-8") as f:
                    d = json.load(f)
                best = d["best_opt_result"]
                rows.append({
                    "algorithm": d["algorithm"],
                    "seed": d["seed"],
                    "opt_fitness": best["fitness"],
                    "opt_acc_only": best["acc_only"],
                    "opt_faithfulness": best["faithfulness"],
                    "opt_retrieval": best["retrieval"],
                    "opt_answer_rel": best["answer_rel"],
                    "opt_tokens": best["tokens"],
                    "opt_latency_s": best["latency_s"],
                    "budget_used": d["budget_used"],
                    "wall_time_s": d["wall_time_s"],
                    "idx_hits": d["idx_hits"],
                    "idx_misses": d["idx_misses"],
                    "idx_hit_rate": d["idx_hit_rate"],
                    "total_index_time_s": d["total_index_time_s"],
                    "eval_hit_rate": d["eval_hit_rate"],
                })
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(results_dir, "opt_summary.csv"), index=False)
        return df
    return None


def run_opt_phase(opt_docs, bounds):
    os.makedirs(RESULTS_B16_DIR, exist_ok=True)

    naive_path = os.path.join(RESULTS_B16_DIR, "opt_Naive_RAG.json")
    if not os.path.exists(naive_path):
        print("[RUN] Evaluating Naive_RAG on OPT...")
        naive_eval = FastEvalRAG(
            opt_docs, bounds=bounds, weights=DEFAULT_WEIGHTS,
            gen_batch_size=GEN_BATCH_SIZE, judge_batch_size=JUDGE_BATCH_SIZE,
            context_token_limit=CONTEXT_TOKEN_LIMIT,
        )
        naive_res = naive_eval.evaluate(NAIVE_RAG_CONFIG, per_doc=2)
        with open(naive_path, "w", encoding="utf-8") as f:
            json.dump(naive_res, f, indent=2)

    total_runs = len(SEEDS) * len(ALGORITHMS_B16)
    counter = 0
    for seed in SEEDS:
        print(f"\n================ OPT SEED {seed} (B_max = {B_MAX_PRIMARY}) ================")
        for algo_name, algo_fn in ALGORITHMS_B16.items():
            counter += 1
            out_path = os.path.join(RESULTS_B16_DIR, f"opt_{algo_name}_seed{seed}.json")
            if os.path.exists(out_path):
                print(f"[{counter}/{total_runs}] [SKIP] {algo_name} (seed={seed})")
                continue

            print(f"[{counter}/{total_runs}] [RUN]  {algo_name} (seed={seed})...")
            t0 = time.perf_counter()
            evaluator = FastEvalRAG(
                opt_docs, bounds=bounds, weights=DEFAULT_WEIGHTS,
                gen_batch_size=GEN_BATCH_SIZE, judge_batch_size=JUDGE_BATCH_SIZE,
                context_token_limit=CONTEXT_TOKEN_LIMIT,
            )
            run_result = algo_fn(evaluator, seed=seed, B_max=B_MAX_PRIMARY)

            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(run_result, f, indent=2)

            del evaluator
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            b_res = run_result["best_opt_result"]
            print(
                f"   -> DONE in {time.perf_counter() - t0:.1f}s | OPT Loss: {b_res['fitness']} | "
                f"Faith: {b_res['faithfulness']} | Tokens: {b_res['tokens']} | Rebuilds: {run_result['idx_misses']}"
            )
            save_opt_summary(RESULTS_B16_DIR)

    save_opt_summary(RESULTS_B16_DIR)


def run_test_phase(test_docs, bounds):
    total_q = sum(len(d["questions"]) for d in test_docs)
    ckpt_path = os.path.join(RESULTS_B16_DIR, "test_full_results.json")
    test_results = json.load(open(ckpt_path, "r", encoding="utf-8")) if os.path.exists(ckpt_path) else {}

    evaluator = FastEvalRAG(
        test_docs, bounds=bounds, weights=DEFAULT_WEIGHTS,
        gen_batch_size=GEN_BATCH_SIZE, judge_batch_size=JUDGE_BATCH_SIZE,
        context_token_limit=CONTEXT_TOKEN_LIMIT,
    )

    config_cache = {
        str(evaluator.make_key(rec["config"], total_q)): rec["test_eval"]
        for rec in test_results.values()
    }

    def eval_frozen(entry_id, algo_name, seed, cfg):
        if entry_id in test_results:
            print(f"[SKIP]  {entry_id}")
            return
        cfg_key = str(evaluator.make_key(cfg, total_q))
        if cfg_key in config_cache:
            res = config_cache[cfg_key]
            print(f"[REUSE] {entry_id} -> TEST Loss: {res['fitness']}")
        else:
            print(f"[RUN]   Evaluating {entry_id} on {total_q} unseen TEST questions...")
            res = evaluator.evaluate(cfg, per_doc=None, return_per_question=True)
            res = attach_per_question_fitness(res, bounds, DEFAULT_WEIGHTS)
            config_cache[cfg_key] = res
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"   -> TEST Loss: {res['fitness']} | Faith: {res['faithfulness']} | Tokens: {res['tokens']}")

        test_results[entry_id] = {
            "algorithm": algo_name, "seed": seed, "config": cfg, "test_eval": res
        }
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(test_results, f, indent=2)

    eval_frozen("Naive_RAG", "Naive_RAG", 0, NAIVE_RAG_CONFIG)
    for seed in SEEDS:
        for algo_name in ALGORITHMS_B16.keys():
            with open(os.path.join(RESULTS_B16_DIR, f"opt_{algo_name}_seed{seed}.json"), "r", encoding="utf-8") as f:
                best_cfg = json.load(f)["best_config"]
            eval_frozen(f"{algo_name}_seed{seed}", algo_name, seed, best_cfg)

    run_rows, per_q_rows = [], []
    for rec in test_results.values():
        ev = rec["test_eval"]
        run_rows.append({
            "algorithm": rec["algorithm"], "seed": rec["seed"],
            "test_fitness": ev["fitness"], "test_acc_only": ev["acc_only"],
            "test_faithfulness": ev["faithfulness"], "test_retrieval": ev["retrieval"],
            "test_answer_rel": ev["answer_rel"], "test_tokens": ev["tokens"],
            "test_latency_s": ev["latency_s"],
        })
        for q_idx, qr in enumerate(ev["per_question"]):
            per_q_rows.append({
                "algorithm": rec["algorithm"], "seed": rec["seed"],
                "q_idx": q_idx, "doc_id": qr["doc_id"],
                "q_fitness": qr["q_fitness"], "faithfulness": qr["faithfulness"],
                "retrieval": qr["retrieval"], "answer_rel": qr["answer_rel"],
                "tokens": qr["tokens"],
            })

    pd.DataFrame(run_rows).to_csv(os.path.join(RESULTS_B16_DIR, "test_summary_per_run.csv"), index=False)
    pd.DataFrame(per_q_rows).to_csv(os.path.join(RESULTS_B16_DIR, "test_per_question.csv"), index=False)
    print("\nPrimary B_max = 16 benchmark completed successfully.")


def main():
    opt_docs = load_split(DATA_DIR, "opt")
    test_docs = load_split(DATA_DIR, "test")
    with open(os.path.join(DATA_DIR, "calibration.json"), "r", encoding="utf-8") as f:
        bounds = json.load(f)

    run_opt_phase(opt_docs, bounds)
    run_test_phase(test_docs, bounds)


if __name__ == "__main__":
    main()
