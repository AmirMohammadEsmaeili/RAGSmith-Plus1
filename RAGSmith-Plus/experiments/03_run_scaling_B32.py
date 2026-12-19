"""
گام ۳: مطالعه تکمیلی مقیاس‌پذیری افق بودجه (B_max = 32) با شروع گرم از Naive RAG
برای دو الگوریتم ترکیبی (Memetic GA-SA و RAGSmith GA-PSO) و شروع سرد برای Random Search
در سه بذر تصادفی مستقل و ارزیابی نهایی روی ۳۰ پرسش دیده‌نشده TEST.

نحوه اجرا:
    python experiments/03_run_scaling_B32.py
"""
import gc
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    B_MAX_SCALING,
    CONTEXT_TOKEN_LIMIT,
    DATA_DIR,
    DEFAULT_WEIGHTS,
    DISPLAY_NAMES,
    GEN_BATCH_SIZE,
    JUDGE_BATCH_SIZE,
    RESULTS_B16_DIR,
    RESULTS_B32_DIR,
    SCALING_ALGOS,
    SEEDS,
)
from src.data_utils import load_split
from src.evaluator import FastEvalRAG, attach_per_question_fitness
from src.optimizers import run_memetic_ga_sa, run_ragsmith_ga_pso, run_random_search


def run_opt_b32(opt_docs, bounds):
    os.makedirs(RESULTS_B32_DIR, exist_ok=True)
    runners = {
        "Random_Search": lambda ev, s: run_random_search(ev, seed=s, B_max=B_MAX_SCALING),
        "Memetic_GA_SA": lambda ev, s: run_memetic_ga_sa(ev, seed=s, B_max=B_MAX_SCALING, warm_start=True),
        "RAGSmith_GA_PSO": lambda ev, s: run_ragsmith_ga_pso(ev, seed=s, B_max=B_MAX_SCALING, warm_start=True),
    }

    total_runs = len(SEEDS) * len(SCALING_ALGOS)
    counter = 0
    for seed in SEEDS:
        print(f"\n---------------- OPT SEED {seed} (B_max = {B_MAX_SCALING}) ----------------")
        for algo_name in SCALING_ALGOS:
            counter += 1
            out_path = os.path.join(RESULTS_B32_DIR, f"opt_{algo_name}_seed{seed}.json")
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
            run_result = runners[algo_name](evaluator, seed)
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


def run_test_b32(test_docs, bounds):
    total_q = sum(len(d["questions"]) for d in test_docs)
    ckpt_b32 = os.path.join(RESULTS_B32_DIR, "test_full_results_B32.json")
    ckpt_b16 = os.path.join(RESULTS_B16_DIR, "test_full_results.json")

    test_b32 = json.load(open(ckpt_b32, "r", encoding="utf-8")) if os.path.exists(ckpt_b32) else {}
    test_b16 = json.load(open(ckpt_b16, "r", encoding="utf-8")) if os.path.exists(ckpt_b16) else {}

    evaluator = FastEvalRAG(
        test_docs, bounds=bounds, weights=DEFAULT_WEIGHTS,
        gen_batch_size=GEN_BATCH_SIZE, judge_batch_size=JUDGE_BATCH_SIZE,
        context_token_limit=CONTEXT_TOKEN_LIMIT,
    )

    config_cache = {}
    for rec in list(test_b16.values()) + list(test_b32.values()):
        if isinstance(rec, dict) and "config" in rec and "test_eval" in rec:
            cfg_key = str(evaluator.make_key(rec["config"], total_q))
            config_cache[cfg_key] = attach_per_question_fitness(rec["test_eval"], bounds, DEFAULT_WEIGHTS)

    for seed in SEEDS:
        for algo_name in SCALING_ALGOS:
            entry_id = f"{algo_name}_seed{seed}"
            if entry_id in test_b32:
                print(f"[SKIP]  {entry_id}")
                continue
            with open(os.path.join(RESULTS_B32_DIR, f"opt_{algo_name}_seed{seed}.json"), "r", encoding="utf-8") as f:
                cfg = json.load(f)["best_config"]
            cfg_key = str(evaluator.make_key(cfg, total_q))
            if cfg_key in config_cache:
                res = config_cache[cfg_key]
                print(f"[REUSE] {entry_id} -> TEST Loss: {res['fitness']}")
            else:
                print(f"[RUN]   Evaluating {entry_id} (B=32) on {total_q} unseen TEST questions...")
                res = evaluator.evaluate(cfg, per_doc=None, return_per_question=True)
                res = attach_per_question_fitness(res, bounds, DEFAULT_WEIGHTS)
                config_cache[cfg_key] = res
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"   -> TEST Loss: {res['fitness']} | Faith: {res['faithfulness']} | Tokens: {res['tokens']}")

            test_b32[entry_id] = {
                "algorithm": algo_name, "seed": seed, "config": cfg, "test_eval": res
            }
            with open(ckpt_b32, "w", encoding="utf-8") as f:
                json.dump(test_b32, f, indent=2)

    if test_b16:
        comp_rows = []
        for b_label, r_dir, t_dict in [("B=16", RESULTS_B16_DIR, test_b16), ("B=32", RESULTS_B32_DIR, test_b32)]:
            for algo in SCALING_ALGOS:
                opt_fits, idx_misses, idx_hits, eval_hits = [], [], [], []
                test_fits, faiths, rets, rels, toks, lats = [], [], [], [], [], []
                for s in SEEDS:
                    with open(os.path.join(r_dir, f"opt_{algo}_seed{s}.json"), "r", encoding="utf-8") as f:
                        od = json.load(f)
                    opt_fits.append(od["best_opt_result"]["fitness"])
                    idx_misses.append(od["idx_misses"])
                    idx_hits.append(od["idx_hit_rate"] * 100.0)
                    eval_hits.append(od["eval_hit_rate"] * 100.0)
                    te = t_dict[f"{algo}_seed{s}"]["test_eval"]
                    test_fits.append(te["fitness"]); faiths.append(te["faithfulness"])
                    rets.append(te["retrieval"]); rels.append(te["answer_rel"])
                    toks.append(te["tokens"]); lats.append(te["latency_s"])
                comp_rows.append({
                    "Method": DISPLAY_NAMES[algo], "Budget": b_label,
                    "OPT_Loss": round(float(np.mean(opt_fits)), 4),
                    "TEST_Loss_Mean": round(float(np.mean(test_fits)), 4),
                    "TEST_Loss_Std": round(float(np.std(test_fits, ddof=1)), 4),
                    "Faithfulness": round(float(np.mean(faiths)), 4),
                    "Retrieval": round(float(np.mean(rets)), 4),
                    "AnsAlign": round(float(np.mean(rels)), 4),
                    "Tokens": round(float(np.mean(toks)), 1),
                    "Latency_s": round(float(np.mean(lats)), 3),
                    "Idx_Misses": round(float(np.mean(idx_misses)), 2),
                    "C_idx_Hit_Pct": round(float(np.mean(idx_hits)), 1),
                    "C_eval_Hit_Pct": round(float(np.mean(eval_hits)), 1),
                })
        pd.DataFrame(comp_rows).to_csv(
            os.path.join(RESULTS_B32_DIR, "budget_scaling_B16_vs_B32.csv"), index=False
        )
    print("\nB_max = 32 scaling study completed successfully.")


def main():
    opt_docs = load_split(DATA_DIR, "opt")
    test_docs = load_split(DATA_DIR, "test")
    with open(os.path.join(DATA_DIR, "calibration.json"), "r", encoding="utf-8") as f:
        bounds = json.load(f)

    run_opt_b32(opt_docs, bounds)
    run_test_b32(test_docs, bounds)


if __name__ == "__main__":
    main()
