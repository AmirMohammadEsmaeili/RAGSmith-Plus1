"""
FastEvalRAG evaluator with Layer-1 IndexCache (C_idx), Layer-2 EvaluationCache (C_eval),
span-level Retrieval@5, batched deterministic Qwen2.5-7B generation & judging, and
5-criteria cost-aware objective computation.
"""
import gc
import re
import time
import numpy as np

from config import (
    CONTEXT_TOKEN_LIMIT,
    DEFAULT_WEIGHTS,
    GEN_BATCH_SIZE,
    GEN_MAX_NEW_TOKENS,
    JUDGE_BATCH_SIZE,
    JUDGE_MAX_NEW_TOKENS,
    LLM_MAX_INPUT_LENGTH,
)
from src.data_utils import get_stratified_questions
from src.indexing import IndexCache
from src.models import get_tiktoken_encoder, load_llm_model, load_retrieval_models
from src.rag_pipeline import retrieve_and_prepare_context


def compute_retrieval_score(top5_chunks, q_item):
    """Computes span-level 0.5 * (Recall@5 + MRR@5) independent of chunk size C."""
    gold_spans = q_item.get("gold_spans", [])
    target_doc = q_item["doc_id"]

    if not gold_spans:
        hits = [1 if ch["doc_id"] == target_doc else 0 for ch in top5_chunks]
        recall = 1.0 if sum(hits) > 0 else 0.0
        mrr = next((1.0 / (idx + 1) for idx, h in enumerate(hits) if h == 1), 0.0)
        return 0.5 * (recall + mrr)

    covered_spans = set()
    first_hit_rank = None

    for rank_idx, ch in enumerate(top5_chunks):
        if ch["doc_id"] != target_doc:
            continue
        cs, ce = ch["start_char"], ch["end_char"]
        chunk_matched = False
        for s_idx, (gs, ge) in enumerate(gold_spans):
            if min(ce, ge) - max(cs, gs) > 0:
                covered_spans.add(s_idx)
                chunk_matched = True
        if chunk_matched and first_hit_rank is None:
            first_hit_rank = rank_idx + 1

    recall_5 = len(covered_spans) / len(gold_spans)
    mrr_5 = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0
    return 0.5 * (recall_5 + mrr_5)


def generate_llm_batch(messages_list, max_new_tokens=GEN_MAX_NEW_TOKENS, batch_size=GEN_BATCH_SIZE):
    """Memory-safe deterministic batched generation on GPU with automatic OOM fallback."""
    import torch

    llm_tokenizer, llm_model = load_llm_model()
    prompts = [
        llm_tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in messages_list
    ]

    indexed_prompts = sorted(enumerate(prompts), key=lambda x: len(x[1]))
    results = [""] * len(prompts)

    i = 0
    while i < len(indexed_prompts):
        batch_items = indexed_prompts[i : i + batch_size]
        batch_indices = [x[0] for x in batch_items]
        batch_texts = [x[1] for x in batch_items]

        try:
            inputs = llm_tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=LLM_MAX_INPUT_LENGTH,
            ).to("cuda")

            input_len = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                outputs = llm_model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=llm_tokenizer.pad_token_id,
                )

            gen_tokens = outputs[:, input_len:]
            decoded = llm_tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)

            for idx, text in zip(batch_indices, decoded):
                results[idx] = text.strip()

            del inputs, outputs, gen_tokens
            torch.cuda.empty_cache()
            i += batch_size

        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if batch_size > 1:
                batch_size = 1
                print("[Info] Switched to batch_size=1 for a long batch to prevent OOM.")
            else:
                raise

    return results


def attach_per_question_fitness(eval_res, bounds, weights=DEFAULT_WEIGHTS):
    """Computes exact 5-criteria scalar loss for every individual question record."""
    w1, w2, w3, w4, w5 = weights
    for q_rec in eval_res.get("per_question", []):
        lat_norm = float(np.clip(
            (q_rec["latency_s"] - bounds["lat_min"]) / max(1e-6, bounds["lat_max"] - bounds["lat_min"]),
            0.0, 1.5,
        ))
        tok_norm = float(np.clip(
            (q_rec["tokens"] - bounds["tok_min"]) / max(1e-6, bounds["tok_max"] - bounds["tok_min"]),
            0.0, 1.5,
        ))
        q_fit = (
            w1 * (1.0 - q_rec["faithfulness"])
            + w2 * (1.0 - q_rec["retrieval"])
            + w3 * (1.0 - q_rec["answer_rel"])
            + w4 * lat_norm
            + w5 * tok_norm
        )
        q_rec["q_fitness"] = round(q_fit, 5)
    return eval_res


class FastEvalRAG:
    """Two-layer cached RAG pipeline evaluator for black-box metaheuristic optimization."""

    def __init__(
        self,
        docs,
        bounds=None,
        weights=DEFAULT_WEIGHTS,
        gen_batch_size=GEN_BATCH_SIZE,
        judge_batch_size=JUDGE_BATCH_SIZE,
        context_token_limit=CONTEXT_TOKEN_LIMIT,
    ):
        self.docs = docs
        self.idx_cache = IndexCache(docs)
        self.eval_cache = {}
        self.eval_hits = 0
        self.eval_misses = 0
        self.bounds = bounds or {"lat_min": 1.0, "lat_max": 6.0, "tok_min": 100.0, "tok_max": 1500.0}
        self.weights = weights
        self.gen_batch_size = gen_batch_size
        self.judge_batch_size = judge_batch_size
        self.context_token_limit = context_token_limit

    def make_key(self, config, n_q):
        return (
            int(config["C"]),
            int(config["O"]),
            int(config["K"]),
            int(config["R"]),
            str(config["P_o"]),
            round(float(config["alpha"]), 1),
            round(float(config["tau"]), 1),
            round(float(config["rho"]), 1),
            int(n_q),
        )

    def evaluate(self, config, per_doc=None, return_per_question=False):
        q_subset = get_stratified_questions(self.docs, per_doc=per_doc)
        key = self.make_key(config, len(q_subset))

        if key in self.eval_cache and not return_per_question:
            self.eval_hits += 1
            cached = self.eval_cache[key].copy()
            cached["from_eval_cache"] = True
            return cached

        self.eval_misses += 1
        embed_model, rerank_model = load_retrieval_models()
        tokenizer = get_tiktoken_encoder()

        C = int(config["C"])
        O = min(int(config["O"]), C - 1)
        alpha = round(float(config["alpha"]), 1)
        tau = round(float(config["tau"]), 1)
        rho = round(float(config["rho"]), 1)

        # 1) Layer-1 Index Cache (C_idx)
        idx_bundle, idx_time = self.idx_cache.get_index(C, O)

        # 2) Retrieval & Context Preparation
        t_start = time.perf_counter()
        contexts, ret_scores, gen_messages = [], [], []

        for q_item in q_subset:
            ctx, top5, _ = retrieve_and_prepare_context(
                query=q_item["question"],
                idx_bundle=idx_bundle,
                K=config["K"],
                R=config["R"],
                P_o=config["P_o"],
                alpha=alpha,
                tau=tau,
                rho=rho,
                L_max=self.context_token_limit,
                embed_model=embed_model,
                rerank_model=rerank_model,
            )
            contexts.append(ctx)
            ret_scores.append(compute_retrieval_score(top5, q_item))
            gen_messages.append([
                {
                    "role": "system",
                    "content": (
                        "You are a precise technical assistant. Answer the question concisely "
                        "using ONLY the provided context. If the context lacks the answer, "
                        "say 'Insufficient context'."
                    ),
                },
                {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q_item['question']}\nAnswer:"},
            ])

        # 3) Batched Answer Generation
        pred_answers = generate_llm_batch(
            gen_messages, max_new_tokens=GEN_MAX_NEW_TOKENS, batch_size=self.gen_batch_size
        )
        amortized_latency = (time.perf_counter() - t_start) / max(1, len(q_subset))

        # 4) Token Count
        tok_list = [
            len(tokenizer.encode(ctx + q["question"] + ans))
            for ctx, q, ans in zip(contexts, q_subset, pred_answers)
        ]

        # 5) Batched LLM-as-a-Judge Scoring + BGE Cosine Similarity (AnsAlign)
        judge_messages = [
            [
                {
                    "role": "system",
                    "content": (
                        "You are an objective evaluator. Score Faithfulness (0 to 10: is the answer "
                        "fully supported by the context without hallucination?) and Relevance (0 to 10: "
                        "does it accurately answer the question compared to the reference?). "
                        "Reply ONLY in this exact format: Faithfulness: <int> | Relevance: <int>"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {q['question']}\nReference Answer: {q['answer']}\n"
                        f"Context: {ctx[:1500]}\nGenerated Answer: {ans}"
                    ),
                },
            ]
            for q, ctx, ans in zip(q_subset, contexts, pred_answers)
        ]
        judge_outputs = generate_llm_batch(
            judge_messages, max_new_tokens=JUDGE_MAX_NEW_TOKENS, batch_size=self.judge_batch_size
        )

        pred_embs = embed_model.encode(pred_answers, normalize_embeddings=True, show_progress_bar=False)
        gold_embs = embed_model.encode([q["answer"] for q in q_subset], normalize_embeddings=True, show_progress_bar=False)
        sem_sims = np.clip(np.sum(pred_embs * gold_embs, axis=1), 0.0, 1.0)

        faith_list, rel_list, per_q_records = [], [], []
        for j_out, sim, ret_s, tok_c, q_item in zip(judge_outputs, sem_sims, ret_scores, tok_list, q_subset):
            f_match = re.search(r"Faithfulness:\s*(\d+(?:\.\d+)?)", j_out, re.IGNORECASE)
            r_match = re.search(r"Relevance:\s*(\d+(?:\.\d+)?)", j_out, re.IGNORECASE)
            f_score = min(10.0, float(f_match.group(1))) / 10.0 if f_match else 0.5
            r_llm = min(10.0, float(r_match.group(1))) / 10.0 if r_match else 0.5
            ans_align = 0.5 * r_llm + 0.5 * float(sim)

            faith_list.append(f_score)
            rel_list.append(ans_align)

            if return_per_question:
                per_q_records.append({
                    "doc_id": q_item["doc_id"],
                    "question": q_item["question"],
                    "faithfulness": round(f_score, 4),
                    "retrieval": round(float(ret_s), 4),
                    "answer_rel": round(ans_align, 4),  # AnsAlign (reference-answer alignment)
                    "tokens": tok_c,
                    "latency_s": round(amortized_latency, 4),
                })

        mean_faith = float(np.mean(faith_list))
        mean_ret = float(np.mean(ret_scores))
        mean_rel = float(np.mean(rel_list))
        mean_tok = float(np.mean(tok_list))

        b = self.bounds
        lat_norm = float(np.clip((amortized_latency - b["lat_min"]) / max(1e-6, b["lat_max"] - b["lat_min"]), 0.0, 1.5))
        tok_norm = float(np.clip((mean_tok - b["tok_min"]) / max(1e-6, b["tok_max"] - b["tok_min"]), 0.0, 1.5))

        w1, w2, w3, w4, w5 = self.weights
        fitness_5obj = (
            w1 * (1.0 - mean_faith)
            + w2 * (1.0 - mean_ret)
            + w3 * (1.0 - mean_rel)
            + w4 * lat_norm
            + w5 * tok_norm
        )
        acc_only_score = 0.5 * mean_ret + 0.5 * (0.5 * mean_faith + 0.5 * mean_rel)

        result = {
            "fitness": round(fitness_5obj, 5),
            "acc_only": round(acc_only_score, 5),
            "faithfulness": round(mean_faith, 4),
            "retrieval": round(mean_ret, 4),
            "answer_rel": round(mean_rel, 4),
            "latency_s": round(amortized_latency, 4),
            "tokens": round(mean_tok, 1),
            "index_time_s": round(idx_time, 4),
            "from_eval_cache": False,
        }

        if not return_per_question:
            self.eval_cache[key] = result.copy()
        else:
            result["per_question"] = per_q_records

        return result
