"""
خط لوله آنلاین ماژولار RAG:
بازیابی ترکیبی (FAISS + BM25) -> بازرتبه‌بندی اختیاری (R) -> فیلتر آستانه (tau)
-> چیدمان پرامپت (desc / u_shape) -> فشرده‌سازی سبک جمله (rho) -> کنترل سقف توکن (L_max).
"""
import re
import numpy as np

from config import CONTEXT_TOKEN_LIMIT
from src.models import get_tiktoken_encoder, load_retrieval_models


def min_max_norm(arr):
    arr = np.array(arr, dtype="float32")
    if len(arr) == 0 or arr.max() == arr.min():
        return np.zeros_like(arr)
    return (arr - arr.min()) / (arr.max() - arr.min())


def u_shape_reorder(items):
    """چیدمان U-شکل: قرار دادن معتبرترین قطعه‌ها در ابتدا و انتهای زمینه (مقابله با Lost-in-the-Middle)."""
    if len(items) <= 2:
        return items
    left, right = [], []
    for idx, item in enumerate(items):
        if idx % 2 == 0:
            left.append(item)
        else:
            right.insert(0, item)
    return left + right


def compress_text_lightweight(query, text, rho, rerank_model=None):
    """
    فشرده‌سازی استخراجی سبک در سطح جمله با نرخ پیوسته rho در بازه [0.0, 0.5].
    نکته: در صورت rho > 0.05 از مدل Cross-Encoder (MiniLM) برای امتیازدهی جملات استفاده می‌شود
    (حتی زمانی که پرچم بازرتبه‌بندی قطعه R = 0 باشد).
    """
    if rho <= 0.05:
        return text
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) <= 2:
        return text

    keep_n = max(1, int(round(len(sentences) * (1.0 - rho))))
    if keep_n >= len(sentences):
        return text

    if rerank_model is None:
        _, rerank_model = load_retrieval_models()

    pairs = [(query, s) for s in sentences]
    scores = rerank_model.predict(pairs, show_progress_bar=False)
    top_indices = sorted(np.argsort(scores)[-keep_n:])
    return " ".join([sentences[i] for i in top_indices])


def retrieve_and_prepare_context(
    query,
    idx_bundle,
    K,
    R,
    P_o,
    alpha,
    tau,
    rho,
    L_max=CONTEXT_TOKEN_LIMIT,
    embed_model=None,
    rerank_model=None,
):
    """اجرای کامل خط لوله بازیابی و آماده‌سازی زمینه برای یک پرسش."""
    if embed_model is None or rerank_model is None:
        em, rm = load_retrieval_models()
        embed_model = embed_model or em
        rerank_model = rerank_model or rm

    tokenizer = get_tiktoken_encoder()
    chunks = idx_bundle["chunks"]
    faiss_index = idx_bundle["faiss"]
    bm25 = idx_bundle["bm25"]
    num_chunks = len(chunks)

    # ۱) بازیابی برداری متراکم (FAISS)
    q_emb = embed_model.encode([query], normalize_embeddings=True, show_progress_bar=False)
    dense_scores_all = np.zeros(num_chunks, dtype="float32")
    D, I = faiss_index.search(np.array(q_emb, dtype="float32"), num_chunks)
    dense_scores_all[I[0]] = D[0]

    # ۲) بازیابی واژگانی تنک (BM25)
    q_tokens = re.findall(r"\w+", query.lower())
    bm25_scores_all = np.array(bm25.get_scores(q_tokens), dtype="float32")

    # ۳) ترکیب خطی نرمال‌شده (Hybrid Fusion)
    hybrid_scores = alpha * min_max_norm(dense_scores_all) + (1.0 - alpha) * min_max_norm(bm25_scores_all)

    pool_size = min(num_chunks, max(int(K) * 2, 10))
    top_pool_idx = np.argsort(hybrid_scores)[::-1][:pool_size]

    # ۴) بازرتبه‌بندی اختیاری Cross-Encoder در سطح قطعه (R = 1)
    if int(R) == 1:
        pairs = [(query, chunks[i]["text"]) for i in top_pool_idx]
        rerank_scores = rerank_model.predict(pairs, show_progress_bar=False)
        order = np.argsort(rerank_scores)[::-1]
        ranked_idx = [top_pool_idx[i] for i in order]
        ranked_scores = min_max_norm([rerank_scores[i] for i in order])
    else:
        ranked_idx = list(top_pool_idx)
        ranked_scores = [hybrid_scores[i] for i in ranked_idx]

    eval_top_chunks = [chunks[i] for i in ranked_idx[:5]]

    # ۵) فیلتر آستانه شباهت (tau) و انتخاب Top-K قطعه
    selected_chunks = []
    for idx, score in zip(ranked_idx, ranked_scores):
        if len(selected_chunks) >= int(K):
            break
        if score >= tau or len(selected_chunks) == 0:
            selected_chunks.append(chunks[idx])

    # ۶) سیاست چیدمان پرامپت (P_o)
    if P_o == "u_shape":
        selected_chunks = u_shape_reorder(selected_chunks)

    # ۷) فشرده‌سازی سبک (rho) و کنترل دقیق سقف توکن زمینه (L_max)
    context_parts = []
    total_tokens = 0
    for ch in selected_chunks:
        txt = compress_text_lightweight(query, ch["text"], rho, rerank_model=rerank_model)
        t_len = len(tokenizer.encode(txt))
        if total_tokens + t_len > L_max:
            break
        context_parts.append(txt)
        total_tokens += t_len

    final_context = "\n\n---\n\n".join(context_parts)
    return final_context, eval_top_chunks, total_tokens
