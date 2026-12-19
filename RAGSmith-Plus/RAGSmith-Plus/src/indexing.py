"""
Fixed-size token chunking with character-span tracking and Layer-1 IndexCache (C_idx)
building exact FAISS (IndexFlatIP) + BM25Okapi indices keyed by (C, O).
"""
import re
import time
import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.models import get_tiktoken_encoder, load_retrieval_models


def chunk_document(doc_id, full_text, chunk_size, overlap):
    """
    Splits `full_text` into fixed-size chunks of `chunk_size` tokens (cl100k_base)
    with `overlap` tokens, tracking approximate character spans (start_char, end_char)
    for chunk-size-independent span-level retrieval evaluation.
    """
    tokenizer = get_tiktoken_encoder()
    tokens = tokenizer.encode(full_text)
    step = max(1, int(chunk_size) - int(overlap))
    chunks = []

    char_cursor = 0
    for i in range(0, len(tokens), step):
        chunk_tokens = tokens[i : i + int(chunk_size)]
        if not chunk_tokens:
            break
        chunk_text = tokenizer.decode(chunk_tokens)

        start_char = full_text.find(chunk_text[:40], max(0, char_cursor - 50))
        if start_char == -1:
            start_char = char_cursor
        end_char = start_char + len(chunk_text)

        chunks.append({
            "doc_id": doc_id,
            "text": chunk_text,
            "start_char": start_char,
            "end_char": end_char,
        })

        step_text = tokenizer.decode(tokens[i : i + step])
        char_cursor = start_char + len(step_text)

        if i + int(chunk_size) >= len(tokens):
            break

    return chunks


class IndexCache:
    """Layer-1 Index Cache (C_idx) keyed by offline indexing parameters (C, O)."""

    def __init__(self, docs, embed_model=None):
        self.docs = docs
        self.embed_model = embed_model
        self.cache = {}
        self.hits = 0
        self.misses = 0
        self.total_index_time = 0.0

    def _get_embed_model(self):
        if self.embed_model is None:
            self.embed_model, _ = load_retrieval_models()
        return self.embed_model

    def get_index(self, C, O):
        key = (int(C), int(O))
        if key in self.cache:
            self.hits += 1
            return self.cache[key], 0.0

        self.misses += 1
        t0 = time.perf_counter()

        all_chunks = []
        for doc in self.docs:
            all_chunks.extend(chunk_document(doc["doc_id"], doc["full_text"], C, O))

        texts = [ch["text"] for ch in all_chunks]

        embed_model = self._get_embed_model()
        embeddings = embed_model.encode(
            texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )
        embeddings = np.array(embeddings, dtype="float32")
        faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
        faiss_index.add(embeddings)

        tokenized_corpus = [re.findall(r"\w+", t.lower()) for t in texts]
        bm25 = BM25Okapi(tokenized_corpus)

        index_time = time.perf_counter() - t0
        self.total_index_time += index_time

        self.cache[key] = {
            "chunks": all_chunks,
            "faiss": faiss_index,
            "bm25": bm25,
        }
        return self.cache[key], index_time

    def stats(self):
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0.0
        return {
            "idx_hits": self.hits,
            "idx_misses": self.misses,
            "idx_hit_rate": round(hit_rate, 4),
            "total_index_time_s": round(self.total_index_time, 4),
        }
