"""
Lazy loaders for embedding, cross-encoder, tiktoken, and 4-bit quantized LLM models.
Keeping model loading explicit ensures CPU-only analysis and plotting scripts can
import from `src` without requiring a GPU or downloading model weights.
"""
import gc
import tiktoken

from config import (
    EMBED_MODEL_NAME,
    RERANK_MODEL_NAME,
    LLM_MODEL_NAME,
    TIKTOKEN_ENCODING,
)

_TOKENIZER = None
_EMBED_MODEL = None
_RERANK_MODEL = None
_LLM_TOKENIZER = None
_LLM_MODEL = None


def get_tiktoken_encoder():
    """Returns the cl100k_base tiktoken encoder."""
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = tiktoken.get_encoding(TIKTOKEN_ENCODING)
    return _TOKENIZER


def load_retrieval_models(device="cuda"):
    """Loads the BGE Bi-Encoder and MiniLM Cross-Encoder on the target device."""
    global _EMBED_MODEL, _RERANK_MODEL
    if _EMBED_MODEL is None or _RERANK_MODEL is None:
        from sentence_transformers import SentenceTransformer, CrossEncoder
        print(f"Loading Embedding ({EMBED_MODEL_NAME}) and Cross-Encoder ({RERANK_MODEL_NAME}) on {device}...")
        _EMBED_MODEL = SentenceTransformer(EMBED_MODEL_NAME, device=device)
        _RERANK_MODEL = CrossEncoder(RERANK_MODEL_NAME, device=device)
        print("Retrieval models loaded successfully.")
    return _EMBED_MODEL, _RERANK_MODEL


def load_llm_model():
    """Loads Qwen2.5-7B-Instruct in 4-bit NF4 quantization for deterministic generation & judging."""
    global _LLM_TOKENIZER, _LLM_MODEL
    if _LLM_TOKENIZER is None or _LLM_MODEL is None:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"Loading {LLM_MODEL_NAME} (4-bit NF4) on GPU...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
        _LLM_TOKENIZER = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
        _LLM_TOKENIZER.padding_side = "left"
        if _LLM_TOKENIZER.pad_token_id is None:
            _LLM_TOKENIZER.pad_token_id = _LLM_TOKENIZER.eos_token_id

        _LLM_MODEL = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
        )
        _LLM_MODEL.eval()
        print(f"{LLM_MODEL_NAME} loaded successfully.")
    return _LLM_TOKENIZER, _LLM_MODEL
