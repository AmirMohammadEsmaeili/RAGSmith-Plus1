"""
آماده‌سازی مجموعه‌داده، تفکیک کاملاً بدون نشت داده در سطح سند (DEV / OPT / TEST)
و انتخاب طبقه‌بندی‌شده پرسش‌ها.
"""
import os
import glob
import json
import random

from config import SPLIT_SEED


def prepare_dataset_splits(raw_dataset_dir, output_dir, seed=SPLIT_SEED):
    """
    فایل‌های خام JSON دیتاست RAGSmith را خوانده، متن کامل اسناد را همراه با
    بازه‌های دقیق کاراکتری شواهد مرجع بازسازی کرده و تفکیک در سطح سند انجام می‌دهد:
      - dev.json  : ۲ سند (۲۰ پرسش) -> صرفاً کالیبراسیون کران‌های نرمال‌سازی
      - opt.json  : ۵ سند (۵۰ پرسش) -> جست‌وجو و بهینه‌سازی الگوریتم‌ها
      - test.json : ۳ سند (۳۰ پرسش) -> آزمون نهایی کاملاً دیده‌نشده
    """
    os.makedirs(output_dir, exist_ok=True)
    file_paths = sorted(glob.glob(os.path.join(raw_dataset_dir, "*.json")))
    if not file_paths:
        raise FileNotFoundError(f"No JSON documents found in {raw_dataset_dir}")

    processed_docs = []
    for path in file_paths:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        doc_id = raw["article"]["id"]
        title = raw["article"]["title"]

        full_text_parts = []
        chunk_spans = {}
        current_pos = 0

        for ch in raw["chunks"]:
            text = ch["content"].strip()
            start = current_pos
            end = start + len(text)
            chunk_spans[ch["id"]] = (start, end)
            full_text_parts.append(text)
            current_pos = end + 2  # +2 بابت جداکننده '\n\n'

        full_text = "\n\n".join(full_text_parts)

        questions_list = []
        for q in raw["questions"]["items"]:
            rel_key = next((k for k in q.keys() if "related" in k), None)
            rel_chunks = q.get(rel_key, []) if rel_key else []
            gold_spans = [chunk_spans[cid] for cid in rel_chunks if cid in chunk_spans]

            questions_list.append({
                "doc_id": doc_id,
                "question": q["question"],
                "answer": q["answer"],
                "question_type": q.get("type", "unknown"),
                "gold_spans": gold_spans,
            })

        processed_docs.append({
            "doc_id": doc_id,
            "title": title,
            "full_text": full_text,
            "num_chars": len(full_text),
            "questions": questions_list,
        })

    rng = random.Random(seed)
    rng.shuffle(processed_docs)

    splits = {
        "dev": processed_docs[:2],
        "opt": processed_docs[2:7],
        "test": processed_docs[7:],
    }

    for split_name, docs in splits.items():
        out_path = os.path.join(output_dir, f"{split_name}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(docs, f, indent=2, ensure_ascii=False)
        total_q = sum(len(d["questions"]) for d in docs)
        print(f"[{split_name.upper()}] Saved {len(docs)} docs ({total_q} questions) -> {out_path}")

    return splits


def load_split(data_dir, split_name):
    """بارگذاری یکی از بخش‌های dev، opt یا test از مسیر داده."""
    path = os.path.join(data_dir, f"{split_name}.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_stratified_questions(docs, per_doc=None):
    """
    انتخاب قطعی و طبقه‌بندی‌شده `per_doc` پرسش نخست از هر سند (qs[:per_doc]).
    در صورت None بودن per_doc، تمام پرسش‌ها برگردانده می‌شوند.
    نکته: per_doc=1 (۵ پرسش سریع) اکیداً زیرمجموعه per_doc=2 (۱۰ پرسش کامل) است.
    """
    selected = []
    for d in docs:
        qs = d["questions"]
        selected.extend(qs[:per_doc] if per_doc is not None else qs)
    return selected
