#!/usr/bin/env python3
"""Read-only CELM corpus retrieval baseline using BM25.

Indexes approved, quality-passed train/validation records from the general-language
and Q&A datasets. It never reads the protected 101-record final test dataset and
never writes to Supabase. This first retrieval milestone deliberately tests evidence
retrieval independently before connecting the tiny generator.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

GENERAL_DATASET_ID = "13df9c14-bcde-455d-a417-8018031a5f18"
QA_DATASET_ID = "05ed0fa6-6e6f-42ad-80d9-415c87abbc8f"
PROTECTED_TEST_DATASET_ID = "0179ee44-8de2-43c5-ba7a-9e3250e7fa5d"
PAGE_SIZE = 1000
CHUNK_WORDS = 180
CHUNK_OVERLAP = 35
BM25_K1 = 1.5
BM25_B = 0.75

# A compact, transparent lexical baseline. Keep domain words; remove only common
# grammatical words that otherwise dominate rankings.
STOPWORDS = set("""
a an the and or but if then else when while where what which who whom whose why how
is are was were be been being do does did have has had can could should would will
shall may might must to of in on at by for from with about into over under between
this that these those it its as than so very also not no yes you your we they them
he she his her i me my our their there here all any each both some such same
""".split())

def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower())
            if len(t) > 1 and t not in STOPWORDS]

def split_into_chunks(text: str, chunk_words: int = CHUNK_WORDS,
                      overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = (text or "").split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]
    chunks = []
    step = max(1, chunk_words - overlap)
    for start in range(0, len(words), step):
        part = words[start:start + chunk_words]
        if not part:
            break
        chunks.append(" ".join(part))
        if start + chunk_words >= len(words):
            break
    return chunks

def parse_qa(text: str) -> tuple[str, str] | None:
    if not isinstance(text, str):
        return None
    patterns = (
        r"^\s*Question\s*:\s*(.*?)\s*Answer\s*:\s*(.*)$",
        r"^\s*Q\s*:\s*(.*?)\s*A\s*:\s*(.*)$",
        r"^\s*Instruction\s*:\s*(.*?)\s*Answer\s*:\s*(.*)$",
    )
    for pattern in patterns:
        match = re.match(pattern, text.strip(), flags=re.I | re.S)
        if match and match.group(1).strip() and match.group(2).strip():
            return match.group(1).strip(), match.group(2).strip()
    return None

def build_documents(rows: Iterable[dict]) -> list[dict]:
    documents = []
    seen_hashes: set[tuple[str, str]] = set()
    for row in rows:
        raw = row.get("text_content")
        if not isinstance(raw, str) or not raw.strip():
            continue
        dataset_id = str(row.get("dataset_id") or "")
        digest = str(row.get("content_hash") or "")
        # Deduplicate within each dataset without collapsing distinct provenance.
        key = (dataset_id, digest) if digest else (dataset_id, str(row.get("id")))
        if key in seen_hashes:
            continue
        seen_hashes.add(key)

        qa = parse_qa(raw)
        if qa:
            question, answer = qa
            # The question is indexed explicitly and the answer remains attached
            # as evidence; this helps retrieve an answer from differently worded queries.
            searchable_text = f"Question: {question}\nAnswer: {answer}"
        else:
            searchable_text = raw.strip()

        for chunk_no, chunk in enumerate(split_into_chunks(searchable_text)):
            terms = tokenize(chunk)
            if not terms:
                continue
            documents.append({
                "doc_id": f"{dataset_id}:{row.get('id', digest[:12])}:{chunk_no}",
                "dataset_id": dataset_id,
                "record_id": str(row.get("id", "")),
                "split": str(row.get("pretraining_split", "")),
                "content_type": str(row.get("content_type") or ""),
                "source_label": str(row.get("source_label") or ""),
                "chunk_index": chunk_no,
                "text": chunk,
                "terms": terms,
            })
    return documents

class BM25Index:
    def __init__(self, documents: list[dict], k1: float = BM25_K1, b: float = BM25_B):
        if not documents:
            raise ValueError("Cannot create a retrieval index from zero usable documents.")
        self.documents = documents
        self.k1, self.b = k1, b
        self.term_frequencies = [Counter(d["terms"]) for d in documents]
        self.lengths = [len(d["terms"]) for d in documents]
        self.average_length = sum(self.lengths) / len(self.lengths)
        self.document_frequency: Counter = Counter()
        for tf in self.term_frequencies:
            self.document_frequency.update(tf.keys())
        self.idf = {
            term: math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
            for term, df in self.document_frequency.items()
        }

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        query_terms = tokenize(query)
        if not query_terms:
            return []
        query_counts = Counter(query_terms)
        scored = []
        for index, (doc, tf, length) in enumerate(zip(
                self.documents, self.term_frequencies, self.lengths)):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / max(self.average_length, 1))
            for term, qf in query_counts.items():
                frequency = tf.get(term, 0)
                if not frequency:
                    continue
                idf = self.idf.get(term, 0.0)
                score += idf * (frequency * (self.k1 + 1)) / (frequency + norm) * (1 + math.log(qf))
            if score > 0:
                scored.append((score, index, doc))
        scored.sort(key=lambda item: (-item[0], item[1]))
        results = []
        for rank, (score, _, doc) in enumerate(scored[:top_k], start=1):
            results.append({
                "rank": rank,
                "score": round(score, 6),
                "doc_id": doc["doc_id"],
                "dataset_id": doc["dataset_id"],
                "record_id": doc["record_id"],
                "split": doc["split"],
                "content_type": doc["content_type"],
                "source_label": doc["source_label"],
                "text": doc["text"],
            })
        return results

def fetch_rows(client, dataset_id: str) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    while True:
        response = (
            client.schema("celm").from_("training_examples")
            .select("id,dataset_id,text_content,content_hash,pretraining_split,review_status,quality_status,content_type,source_label")
            .eq("dataset_id", dataset_id)
            .in_("pretraining_split", ["train", "validation"])
            .eq("review_status", "approved")
            .eq("quality_status", "passed")
            .order("id")
            .range(offset, offset + PAGE_SIZE - 1)
            .execute()
        )
        page = response.data or []
        rows.extend(page)
        if len(page) < PAGE_SIZE:
            break
        offset += PAGE_SIZE
    return rows

def default_questions() -> list[str]:
    return [
        "Why does a metal spoon feel colder than a wooden spoon at the same room temperature?",
        "Explain how water moves through evaporation condensation and precipitation in the water cycle.",
        "How do antibiotics differ from medicines that treat viral infections?",
        "What is the difference between encryption and hashing in computer security?",
        "Why can a person not divide a number by zero in ordinary arithmetic?",
        "How do plants use sunlight to make food through photosynthesis?",
        "What causes prices to rise when demand increases but supply stays unchanged?",
        "How can a farmer reduce soil erosion on sloping land?",
        "What is the role of local government in providing public services?",
        "How does binary search find an item in a sorted list?",
        "Why does increasing the surface area speed up evaporation?",
        "What is the difference between weather and climate?",
    ]

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output-dir", default=os.getenv("CELM_RETRIEVAL_OUTPUT_DIR", "retrieval-output"))
    parser.add_argument("--questions-file", default="")
    args = parser.parse_args()
    if not 1 <= args.top_k <= 20:
        raise ValueError("--top-k must be between 1 and 20")

    from supabase import create_client

    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key:
        raise RuntimeError("Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY.")
    client = create_client(url, key)

    general_rows = fetch_rows(client, GENERAL_DATASET_ID)
    qa_rows = fetch_rows(client, QA_DATASET_ID)
    all_rows = general_rows + qa_rows
    if any(str(r.get("dataset_id")) == PROTECTED_TEST_DATASET_ID for r in all_rows):
        raise RuntimeError("Safety violation: protected final test dataset appeared in retrieval input.")
    docs = build_documents(all_rows)
    index = BM25Index(docs)

    if args.questions_file:
        questions = json.loads(Path(args.questions_file).read_text(encoding="utf-8"))
        if not isinstance(questions, list) or not all(isinstance(q, str) for q in questions):
            raise ValueError("Questions file must contain a JSON array of strings.")
    else:
        questions = default_questions()

    results = []
    for question in questions:
        matches = index.search(question, top_k=args.top_k)
        results.append({
            "question": question,
            "retrieval_status": "matched" if matches else "no_match",
            "retrieved_passages": matches,
        })

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment": "CELM corpus retrieval baseline (BM25)",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "retrieval_method": "BM25 lexical ranking",
        "corpus_sources": {
            "general_dataset_id": GENERAL_DATASET_ID,
            "qa_dataset_id": QA_DATASET_ID,
            "general_rows_fetched": len(general_rows),
            "qa_rows_fetched": len(qa_rows),
            "records_after_dedup_and_chunking": len(docs),
            "retrieved_chunks_per_question": args.top_k,
        },
        "index_statistics": {
            "indexed_chunks": len(docs),
            "unique_terms": len(index.idf),
            "average_chunk_terms": round(index.average_length, 3),
        },
        "data_safety": {
            "only_approved_quality_passed_rows": True,
            "train_and_validation_splits_only": True,
            "protected_101_record_test_dataset_read": False,
            "supabase_database_written": False,
            "supabase_rows_modified": False,
        },
        "questions": results,
        "limitations": [
            "BM25 matches shared words; it does not understand meaning or synonyms.",
            "A retrieved passage is evidence, not proof that the final answer is correct.",
            "This milestone validates retrieval independently; the tiny GPT generator is not yet connected.",
            "Semantic embeddings and evidence-grounded answer generation are later milestones.",
        ],
    }
    report_path = output_dir / "celm-retrieval-report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {
        "status": "completed",
        "general_rows": len(general_rows),
        "qa_rows": len(qa_rows),
        "indexed_chunks": len(docs),
        "questions_tested": len(results),
        "questions_with_matches": sum(bool(r["retrieved_passages"]) for r in results),
        "report": str(report_path),
        "protected_test_dataset_read": False,
        "database_written": False,
    }
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"CELM RETRIEVAL FAILED: {exc}", file=sys.stderr)
        raise
