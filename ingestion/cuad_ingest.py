import argparse
import json
import os
import uuid
import time
from typing import Dict, Iterable, List, Tuple

import httpx
import psycopg

from app.clause_splitter import split_into_clauses


CLAUSE_TYPE_KEYWORDS: Dict[str, List[str]] = {
    "CONFIDENTIALITY": ["confidential", "non-disclosure"],
    "TERMINATION": ["termination", "terminate"],
    "LIABILITY": ["liability", "limitation", "cap"],
    "PAYMENT": ["payment", "fees", "pricing"],
    "DATA_PROTECTION": ["data protection", "privacy", "gdpr"],
    "FORCE_MAJEURE": ["force majeure", "act of god"],
    "GOVERNING_LAW": ["governing law", "jurisdiction"],
    "INTELLECTUAL_PROPERTY": ["intellectual property", "ip"],
    "DISPUTE_RESOLUTION": ["arbitration", "dispute"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest CUAD clauses into pgvector")
    parser.add_argument("--cuad-path", required=True, help="Path to CUADv1.json")
    parser.add_argument("--db-url", default=os.getenv("DB_URL"), help="Postgres DSN")
    parser.add_argument("--ml-url", default="http://localhost:8000", help="ML service base URL")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-clauses", type=int, default=5000)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-path", default=None, help="Write progress logs to a JSONL file")
    return parser.parse_args()


def load_cuad(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload.get("data", [])


def classify_clause_type(question: str) -> str:
    lowered = question.lower()
    for clause_type, keywords in CLAUSE_TYPE_KEYWORDS.items():
        for keyword in keywords:
            if keyword in lowered:
                return clause_type
    return "OTHER"


def extract_samples(data: List[Dict]) -> Iterable[Tuple[str, str, str]]:
    for entry in data:
        title = entry.get("title") or "unknown"
        for paragraph in entry.get("paragraphs", []):
            context = paragraph.get("context", "")
            for qa in paragraph.get("qas", []):
                question = qa.get("question", "")
                clause_type = classify_clause_type(question)
                answers = qa.get("answers", []) or []
                if answers:
                    for answer in answers:
                        snippet = answer.get("text") or context
                        yield title, clause_type, snippet
                else:
                    yield title, clause_type, context


def chunk_clauses(samples: Iterable[Tuple[str, str, str]], max_clauses: int) -> List[Tuple[str, str, str]]:
    clauses: List[Tuple[str, str, str]] = []
    for title, clause_type, snippet in samples:
        chunks = split_into_clauses(snippet, 50, 1200, max_clauses)
        if not chunks:
            chunks = [snippet.strip()]
        for chunk in chunks:
            if chunk:
                clauses.append((title, clause_type, chunk))
                if len(clauses) >= max_clauses:
                    return clauses
    return clauses


def embed_texts(ml_url: str, texts: List[str]) -> List[List[float]]:
    response = httpx.post(f"{ml_url}/v1/ml/embedding", json={"texts": texts}, timeout=120)
    response.raise_for_status()
    payload = response.json()
    return payload.get("embeddings", [])


def to_vector_literal(embedding: List[float]) -> str:
    values = ",".join(f"{value:.6f}" for value in embedding)
    return f"[{values}]"


def store_embeddings(conn: psycopg.Connection, rows: List[Tuple[str, str, str, str, List[float]]]) -> None:
    with conn.cursor() as cursor:
        for clause_id, contract_id, clause_type, snippet, embedding in rows:
            cursor.execute(
                """
                INSERT INTO clause_embeddings (clause_id, contract_id, clause_type, snippet, embedding)
                VALUES (%s, %s, %s, %s, %s::vector)
                ON CONFLICT (clause_id) DO UPDATE
                SET contract_id = EXCLUDED.contract_id,
                    clause_type = EXCLUDED.clause_type,
                    snippet = EXCLUDED.snippet,
                    embedding = EXCLUDED.embedding
                """,
                (
                    clause_id,
                    contract_id,
                    clause_type,
                    snippet,
                    to_vector_literal(embedding),
                ),
            )
    conn.commit()


def _log_progress(log_path: str | None, event: dict) -> None:
    if not log_path:
        return
    event["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")


def run() -> None:
    args = parse_args()
    if not args.db_url and not args.dry_run:
        raise SystemExit("DB URL is required unless --dry-run is set")

    start_time = time.time()
    _log_progress(args.log_path, {"event": "start", "cuad_path": args.cuad_path})

    data = load_cuad(args.cuad_path)
    samples = extract_samples(data)
    clauses = chunk_clauses(samples, args.max_clauses)
    texts = [clause for _, _, clause in clauses]
    _log_progress(args.log_path, {"event": "clauses_loaded", "count": len(texts)})

    embeddings: List[List[float]] = []
    for i in range(0, len(texts), args.batch_size):
        batch = texts[i : i + args.batch_size]
        batch_start = time.time()
        embeddings.extend(embed_texts(args.ml_url, batch))
        _log_progress(
            args.log_path,
            {
                "event": "batch_embedded",
                "batch_start": i,
                "batch_size": len(batch),
                "elapsed_ms": int((time.time() - batch_start) * 1000),
            },
        )

    rows = []
    for (title, clause_type, snippet), embedding in zip(clauses, embeddings):
        clause_id = str(uuid.uuid4())
        rows.append((clause_id, title, clause_type, snippet, embedding))

    if args.dry_run:
        _log_progress(args.log_path, {"event": "dry_run", "count": len(rows)})
        print(f"Prepared {len(rows)} embeddings (dry run)")
        return

    with psycopg.connect(args.db_url) as conn:
        store_embeddings(conn, rows)

    elapsed_ms = int((time.time() - start_time) * 1000)
    _log_progress(args.log_path, {"event": "stored", "count": len(rows), "elapsed_ms": elapsed_ms})
    print(f"Stored {len(rows)} embeddings")


if __name__ == "__main__":
    run()

