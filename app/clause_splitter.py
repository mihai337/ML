import re
from typing import List


_SPLIT_PATTERN = re.compile(r"\n{2,}|\n\s*(?:[A-Z][\w\s]+:|\d+\.|\([a-z]\)|\([ivx]+\)|Section \d+|Article [A-ZIVX]+)\s*")

def split_into_clauses(text: str, min_chars: int, max_chars: int, max_clauses: int) -> List[str]:
    if not text:
        return []
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    raw_chunks = _SPLIT_PATTERN.split(normalized)
    clauses: List[str] = []

    current_clause = ""
    for chunk in raw_chunks:
        cleaned = chunk.strip()
        if not cleaned: continue

        # If adding this chunk doesn't exceed reasonable limits or if it's the first bit, append it
        # This prevents fragmented extraction of whole sections.
        if len(current_clause) + len(cleaned) < max_chars:
            current_clause = (current_clause + "\n" + cleaned).strip()
        else:
            if len(current_clause) >= min_chars:
                clauses.append(current_clause)
            current_clause = cleaned

        if len(clauses) >= max_clauses:
            break

    if current_clause and len(current_clause) >= min_chars and len(clauses) < max_clauses:
        clauses.append(current_clause)

    return clauses

