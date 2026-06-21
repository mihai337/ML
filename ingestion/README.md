# CUAD Ingestion

This tool loads the CUAD dataset (SQuAD-style JSON), extracts clause snippets, embeds them through the ML service, and stores vectors in Postgres (pgvector).

## Requirements

- Postgres with pgvector enabled (see backend migration)
- ML service running at `http://localhost:8000` (or pass `--ml-url`)

## Usage

```bash
cd /Users/mihai/Desktop/labs/ML
source .venv/bin/activate
python -m ingestion.cuad_ingest --cuad-path /path/to/CUADv1.json --db-url "postgresql://myuser:secret@localhost:5432/mydatabase"
```

### Options

- `--ml-url` default: `http://localhost:8000`
- `--batch-size` default: `32`
- `--max-clauses` default: `5000`
- `--dry-run` to skip DB writes
- `--log-path` to write JSONL progress logs (good for thesis screenshots)

## Notes

- Clause types are inferred from CUAD question text using simple keyword rules.
- Embeddings are generated via `/v1/ml/embedding` to stay consistent with ML configuration.
