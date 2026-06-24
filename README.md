# Contract ML Service (FastAPI)

FastAPI service that provides contract text extraction (digital PDFs plus OCR for PDFs containing scanned contracts), clause classification with Legal-BERT, sentence-transformer embeddings, and risk heuristics. This service is designed to match the backend adapter in `AIContractRiskAnalyzerBackend`.

For OCR support (`ML_OCR_ENABLED=true`) the host needs the Tesseract engine and Poppler installed. On macOS: `brew install tesseract poppler`. The Docker image installs `tesseract-ocr` and `poppler-utils` automatically.

## Endpoints

- `POST /v1/ml/extract-text`
- `POST /v1/ml/analyze-text`
- `POST /v1/ml/embedding`

## Quick start

```bash
cd /Users/mihai/Desktop/labs/ML
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ML_USE_STUB_MODELS=true python -m uvicorn app.main:app --reload
```

## Environment variables

- `ML_USE_STUB_MODELS` (default: false) - use lightweight keyword-based models
- `ML_ZERO_SHOT_ENABLED` (default: true) - enable Legal-BERT similarity classification
- `ML_EMBEDDINGS_ENABLED` (default: true) - enable sentence-transformer embeddings
- `ML_OCR_ENABLED` (default: false) - enable OCR fallback for PDFs with scanned pages (requires Tesseract + Poppler)
- `ML_OCR_LANGUAGE` (default: eng) - Tesseract language pack(s), e.g. `eng+deu`
- `ML_OCR_DPI` (default: 300) - rasterization DPI for scanned PDF pages
- `ML_OCR_MIN_PAGE_CHARS` (default: 10) - pages with fewer extracted chars are treated as scanned and sent to OCR
- `ML_MAX_CLAUSES` (default: 50) - maximum clauses returned
- `ML_MIN_CLAUSE_CHARS` (default: 50) - minimum clause length
- `ML_MAX_CLAUSE_CHARS` (default: 1500) - maximum clause length

## Demo

```bash
cd /Users/mihai/Desktop/labs/ML
ML_USE_STUB_MODELS=true python run_demo.py
```

## Tests

```bash
cd /Users/mihai/Desktop/labs/ML
ML_USE_STUB_MODELS=true python -m pytest
```

## CUAD ingestion

```bash
cd /Users/mihai/Desktop/labs/ML
source .venv/bin/activate
python -m ingestion.cuad_ingest --cuad-path /path/to/CUADv1.json --db-url "$DB_URL"
```

See `ML/ingestion/README.md` for details.
