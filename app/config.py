import os


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    def __init__(self) -> None:
        self.use_stub_models = _env_bool("ML_USE_STUB_MODELS", False)
        self.zero_shot_enabled = _env_bool("ML_ZERO_SHOT_ENABLED", True)
        self.embeddings_enabled = _env_bool("ML_EMBEDDINGS_ENABLED", True)
        self.ocr_enabled = _env_bool("ML_OCR_ENABLED", False)
        self.ocr_language = os.getenv("ML_OCR_LANGUAGE", "eng")
        self.ocr_dpi = int(os.getenv("ML_OCR_DPI", "300"))
        self.ocr_min_page_chars = int(os.getenv("ML_OCR_MIN_PAGE_CHARS", "10"))
        self.max_clauses = int(os.getenv("ML_MAX_CLAUSES", "50"))
        self.min_clause_chars = int(os.getenv("ML_MIN_CLAUSE_CHARS", "50"))
        self.max_clause_chars = int(os.getenv("ML_MAX_CLAUSE_CHARS", "1500"))
        self.legal_bert_model = os.getenv("ML_LEGAL_BERT_MODEL", "nlpaueb/legal-bert-base-uncased")
        self.embedding_model = os.getenv("ML_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        # Path to a fine-tuned Legal-BERT clause classifier (see training/train_clause_classifier.py).
        # When set, it's used as the primary classifier with the zero-shot model as fallback.
        self.clause_classifier_path = os.getenv("ML_CLAUSE_CLASSIFIER_PATH", "")
        self.clause_classifier_min_confidence = float(os.getenv("ML_CLAUSE_CLASSIFIER_MIN_CONFIDENCE", "0.5"))


settings = Settings()

