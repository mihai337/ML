from dataclasses import dataclass
from typing import Dict, List, Tuple

from app.config import settings

CLAUSE_LABELS: Dict[str, str] = {
    "CONFIDENTIALITY": "Confidentiality and non-disclosure obligations",
    "TERMINATION": "Termination rights, notice periods, and consequences",
    "LIABILITY": "Limitation of liability and caps",
    "PAYMENT": "Payment terms, fees, and invoicing",
    "DATA_PROTECTION": "Data protection, privacy, and security requirements",
    "FORCE_MAJEURE": "Force majeure and excused performance",
    "GOVERNING_LAW": "Governing law and jurisdiction",
    "INTELLECTUAL_PROPERTY": "IP ownership and licensing",
    "DISPUTE_RESOLUTION": "Dispute resolution and arbitration",
    "INDEMNIFICATION": "Indemnification provisions",
    "LIMITATION_OF_OBLIGATIONS": "Clauses limiting obligations or commitments",
    "EXPENSES": "Expense reimbursement provisions",
    "OTHER": "Other clauses not covered",
}

KEYWORD_HINTS: Dict[str, List[str]] = {
    "CONFIDENTIALITY": ["confidential", "non-disclosure", "nda"],
    "TERMINATION": ["terminate", "termination", "notice period", "cancel"],
    "LIABILITY": ["liability", "cap", "limit", "damage"],
    "PAYMENT": ["payment", "invoice", "fee", "pricing", "escrow", "commission"],
    "DATA_PROTECTION": ["data", "privacy", "gdpr", "security"],
    "FORCE_MAJEURE": ["force majeure", "act of god"],
    "GOVERNING_LAW": ["governing law", "jurisdiction"],
    "INTELLECTUAL_PROPERTY": ["intellectual property", "ip ownership", "license"],
    "DISPUTE_RESOLUTION": ["dispute", "arbitration", "court"],
    "INDEMNIFICATION": ["indemnify", "indemnification", "hold harmless", "defend"],
    "LIMITATION_OF_OBLIGATIONS": ["not obligated", "no obligation", "limitation of obligation"],
    "EXPENSES": ["expense", "reimburse", "reimbursement", "out-of-pocket"],
}


@dataclass
class LabelScore:
    label: str
    confidence: float


class StubClassifier:
    def predict(self, text: str) -> LabelScore:
        lowered = text.lower()
        for label, keywords in KEYWORD_HINTS.items():
            for keyword in keywords:
                if keyword in lowered:
                    return LabelScore(label=label, confidence=0.72)
        return LabelScore(label="OTHER", confidence=0.55)


class LegalBertClassifier:
    def __init__(self, model_name: str) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.label_texts = list(CLAUSE_LABELS.values())
        self.labels = list(CLAUSE_LABELS.keys())
        self.label_embeddings = self._embed_texts(self.label_texts)

    def predict(self, text: str) -> LabelScore:
        embedding = self._embed_texts([text])[0]
        scores = self._cosine_scores(embedding, self.label_embeddings)
        label_index = int(scores.argmax().item())
        confidence = float(self._softmax(scores)[label_index].item())
        return LabelScore(label=self.labels[label_index], confidence=confidence)

    def _embed_texts(self, texts: List[str]):
        import torch

        encoded = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            output = self.model(**encoded)
        last_hidden = output.last_hidden_state
        attention_mask = encoded["attention_mask"].unsqueeze(-1)
        masked = last_hidden * attention_mask
        summed = masked.sum(dim=1)
        counts = attention_mask.sum(dim=1).clamp(min=1)
        return summed / counts

    def _cosine_scores(self, embedding, label_embeddings):
        import torch

        embedding = embedding / embedding.norm(dim=0, keepdim=True)
        label_embeddings = label_embeddings / label_embeddings.norm(dim=1, keepdim=True)
        return torch.matmul(label_embeddings, embedding)

    def _softmax(self, scores):
        import torch

        return torch.softmax(scores, dim=0)


class SentenceEmbeddingModel:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(texts, normalize_embeddings=True).tolist()
        return embeddings


class ModelHub:
    def __init__(self) -> None:
        self._classifier = None
        self._embedder = None

    def classifier(self):
        if self._classifier is not None:
            return self._classifier
        if settings.use_stub_models or not settings.zero_shot_enabled:
            self._classifier = StubClassifier()
        else:
            self._classifier = LegalBertClassifier(settings.legal_bert_model)
        return self._classifier

    def embedder(self):
        if self._embedder is not None:
            return self._embedder
        if settings.use_stub_models or not settings.embeddings_enabled:
            self._embedder = None
        else:
            self._embedder = SentenceEmbeddingModel(settings.embedding_model)
        return self._embedder


model_hub = ModelHub()

