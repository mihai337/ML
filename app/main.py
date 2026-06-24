import time
from typing import List, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from app.clause_splitter import split_into_clauses
from app.config import settings
from app.models import LabelScore, model_hub
from app.risk import assess_clause
from app.text_extraction import extract_text


app = FastAPI(title="Contract ML Service", version="0.1.0")


class MlAnalyzeRequest(BaseModel):
    contractId: str
    fileName: str
    mimeType: str
    base64Content: str


class MlClause(BaseModel):
    type: str
    title: str
    snippet: str
    confidence: float
    riskLevel: str


class MlSuggestion(BaseModel):
    title: str
    description: str
    priority: str


class MlModelMetadata(BaseModel):
    engine: str
    modelVersion: str
    latencyMs: int


class MlAnalyzeResponse(BaseModel):
    detectedClauses: List[MlClause]
    aiSuggestions: List[MlSuggestion]
    riskRationale: List[str]
    extractedText: str
    containsScannedPages: bool
    extractionEngine: str
    keyClauses: Optional[str] = None
    riskAssessmentReport: Optional[str] = None
    recommendedActions: Optional[str] = None
    modelMetadata: MlModelMetadata
    contractType: str
    contractTypeConfidence: float
    isContract: bool
    nonContractReason: Optional[str] = None


class MlExtractResponse(BaseModel):
    text: str
    extractionEngine: str
    containsScannedPages: bool


class EmbeddingRequest(BaseModel):
    text: Optional[str] = None
    texts: Optional[List[str]] = None


class EmbeddingResponse(BaseModel):
    embeddings: List[List[float]]


def _detect_contract_type(text: str) -> LabelScore:
    lowered = text.lower()
    if "service agreement" in lowered or "services" in lowered:
        return LabelScore(label="SERVICE_AGREEMENT", confidence=0.8)
    if "employment" in lowered:
        return LabelScore(label="EMPLOYMENT", confidence=0.75)
    if "license" in lowered:
        return LabelScore(label="LICENSE", confidence=0.75)
    return LabelScore(label="UNKNOWN", confidence=0.4)


def _classify_clause(text: str) -> LabelScore:
    classifier = model_hub.classifier()
    return classifier.predict(text)


def _build_suggestions(risk_suggestions: List[str]) -> List[MlSuggestion]:
    return [
        MlSuggestion(title="Risk mitigation", description=suggestion, priority="MEDIUM")
        for suggestion in risk_suggestions
    ]


@app.post("/v1/ml/extract-text", response_model=MlExtractResponse)
def extract_text_endpoint(request: MlAnalyzeRequest) -> MlExtractResponse:
    text, engine, contains_scanned_pages = extract_text(request.base64Content, request.mimeType)
    return MlExtractResponse(text=text, extractionEngine=engine, containsScannedPages=contains_scanned_pages)


@app.post("/v1/ml/analyze-text", response_model=MlAnalyzeResponse)
def analyze_text_endpoint(request: MlAnalyzeRequest) -> MlAnalyzeResponse:
    start = time.time()
    extracted_text, engine, contains_scanned_pages = extract_text(request.base64Content, request.mimeType)

    clauses = split_into_clauses(
        extracted_text,
        settings.min_clause_chars,
        settings.max_clause_chars,
        settings.max_clauses,
    )

    detected_clauses: List[MlClause] = []
    rationale: List[str] = []
    suggestions: List[str] = []

    for clause in clauses:
        classification = _classify_clause(clause)
        risk_level, clause_rationale, clause_suggestions = assess_clause(clause)
        rationale.extend(clause_rationale)
        suggestions.extend(clause_suggestions)
        detected_clauses.append(
            MlClause(
                type=classification.label,
                title=f"{classification.label.title()} clause",
                # Full clause text (already bounded to max_clause_chars by the splitter).
                # This field is what the backend embeds and feeds to the LLM, so truncating
                # it here would strip the context the LLM needs.
                snippet=clause,
                confidence=classification.confidence,
                riskLevel=risk_level,
            )
        )

    contract_type = _detect_contract_type(extracted_text)
    latency_ms = int((time.time() - start) * 1000)

    return MlAnalyzeResponse(
        detectedClauses=detected_clauses,
        aiSuggestions=_build_suggestions(suggestions),
        riskRationale=rationale,
        extractedText=extracted_text,
        containsScannedPages=contains_scanned_pages,
        extractionEngine=engine,
        modelMetadata=MlModelMetadata(
            engine="legal-bert-similarity" if not settings.use_stub_models else "stub",
            modelVersion=settings.legal_bert_model,
            latencyMs=latency_ms,
        ),
        contractType=contract_type.label,
        contractTypeConfidence=contract_type.confidence,
        isContract=True,
    )


@app.post("/v1/ml/embedding", response_model=EmbeddingResponse)
def embedding_endpoint(request: EmbeddingRequest) -> EmbeddingResponse:
    texts: List[str] = []
    if request.text:
        texts = [request.text]
    elif request.texts:
        texts = request.texts

    if not texts:
        return EmbeddingResponse(embeddings=[])

    embedder = model_hub.embedder()
    if embedder is None:
        return EmbeddingResponse(embeddings=[[0.0 for _ in range(8)] for _ in texts])

    return EmbeddingResponse(embeddings=embedder.embed(texts))
