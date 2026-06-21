import base64
import os

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("ML_USE_STUB_MODELS", "true")

from app.main import app  # noqa: E402


@pytest.fixture()
def client():
    return TestClient(app)


def _payload(text: str):
    return {
        "contractId": "test",
        "fileName": "test.txt",
        "mimeType": "text/plain",
        "base64Content": base64.b64encode(text.encode("utf-8")).decode("utf-8"),
    }


def test_extract_text(client):
    response = client.post("/v1/ml/extract-text", json=_payload("hello"))
    assert response.status_code == 200
    data = response.json()
    assert "text" in data
    assert "extractionEngine" in data


def test_analyze_text(client):
    response = client.post(
        "/v1/ml/analyze-text",
        json=_payload("Confidentiality and liability clauses apply."),
    )
    assert response.status_code == 200
    data = response.json()
    assert "detectedClauses" in data
    assert "modelMetadata" in data
    assert "contractType" in data


def test_embedding(client):
    response = client.post("/v1/ml/embedding", json={"text": "Hello"})
    assert response.status_code == 200
    data = response.json()
    assert "embeddings" in data

