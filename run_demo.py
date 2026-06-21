import base64
import json

from fastapi.testclient import TestClient

from app.main import app


def main() -> None:
    client = TestClient(app)
    sample_text = (
        "This Service Agreement includes payment terms and a limitation of liability. "
        "The parties agree to keep all information confidential."
    )
    payload = {
        "contractId": "demo",
        "fileName": "demo.txt",
        "mimeType": "text/plain",
        "base64Content": base64.b64encode(sample_text.encode("utf-8")).decode("utf-8"),
    }

    response = client.post("/v1/ml/analyze-text", json=payload)
    response.raise_for_status()
    print(json.dumps(response.json(), indent=2))


if __name__ == "__main__":
    main()

