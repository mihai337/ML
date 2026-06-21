from ingestion.cuad_ingest import classify_clause_type, extract_samples, load_cuad


def test_classify_clause_type():
    assert classify_clause_type("Termination clause") == "TERMINATION"
    assert classify_clause_type("Payment terms") == "PAYMENT"


def test_extract_samples(tmp_path):
    sample = tmp_path / "sample.json"
    sample.write_text(
        '{"data":[{"title":"Doc","paragraphs":[{"context":"text","qas":[{"question":"Termination clause","answers":[{"text":"termination"}]}]}]}]}',
        encoding="utf-8",
    )
    data = load_cuad(str(sample))
    samples = list(extract_samples(data))
    assert samples
    title, clause_type, snippet = samples[0]
    assert title == "Doc"
    assert clause_type == "TERMINATION"
    assert "termination" in snippet

