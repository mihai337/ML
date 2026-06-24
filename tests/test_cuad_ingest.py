import json

from ingestion.cuad_ingest import clause_type_for_question, extract_samples, load_cuad


def _q(category: str) -> str:
    return f'Highlight the parts (if any) of this contract related to "{category}" that should be reviewed.'


def test_clause_type_for_question_maps_cuad_categories():
    assert clause_type_for_question(_q("Governing Law")) == "GOVERNING_LAW"
    assert clause_type_for_question(_q("Termination For Convenience")) == "TERMINATION"
    assert clause_type_for_question(_q("Cap On Liability")) == "LIABILITY"


def test_clause_type_for_question_skips_unmapped_and_metadata():
    # Metadata / categories without a clean ClauseType mapping are skipped.
    assert clause_type_for_question(_q("Document Name")) is None
    assert clause_type_for_question(_q("Non-Compete")) is None
    assert clause_type_for_question("question with no category quotes") is None


def test_extract_samples_yields_only_mapped_answer_spans(tmp_path):
    payload = {
        "data": [{
            "title": "Doc",
            "paragraphs": [{
                "context": "ctx",
                "qas": [
                    {"question": _q("Governing Law"), "answers": [{"text": "governed by New York law"}]},
                    {"question": _q("Document Name"), "answers": [{"text": "Master Agreement"}]},
                ],
            }],
        }]
    }
    sample = tmp_path / "sample.json"
    sample.write_text(json.dumps(payload), encoding="utf-8")
    data = load_cuad(str(sample))
    samples = list(extract_samples(data))
    # Only the mapped "Governing Law" answer is kept; the metadata "Document Name" is skipped.
    assert len(samples) == 1
    title, clause_type, snippet = samples[0]
    assert title == "Doc"
    assert clause_type == "GOVERNING_LAW"
    assert "New York" in snippet
