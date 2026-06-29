"""Evaluate the zero-shot Legal-BERT classifier on the CUAD test set.

Reproduces the exact same train/val/test split as train_clause_classifier.py (seed 42), runs
the zero-shot classifier on the held-out test clauses, and reports accuracy, macro-averaged
F1, the per-label report, and the 7-type end-to-end check. Mirrors the fine-tuned evaluation
so the two are directly comparable.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from ingestion.cuad_ingest import chunk_clauses, extract_samples, load_cuad
from app.config import settings
from app.models import LegalBertClassifier

CUAD_PATH = os.environ.get("CUAD_PATH", "/Users/mihai/Downloads/CUAD_v1.json")
SEED = 42
MAX_SAMPLES = 6000

# Same 7 hand-crafted clauses used for the fine-tuned end-to-end check.
END_TO_END = [
    ("This Agreement is governed by the laws of Delaware.", "GOVERNING_LAW"),
    ("Licensee is granted a non-exclusive license to the software and IP.", "INTELLECTUAL_PROPERTY"),
    ("Either party may terminate upon thirty days written notice.", "TERMINATION"),
    ("Total liability shall not exceed the fees paid in 12 months.", "LIABILITY"),
    ("Each party shall keep confidential information secret and not disclose it.", "CONFIDENTIALITY"),
    ("The processor shall comply with GDPR and protect personal data.", "DATA_PROTECTION"),
    ("Neither party is liable for delays caused by force majeure events.", "FORCE_MAJEURE"),
]


def main() -> None:
    data = load_cuad(CUAD_PATH)
    clauses = chunk_clauses(extract_samples(data), MAX_SAMPLES)
    texts = [t for _, _, t in clauses]
    labels = [l for _, l, _ in clauses]
    classes = sorted(set(labels))
    label2id = {l: i for i, l in enumerate(classes)}
    y = [label2id[l] for l in labels]

    _, x_tmp, _, y_tmp = train_test_split(texts, y, test_size=0.2, random_state=SEED, stratify=y)
    _, x_test, _, y_test = train_test_split(x_tmp, y_tmp, test_size=0.5, random_state=SEED, stratify=y_tmp)
    print(f"test clauses: {len(x_test)}   classes: {classes}")

    print("loading zero-shot Legal-BERT ...")
    clf = LegalBertClassifier(settings.legal_bert_model)

    # Zero-shot predicts over all 10 labels; predictions outside the 6 CUAD test classes
    # are mapped to -1 (i.e. counted as wrong), matching the training-time baseline.
    preds = [label2id.get(clf.predict(t).label, -1) for t in x_test]
    acc = accuracy_score(y_test, preds)
    mf1 = f1_score(y_test, preds, average="macro", labels=list(range(len(classes))), zero_division=0)

    print(f"\n=== ZERO-SHOT on CUAD test set ===")
    print(f"accuracy={acc:.4f}  macro_f1={mf1:.4f}")
    print(classification_report(y_test, preds, labels=list(range(len(classes))),
                                target_names=classes, digits=3, zero_division=0))

    print("=== End-to-end (all types) ===")
    correct = 0
    for text, expected in END_TO_END:
        pred = clf.predict(text).label
        ok = pred == expected
        correct += ok
        print(f"  {'OK' if ok else 'XX'} {pred:22} (expected {expected})")
    print(f"{correct}/{len(END_TO_END)} correct")


if __name__ == "__main__":
    main()
