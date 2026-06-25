"""Fine-tune Legal-BERT as a clause-type classifier on CUAD.

Trains a sequence-classification head on the CUAD clause spans (the 6 clause types CUAD
covers) and reports per-label metrics plus an apples-to-apples comparison against the current
zero-shot classifier on the same held-out test set. Runs on the Apple-Silicon GPU (MPS) when
available. Saves the model + tokenizer so it can be loaded later via ML_CLAUSE_CLASSIFIER_PATH.

Uses an explicit training loop (not the HF Trainer) because the Trainer does not reliably move
batches to the MPS device on Apple Silicon.

Usage:
    cd ML
    .venv/bin/python training/train_clause_classifier.py \
        --cuad-path /Users/mihai/Downloads/CUAD_v1.json
"""
import argparse
import math
import os
import sys
from pathlib import Path

# Make `ingestion` and `app` importable when run as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from ingestion.cuad_ingest import chunk_clauses, extract_samples, load_cuad


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Legal-BERT on CUAD clause types")
    parser.add_argument("--cuad-path", default="/Users/mihai/Downloads/CUAD_v1.json")
    parser.add_argument("--model-name", default="nlpaueb/legal-bert-base-uncased")
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent.parent / "models" / "clause-classifier"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-samples", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-baseline", action="store_true", help="Skip the zero-shot comparison")
    return parser.parse_args()


class ClauseDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def load_dataset(cuad_path: str, max_samples: int):
    data = load_cuad(cuad_path)
    clauses = chunk_clauses(extract_samples(data), max_samples)
    texts = [text for _, _, text in clauses]
    labels = [label for _, label, _ in clauses]
    return texts, labels


def predict(model, dataset, device, batch_size: int = 32):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size)
    preds = []
    with torch.no_grad():
        for batch in loader:
            batch.pop("labels", None)
            batch = {key: val.to(device) for key, val in batch.items()}
            logits = model(**batch).logits
            preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())
    return preds


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    print(f"Loading CUAD from {args.cuad_path} ...")
    texts, label_names = load_dataset(args.cuad_path, args.max_samples)
    classes = sorted(set(label_names))
    label2id = {label: i for i, label in enumerate(classes)}
    id2label = {i: label for label, i in label2id.items()}
    y = [label2id[label] for label in label_names]
    print(f"{len(texts)} clauses across {len(classes)} classes: {classes}")

    # 80 / 10 / 10 stratified split.
    x_train, x_tmp, y_train, y_tmp = train_test_split(
        texts, y, test_size=0.2, random_state=args.seed, stratify=y
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_tmp, y_tmp, test_size=0.5, random_state=args.seed, stratify=y_tmp
    )
    print(f"train={len(x_train)} val={len(x_val)} test={len(x_test)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def encode(texts_):
        return tokenizer(texts_, truncation=True, padding="max_length", max_length=args.max_length)

    train_ds = ClauseDataset(encode(x_train), y_train)
    val_ds = ClauseDataset(encode(x_val), y_val)
    test_ds = ClauseDataset(encode(x_test), y_test)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(classes), id2label=id2label, label2id=label2id
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}")
    model.to(device)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    print(f"Training for {args.epochs} epoch(s), {len(train_loader)} steps/epoch ...")
    step = 0
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = {key: val.to(device) for key, val in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item()
            step += 1
            if step % 50 == 0:
                print(f"  epoch {epoch + 1} step {step}/{total_steps} loss {running / 50:.4f}")
                running = 0.0
        val_preds = predict(model, val_ds, device)
        print(f"epoch {epoch + 1}: val_acc={accuracy_score(y_val, val_preds):.4f} "
              f"val_macro_f1={f1_score(y_val, val_preds, average='macro'):.4f}")

    print("\n=== FINE-TUNED test metrics ===")
    ft_preds = predict(model, test_ds, device)
    print(f"accuracy={accuracy_score(y_test, ft_preds):.4f}  macro_f1={f1_score(y_test, ft_preds, average='macro'):.4f}")
    print(classification_report(y_test, ft_preds, target_names=classes, digits=3, zero_division=0))

    if not args.no_baseline:
        run_zero_shot_baseline(x_test, y_test, classes, label2id)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print(f"\nSaved fine-tuned model to {out}")


def run_zero_shot_baseline(x_test, y_test, classes, label2id) -> None:
    """Compare against the current zero-shot classifier on the same test clauses."""
    try:
        from app.models import LegalBertClassifier
        from app.config import settings

        print("\n=== ZERO-SHOT baseline (current approach) on the same test set ===")
        clf = LegalBertClassifier(settings.legal_bert_model)
        zs_preds = [label2id.get(clf.predict(text).label, -1) for text in x_test]
        accuracy = accuracy_score(y_test, zs_preds)
        macro = f1_score(y_test, zs_preds, average="macro", labels=list(range(len(classes))), zero_division=0)
        print(f"accuracy={accuracy:.4f}  macro_f1={macro:.4f}")
    except Exception as exc:  # noqa: BLE001 - baseline is best-effort
        print(f"(zero-shot baseline skipped: {exc})")


if __name__ == "__main__":
    main()
