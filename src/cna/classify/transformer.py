"""Fine-tune DistilBERT for specialty classification (Apple MPS GPU if available).

Usage: uv run python -m cna.classify.transformer --labels clean|all

A plain PyTorch training loop (no HF Trainer) so every step is visible:
tokenise -> batches -> class-weighted cross-entropy -> AdamW with warmup ->
early stopping on validation macro-F1 -> evaluate the best epoch once on test.
"""

import argparse
import json
import time

import mlflow
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from cna.classify.common import LABEL_SETS, evaluate_and_save, load_splits, start_mlflow_run
from cna.config import get_settings

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 512  # DistilBERT's limit; longer notes are truncated (analysed in Phase 2 report)
BATCH_SIZE = 16
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.1  # ramp the learning rate up over the first 10% of steps
MAX_EPOCHS = 10
PATIENCE = 2  # stop after 2 epochs without validation improvement


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_loader(tokenizer, texts, label_ids, shuffle: bool, seed: int) -> DataLoader:
    enc = tokenizer(
        list(texts),
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
        return_tensors="pt",
    )
    dataset = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(label_ids))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, generator=generator)


def class_weights(label_ids: np.ndarray, n_classes: int) -> torch.Tensor:
    """'Balanced' weights, same formula as sklearn: n_samples / (n_classes * count_c)."""
    counts = np.bincount(label_ids, minlength=n_classes)
    weights = len(label_ids) / (n_classes * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def predict_proba(model, loader, device) -> np.ndarray:
    model.eval()
    probs = []
    for input_ids, attention_mask, _ in loader:
        logits = model(
            input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)
        ).logits
        probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(probs)


def main(label_set: str, max_epochs: int) -> None:
    settings = get_settings()
    torch.manual_seed(settings.seed)
    device = get_device()

    splits = load_splits(label_set)
    train, val, test = splits["train"], splits["val"], splits["test"]
    classes = sorted(train["y"].unique())
    class_to_id = {c: i for i, c in enumerate(classes)}
    # Val/test may contain a class with no training notes (all-labels only); map it to -1
    # so it can never be predicted correctly, which is the honest outcome.
    ids = {
        name: df["y"].map(class_to_id).fillna(-1).astype(int).to_numpy()
        for name, df in splits.items()
    }
    print(f"{label_set}: {len(classes)} classes, train {len(train)}, device {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader = make_loader(tokenizer, train["text"], ids["train"], True, settings.seed)
    val_loader = make_loader(tokenizer, val["text"], ids["val"], False, settings.seed)
    test_loader = make_loader(tokenizer, test["text"], ids["test"], False, settings.seed)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(classes)
    ).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights(ids["train"], len(classes)).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * max_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(WARMUP_FRACTION * total_steps), total_steps
    )

    params = {
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_fraction": WARMUP_FRACTION,
        "max_epochs": max_epochs,
        "patience": PATIENCE,
        "class_weighted_loss": True,
        "device": str(device),
    }
    run_tags = {"model": "distilbert", "label_set": label_set}
    with start_mlflow_run(f"distilbert_{label_set}", run_tags):
        mlflow.log_params(params)
        best_f1, best_state, best_epoch, bad_epochs = -1.0, None, 0, 0
        start = time.time()

        for epoch in range(1, max_epochs + 1):
            model.train()
            epoch_start, total_loss = time.time(), 0.0
            for input_ids, attention_mask, labels in train_loader:
                logits = model(
                    input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)
                ).logits
                loss = loss_fn(logits, labels.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # avoid exploding steps
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                total_loss += loss.item()

            val_pred = predict_proba(model, val_loader, device).argmax(axis=1)
            val_f1 = f1_score(
                ids["val"],
                val_pred,
                labels=sorted(set(ids["val"]) - {-1}),
                average="macro",
                zero_division=0,
            )
            train_loss = total_loss / len(train_loader)
            mlflow.log_metrics({"train_loss": train_loss, "val_macro_f1": val_f1}, step=epoch)
            print(
                f"  epoch {epoch}: train loss {train_loss:.3f}, val macro-F1 {val_f1:.3f} "
                f"({time.time() - epoch_start:.0f}s)",
                flush=True,
            )

            if val_f1 > best_f1:
                best_f1, best_epoch, bad_epochs = val_f1, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= PATIENCE:
                    print(f"  early stopping: no improvement for {PATIENCE} epochs")
                    break

        minutes = (time.time() - start) / 60
        mlflow.log_metrics({"best_val_macro_f1": best_f1, "train_minutes": minutes})
        mlflow.log_param("best_epoch", best_epoch)
        print(f"Best epoch {best_epoch} (val macro-F1 {best_f1:.3f}), {minutes:.1f} min")

        # Test set: used once, with the best epoch's weights.
        model.load_state_dict(best_state)
        proba = predict_proba(model, test_loader, device)
        y_pred = np.array(classes)[proba.argmax(axis=1)]
        evaluate_and_save("distilbert", label_set, test, y_pred, proba, classes)

        out = settings.models_dir / f"distilbert_{label_set}"
        model.save_pretrained(out)
        tokenizer.save_pretrained(out)
        (out / "classes.json").write_text(json.dumps(classes))
        print(f"Model saved to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", choices=LABEL_SETS, default="clean")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    args = parser.parse_args()
    main(args.labels, args.max_epochs)
