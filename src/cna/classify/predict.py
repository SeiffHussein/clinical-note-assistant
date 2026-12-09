"""Load a saved classifier and predict the specialty of one note (used by the API).

Both models return the same shape: [(specialty, probability), ...] sorted high to low.
"""

import json
from pathlib import Path

import joblib
import numpy as np


class BaselineClassifier:
    def __init__(self, path: Path):
        self.pipeline = joblib.load(path)

    def predict(self, text: str, top_k: int = 3) -> list[tuple[str, float]]:
        proba = self.pipeline.predict_proba([text])[0]
        return _top_k(self.pipeline.classes_, proba, top_k)


class DistilBertClassifier:
    def __init__(self, folder: Path):
        import torch  # heavy imports only when this model is actually used
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from cna.classify.transformer import MAX_LENGTH, get_device

        self.torch = torch
        self.max_length = MAX_LENGTH
        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder).to(self.device)
        self.model.eval()
        self.classes = json.loads((folder / "classes.json").read_text())

    def predict(self, text: str, top_k: int = 3) -> list[tuple[str, float]]:
        enc = self.tokenizer(
            text, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(self.device)
        with self.torch.no_grad():
            proba = self.torch.softmax(self.model(**enc).logits, dim=-1)[0].cpu().numpy()
        return _top_k(self.classes, proba, top_k)


def _top_k(classes, proba: np.ndarray, k: int) -> list[tuple[str, float]]:
    order = np.argsort(proba)[::-1][:k]
    return [(str(classes[i]), round(float(proba[i]), 4)) for i in order]
