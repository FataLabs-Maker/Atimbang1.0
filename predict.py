"""Predict the tool label for one request with Atimbang1.0.

Usage:
    python predict.py "Will it rain in London tomorrow?"
"""

import pickle
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def structured_features(texts):
    scripts = [
        (0x0041, 0x024F), (0x0400, 0x04FF), (0x0600, 0x06FF),
        (0x4E00, 0x9FFF), (0x3040, 0x30FF), (0xAC00, 0xD7AF),
        (0x0E00, 0x0E7F), (0x0900, 0x097F), (0x0980, 0x09FF),
        (0x0590, 0x05FF), (0x0370, 0x03FF),
    ]
    out = []
    for text in texts:
        n = max(len(text), 1)
        words = text.split()
        feats = [
            len(text), len(words), np.mean([len(w) for w in words]) if words else 0,
            sum(c.isdigit() for c in text) / n,
            sum(c.isupper() for c in text) / n,
            text.count("?"), text.count("!"), text.count("."),
            text.count(","), text.count("%"), text.count("@"),
            int(bool(re.search(r"https?://|www\.", text))),
            int(bool(re.search(r"\d{1,2}[:.]\d{2}", text))),
            int(bool(re.search(r"\d+\s*[+\-*/x=]\s*\d+", text))),
            int(bool(re.search(r"[$€£¥]", text))),
            sum(c in "+-*/=<>^" for c in text),
        ]
        for lo, hi in scripts:
            feats.append(sum(lo <= ord(c) <= hi for c in text) / n)
        out.append(feats)
    return np.asarray(out, dtype=np.float32)


def aligned_proba(model, matrix, labels):
    proba = model.predict_proba(matrix)
    out = np.zeros((1, len(labels)))
    for j, label in enumerate(model.classes_):
        out[0, labels.index(label)] = proba[0, j]
    return out


def predict(text):
    with open(ROOT / "atimbang1.0.pkl", "rb") as fh:
        bundle = pickle.load(fh)
    labels = bundle["labels"]
    weights = bundle["weights"]
    combined = (
        weights[0] * aligned_proba(
            bundle["word_model"],
            bundle["word_vectorizer"].transform([text]), labels)
        + weights[1] * aligned_proba(
            bundle["char_model"],
            bundle["char_vectorizer"].transform([text]), labels)
        + weights[2] * aligned_proba(
            bundle["forest"], structured_features([text]), labels)
    )[0]
    best = int(np.argmax(combined))
    confidence = float(combined[best])
    return {
        "model": bundle["model_name"],
        "label": labels[best],
        "confidence": round(confidence, 4),
        "action": "execute" if confidence >= bundle["confidence_threshold"]
                  else bundle["fallback"],
        "scores": {label: round(float(combined[i]), 4)
                   for i, label in enumerate(labels)},
    }


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "Will it rain in London tomorrow?"
    result = predict(text)
    print(f"{result['label']}  confidence={result['confidence']}  "
          f"action={result['action']}")
