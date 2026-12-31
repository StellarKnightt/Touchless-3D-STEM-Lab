"""Train and compare k-mer DNA sequence classifiers:
1. Multinomial Naive Bayes
2. Logistic Regression
3. Random Forest

Saves best model, TF-IDF k-mer vectorizer, metrics.json, and confusion matrix.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "ml" / "data" / "dna_sequences.csv"
ARTIFACT_DIR = ROOT / "ml" / "artifacts" / "dna"


def _kmers(seq: str, ks=(3, 4)) -> str:
    s = "".join(ch for ch in seq.upper() if ch in "ATGC")
    tokens: List[str] = []
    for k in ks:
        tokens.extend(s[i : i + k] for i in range(max(0, len(s) - k + 1)))
    return " ".join(tokens)


def _save_confusion_matrix(cm: np.ndarray, classes: List[str], title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    im = ax.imshow(cm, cmap="Greens")
    ax.figure.colorbar(im, ax=ax)
    short = [c.replace("_", "\n") for c in classes]
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=short,
        yticklabels=short,
        title=title,
        ylabel="True Class",
        xlabel="Predicted Class",
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"DNA dataset not found at {DATA_PATH}.")

    df = pd.read_csv(DATA_PATH)
    texts = df["sequence"].astype(str).apply(_kmers)
    labels = df["label"].astype(str).values
    classes = sorted(df["label"].astype(str).unique().tolist())

    X_train_t, X_test_t, y_train, y_test = train_test_split(
        texts, labels, test_size=0.22, random_state=42, stratify=labels
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 1),
        token_pattern=r"\b[ATGC]{3,4}\b",
        lowercase=False,
        min_df=2,
    )
    X_train = vectorizer.fit_transform(X_train_t)
    X_test = vectorizer.transform(X_test_t)

    candidates = {
        "Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=3.0, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=18, random_state=42),
    }

    results: Dict[str, Dict] = {}
    fitted = {}
    for name, clf in candidates.items():
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_time = time.perf_counter() - t0
        preds = clf.predict(X_test)
        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision_macro": round(float(precision_score(y_test, preds, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(y_test, preds, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
            "train_time_s": round(train_time, 3),
        }
        fitted[name] = (clf, preds)

    best_name = max(results.keys(), key=lambda k: (results[k]["f1_macro"], results[k]["accuracy"]))
    best_model, best_preds = fitted[best_name]

    joblib.dump(best_model, ARTIFACT_DIR / "dna_model.joblib")
    joblib.dump(vectorizer, ARTIFACT_DIR / "vectorizer.joblib")

    cm = confusion_matrix(y_test, best_preds, labels=classes)
    _save_confusion_matrix(cm, classes, f"DNA k-mer Confusion Matrix ({best_name})", ARTIFACT_DIR / "confusion_matrix.png")

    payload = {
        "task": "dna_sequence_kmer_classification",
        "dataset_size": int(len(df)),
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "vocab_size": int(len(vectorizer.vocabulary_)),
        "kmer_sizes": [3, 4],
        "classes": classes,
        "best_model": best_name,
        "models": results,
    }
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"DNA k-mer training complete. Best: {best_name} (F1={results[best_name]['f1_macro']:.4f})")
    for k, v in results.items():
        print(f"  - {k:20s}: acc={v['accuracy']:.4f}, f1={v['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
