"""Train and compare BiGRU and 1D-CNN models for dynamic gesture recognition."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.dynamic_gesture.model import DynamicGestureBiGRU, DynamicGestureCNN1D

DATA_PATH = ROOT / "ml" / "data" / "dynamic_gestures.npz"
ARTIFACT_DIR = ROOT / "ml" / "artifacts" / "dynamic"


def _train_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 24,
) -> Tuple[nn.Module, np.ndarray, Dict[str, List[float]], float, float]:
    torch.manual_seed(42)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
        ),
        batch_size=32,
        shuffle=True,
    )
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    history: Dict[str, List[float]] = {"train_loss": [], "val_acc": []}
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        total = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)
            total += len(yb)

        model.eval()
        with torch.no_grad():
            val_preds = model(X_test_t).argmax(dim=1).numpy()
            val_acc = float(accuracy_score(y_test, val_preds))

        history["train_loss"].append(total_loss / max(total, 1))
        history["val_acc"].append(val_acc)

    train_time = time.perf_counter() - t0
    model.eval()
    t1 = time.perf_counter()
    with torch.no_grad():
        preds = model(X_test_t).argmax(dim=1).numpy()
    infer_ms = ((time.perf_counter() - t1) / max(len(X_test), 1)) * 1000.0
    return model, preds, history, train_time, infer_ms


def _save_plots(
    histories: Dict[str, Dict[str, List[float]]],
    cm: np.ndarray,
    classes: List[str],
    best_name: str,
) -> None:
    # Training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    colors = {"BiGRU": "#4f46e5", "1D-CNN": "#06b6d4"}
    for name, hist in histories.items():
        ep = range(1, len(hist["train_loss"]) + 1)
        ax1.plot(ep, hist["train_loss"], label=name, color=colors.get(name, "#64748b"), linewidth=2)
        ax2.plot(ep, [a * 100 for a in hist["val_acc"]], label=name, color=colors.get(name, "#64748b"), linewidth=2)
    ax1.set_title("Dynamic Gesture Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.set_title("Dynamic Gesture Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(ARTIFACT_DIR / "training_curve.png", dpi=140)
    plt.close(fig)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(cm, cmap="Purples")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        title=f"Dynamic Gesture Confusion Matrix ({best_name})",
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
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
    fig.savefig(ARTIFACT_DIR / "confusion_matrix.png", dpi=140)
    plt.close(fig)


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dynamic dataset not found at {DATA_PATH}.")

    data = np.load(DATA_PATH, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    classes = [str(c) for c in data["classes"].tolist()]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.22, random_state=42, stratify=y
    )

    candidates = {
        "BiGRU": DynamicGestureBiGRU(input_dim=X.shape[2], num_classes=len(classes)),
        "1D-CNN": DynamicGestureCNN1D(input_dim=X.shape[2], num_classes=len(classes)),
    }

    results: Dict[str, Dict] = {}
    histories: Dict[str, Dict[str, List[float]]] = {}
    trained = {}

    for name, model in candidates.items():
        m, preds, hist, t_train, infer_ms = _train_model(
            model, X_train, y_train, X_test, y_test, epochs=24
        )
        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision_macro": round(float(precision_score(y_test, preds, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(y_test, preds, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
            "train_time_s": round(t_train, 3),
            "inference_ms": round(infer_ms, 4),
        }
        histories[name] = hist
        trained[name] = (m, preds)

    best_name = max(results.keys(), key=lambda k: (results[k]["f1_macro"], results[k]["accuracy"]))
    best_model, best_preds = trained[best_name]

    torch.save(
        {
            "arch": best_name,
            "state_dict": best_model.state_dict(),
            "input_dim": int(X.shape[2]),
            "seq_len": int(X.shape[1]),
            "num_classes": len(classes),
            "classes": classes,
        },
        ARTIFACT_DIR / "best_sequence_model.pt",
    )

    cm = confusion_matrix(y_test, best_preds)
    _save_plots(histories, cm, classes, best_name)

    payload = {
        "task": "dynamic_gesture_sequence_dl",
        "dataset_size": int(len(X)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "sequence_shape": [int(X.shape[1]), int(X.shape[2])],
        "classes": classes,
        "best_model": best_name,
        "models": results,
    }
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Dynamic gesture DL training complete. Best: {best_name} (F1={results[best_name]['f1_macro']:.4f})")
    for k, v in results.items():
        print(f"  - {k:8s}: acc={v['accuracy']:.4f}, f1={v['f1_macro']:.4f}, time={v['train_time_s']:.2f}s")


if __name__ == "__main__":
    main()

