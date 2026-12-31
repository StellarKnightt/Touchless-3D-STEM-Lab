"""Train and compare 4 static hand gesture classifiers:
1. Random Forest
2. SVM (RBF kernel)
3. XGBoost
4. PyTorch MLP

Saves the best model, scaler, label encoder, metrics.json, and evaluation plots
to ml/artifacts/static/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.features import get_static_feature_names

DATA_PATH = ROOT / "ml" / "data" / "static_gestures.csv"
ARTIFACT_DIR = ROOT / "ml" / "artifacts" / "static"


class StaticGestureMLP(nn.Module):
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
    epochs: int = 35,
) -> Tuple[StaticGestureMLP, np.ndarray, Dict[str, List[float]], float]:
    torch.manual_seed(42)
    device = torch.device("cpu")
    model = StaticGestureMLP(X_train.shape[1], num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    history: Dict[str, List[float]] = {"train_loss": [], "train_acc": [], "val_acc": []}

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(yb)
            preds = logits.argmax(dim=1)
            correct += int((preds == yb).sum().item())
            total += len(yb)

        model.eval()
        with torch.no_grad():
            val_preds = model(X_test_t).argmax(dim=1).cpu().numpy()
            val_acc = float(accuracy_score(y_test, val_preds))

        history["train_loss"].append(running_loss / max(total, 1))
        history["train_acc"].append(correct / max(total, 1))
        history["val_acc"].append(val_acc)

    train_time = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        preds = model(X_test_t).argmax(dim=1).cpu().numpy()
    return model, preds, history, train_time


def _save_confusion_matrix(cm: np.ndarray, classes: List[str], title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        title=title,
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
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _save_model_comparison(results: Dict[str, Dict], out_path: Path) -> None:
    names = list(results.keys())
    accs = [results[n]["accuracy"] * 100 for n in names]
    f1s = [results[n]["f1_macro"] * 100 for n in names]

    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.8))
    b1 = ax.bar(x - w / 2, accs, w, label="Accuracy (%)", color="#4f46e5")
    b2 = ax.bar(x + w / 2, f1s, w, label="Macro F1 (%)", color="#06b6d4")
    ax.set_ylabel("Score (%)")
    ax.set_title("Static Hand Gesture Model Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(max(0, min(accs + f1s) - 10), 102)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _save_learning_curve(history: Dict[str, List[float]], out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    ax1.plot(epochs, history["train_loss"], color="#ef4444", linewidth=2)
    ax1.set_title("MLP Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Acc", color="#4f46e5", linewidth=2)
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], label="Val Acc", color="#10b981", linewidth=2)
    ax2.set_title("MLP Accuracy Curve")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run generate_baseline_data.py first.")

    df = pd.read_csv(DATA_PATH)
    feature_cols = get_static_feature_names()
    X = df[feature_cols].values.astype(np.float32)
    le = LabelEncoder()
    y = le.fit_transform(df["label"].values)
    classes = le.classes_.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.22, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    sklearn_models = {
        "Random Forest": RandomForestClassifier(n_estimators=220, max_depth=16, random_state=42),
        "SVM (RBF)": SVC(C=4.0, kernel="rbf", probability=True, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=180,
            max_depth=5,
            learning_rate=0.1,
            eval_metric="mlogloss",
            random_state=42,
            verbosity=0,
        ),
    }

    results: Dict[str, Dict] = {}
    fitted_models = {}

    for name, clf in sklearn_models.items():
        t0 = time.perf_counter()
        clf.fit(X_train_s, y_train)
        train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        preds = clf.predict(X_test_s)
        infer_ms = ((time.perf_counter() - t1) / max(len(X_test_s), 1)) * 1000.0

        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision_macro": round(float(precision_score(y_test, preds, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(y_test, preds, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
            "train_time_s": round(train_time, 3),
            "inference_ms": round(infer_ms, 4),
        }
        fitted_models[name] = (clf, preds)

    # PyTorch MLP
    mlp_model, mlp_preds, mlp_hist, mlp_time = train_mlp(
        X_train_s, y_train, X_test_s, y_test, num_classes=len(classes), epochs=35
    )
    t1 = time.perf_counter()
    with torch.no_grad():
        _ = mlp_model(torch.tensor(X_test_s, dtype=torch.float32))
    mlp_infer_ms = ((time.perf_counter() - t1) / max(len(X_test_s), 1)) * 1000.0

    results["PyTorch MLP"] = {
        "accuracy": round(float(accuracy_score(y_test, mlp_preds)), 4),
        "precision_macro": round(float(precision_score(y_test, mlp_preds, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test, mlp_preds, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, mlp_preds, average="macro", zero_division=0)), 4),
        "train_time_s": round(mlp_time, 3),
        "inference_ms": round(mlp_infer_ms, 4),
    }

    # Select best model (prefer sklearn model on tie for super-fast joblib serving)
    best_name = max(results.keys(), key=lambda k: (results[k]["f1_macro"], results[k]["accuracy"]))

    # Save scaler, label encoder, and best model
    joblib.dump(scaler, ARTIFACT_DIR / "scaler.joblib")
    joblib.dump(le, ARTIFACT_DIR / "label_encoder.joblib")
    torch.save(
        {
            "state_dict": mlp_model.state_dict(),
            "in_features": X_train_s.shape[1],
            "num_classes": len(classes),
            "classes": classes,
        },
        ARTIFACT_DIR / "mlp.pt",
    )

    if best_name in fitted_models:
        best_model, best_preds = fitted_models[best_name]
        best_type = "sklearn"
    else:
        # Also save best sklearn bundle as fallback
        best_sk = max(fitted_models.keys(), key=lambda k: results[k]["f1_macro"])
        best_model = fitted_models[best_sk][0]
        best_preds = mlp_preds
        best_type = "torch_mlp"

    joblib.dump(best_model, ARTIFACT_DIR / "best_model.joblib")

    cm = confusion_matrix(y_test, best_preds)
    _save_confusion_matrix(cm, classes, f"Static Gesture Confusion Matrix ({best_name})", ARTIFACT_DIR / "confusion_matrix.png")
    _save_model_comparison(results, ARTIFACT_DIR / "model_comparison.png")
    _save_learning_curve(mlp_hist, ARTIFACT_DIR / "mlp_learning_curve.png")

    report = classification_report(y_test, best_preds, target_names=classes, output_dict=True, zero_division=0)
    metrics_payload = {
        "task": "static_gesture_classification",
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "num_features": int(X.shape[1]),
        "classes": classes,
        "best_model": best_name,
        "best_model_type": best_type,
        "models": results,
        "per_class_report": {
            c: {
                "precision": round(float(report[c]["precision"]), 4),
                "recall": round(float(report[c]["recall"]), 4),
                "f1": round(float(report[c]["f1-score"]), 4),
                "support": int(report[c]["support"]),
            }
            for c in classes
        },
        "source_breakdown": df["source"].value_counts().to_dict() if "source" in df.columns else {"baseline": int(len(df))},
    }
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"Static gesture training complete. Best: {best_name} (F1={results[best_name]['f1_macro']:.4f})")
    for k, v in results.items():
        print(f"  - {k:14s}: acc={v['accuracy']:.4f}, f1={v['f1_macro']:.4f}, time={v['train_time_s']:.2f}s")


if __name__ == "__main__":
    main()

