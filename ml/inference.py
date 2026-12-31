"""Unified real-time ML/DL inference service for:
1. Static hand gesture classification (83 engineered features)
2. Dynamic motion gesture sequence DL (BiGRU / 1D-CNN on 30-frame window)
3. DNA k-mer sequence bioinformatics classification (TF-IDF 3/4-mers)
4. Live webcam sample appending to ml/data/static_gestures.csv
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.dynamic_gesture.model import DynamicGestureBiGRU, DynamicGestureCNN1D
from ml.features import (
    extract_sequence_features,
    extract_static_features,
    get_static_feature_names,
)
from ml.smoothing import GestureSmootherRegistry

STATIC_DIR = ROOT / "ml" / "artifacts" / "static"
DYNAMIC_DIR = ROOT / "ml" / "artifacts" / "dynamic"
DNA_DIR = ROOT / "ml" / "artifacts" / "dna"
DATA_DIR = ROOT / "ml" / "data"


class StaticGestureMLP(torch.nn.Module):
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_features, 128),
            torch.nn.BatchNorm1d(128),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.25),
            torch.nn.Linear(128, 64),
            torch.nn.BatchNorm1d(64),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.20),
            torch.nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _dna_kmers(seq: str, ks=(3, 4)) -> str:
    s = "".join(ch for ch in seq.upper() if ch in "ATGC")
    tokens: List[str] = []
    for k in ks:
        tokens.extend(s[i : i + k] for i in range(max(0, len(s) - k + 1)))
    return " ".join(tokens)


class MLInferenceHub:
    def __init__(self) -> None:
        self.smoothers = GestureSmootherRegistry()

        # Static gesture bundle
        self.static_model = None
        self.static_mlp = None
        self.static_scaler = None
        self.static_le = None
        self.static_meta: Dict[str, Any] = {}

        # Dynamic gesture bundle
        self.dynamic_model = None
        self.dynamic_classes: List[str] = []
        self.dynamic_seq_len: int = 30
        self.dynamic_meta: Dict[str, Any] = {}

        # DNA classifier bundle
        self.dna_model = None
        self.dna_vectorizer = None
        self.dna_meta: Dict[str, Any] = {}

        self.load_all()

    def load_all(self) -> None:
        self._load_static()
        self._load_dynamic()
        self._load_dna()

    def _load_static(self) -> None:
        metrics_path = STATIC_DIR / "metrics.json"
        if not metrics_path.exists():
            return
        self.static_meta = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.static_scaler = joblib.load(STATIC_DIR / "scaler.joblib")
        self.static_le = joblib.load(STATIC_DIR / "label_encoder.joblib")
        self.static_model = joblib.load(STATIC_DIR / "best_model.joblib")

        mlp_path = STATIC_DIR / "mlp.pt"
        if mlp_path.exists() and self.static_meta.get("best_model_type") == "torch_mlp":
            ckpt = torch.load(mlp_path, map_location="cpu", weights_only=False)
            mlp = StaticGestureMLP(ckpt["in_features"], ckpt["num_classes"])
            mlp.load_state_dict(ckpt["state_dict"])
            mlp.eval()
            self.static_mlp = mlp

    def _load_dynamic(self) -> None:
        metrics_path = DYNAMIC_DIR / "metrics.json"
        ckpt_path = DYNAMIC_DIR / "best_sequence_model.pt"
        if not metrics_path.exists() or not ckpt_path.exists():
            return
        self.dynamic_meta = json.loads(metrics_path.read_text(encoding="utf-8"))
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        arch = ckpt.get("arch", "BiGRU")
        if arch == "1D-CNN":
            model = DynamicGestureCNN1D(input_dim=ckpt["input_dim"], num_classes=ckpt["num_classes"])
        else:
            model = DynamicGestureBiGRU(input_dim=ckpt["input_dim"], num_classes=ckpt["num_classes"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self.dynamic_model = model
        self.dynamic_classes = [str(c) for c in ckpt["classes"]]
        self.dynamic_seq_len = int(ckpt.get("seq_len", 30))

    def _load_dna(self) -> None:
        metrics_path = DNA_DIR / "metrics.json"
        if not metrics_path.exists():
            return
        self.dna_meta = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.dna_model = joblib.load(DNA_DIR / "dna_model.joblib")
        self.dna_vectorizer = joblib.load(DNA_DIR / "vectorizer.joblib")

    def predict_static(
        self,
        landmarks: List[List[float]],
        session_id: str = "default",
        smooth: bool = True,
    ) -> Dict[str, Any]:
        if self.static_model is None and self.static_mlp is None:
            return {"error": "Static gesture model not trained yet."}

        pts = self.smoothers.smooth_landmarks(session_id, landmarks) if smooth else landmarks
        feats = extract_static_features(pts).reshape(1, -1)
        feats_s = self.static_scaler.transform(feats)
        classes = self.static_le.classes_.tolist()

        if self.static_mlp is not None:
            with torch.no_grad():
                probs = F.softmax(self.static_mlp(torch.tensor(feats_s, dtype=torch.float32)), dim=1)[0].numpy()
            model_name = "PyTorch MLP"
        else:
            if hasattr(self.static_model, "predict_proba"):
                probs = self.static_model.predict_proba(feats_s)[0]
            else:
                pred_idx = int(self.static_model.predict(feats_s)[0])
                probs = np.zeros(len(classes), dtype=np.float32)
                probs[pred_idx] = 1.0
            model_name = self.static_meta.get("best_model", "sklearn")

        best_idx = int(np.argmax(probs))
        return {
            "gesture": classes[best_idx],
            "confidence": round(float(probs[best_idx]), 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)},
            "model": model_name,
            "smoothed": smooth,
            "smoothed_landmarks": pts if smooth else None,
        }

    def predict_dynamic(self, sequence: List[List[List[float]]]) -> Dict[str, Any]:
        if self.dynamic_model is None:
            return {"error": "Dynamic gesture model not trained yet."}

        feats = extract_sequence_features(sequence, target_len=self.dynamic_seq_len)
        x = torch.tensor(feats[None, :, :], dtype=torch.float32)
        with torch.no_grad():
            probs = F.softmax(self.dynamic_model(x), dim=1)[0].numpy()

        best_idx = int(np.argmax(probs))
        return {
            "motion": self.dynamic_classes[best_idx],
            "confidence": round(float(probs[best_idx]), 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(self.dynamic_classes, probs)},
            "model": self.dynamic_meta.get("best_model", "BiGRU"),
        }

    def analyze_dna(self, sequence: str) -> Dict[str, Any]:
        if self.dna_model is None or self.dna_vectorizer is None:
            return {"error": "DNA k-mer model not trained yet."}

        cleaned = "".join(ch for ch in sequence.upper() if ch in "ATGC")
        if len(cleaned) < 6:
            return {"error": "Provide at least 6 valid DNA bases (A, T, G, C)."}

        text = _dna_kmers(cleaned)
        vec = self.dna_vectorizer.transform([text])
        classes = self.dna_model.classes_.tolist()
        probs = self.dna_model.predict_proba(vec)[0]
        best_idx = int(np.argmax(probs))

        gc_count = cleaned.count("G") + cleaned.count("C")
        at_count = cleaned.count("A") + cleaned.count("T")
        gc_content = (gc_count / len(cleaned)) * 100.0
        tm = 2 * at_count + 4 * gc_count if len(cleaned) < 14 else 64.9 + 41 * (gc_count - 16.4) / len(cleaned)

        # Top k-mers present in this sequence by TF-IDF weight
        feature_names = np.array(self.dna_vectorizer.get_feature_names_out())
        row = vec.toarray()[0]
        top_idx = np.argsort(row)[::-1][:8]
        top_kmers = [
            {"kmer": str(feature_names[i]), "weight": round(float(row[i]), 4)}
            for i in top_idx
            if row[i] > 0
        ]

        return {
            "sequence": cleaned,
            "length": len(cleaned),
            "gc_content": round(gc_content, 2),
            "melting_temperature": round(float(tm), 2),
            "predicted_class": str(classes[best_idx]),
            "confidence": round(float(probs[best_idx]), 4),
            "probabilities": {str(c): round(float(p), 4) for c, p in zip(classes, probs)},
            "top_kmers": top_kmers,
            "model": self.dna_meta.get("best_model", "k-mer Classifier"),
        }

    def log_static_sample(self, landmarks: List[List[float]], label: str) -> Dict[str, Any]:
        return self.log_static_samples_batch([landmarks], label)

    def log_static_samples_batch(
        self, landmarks_list: List[List[List[float]]], label: str
    ) -> Dict[str, Any]:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        csv_path = DATA_DIR / "static_gestures.csv"
        header = get_static_feature_names() + ["label", "source"]
        file_exists = csv_path.exists()

        saved = 0
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(header)
            for lm in landmarks_list:
                try:
                    feats = extract_static_features(lm).tolist()
                    writer.writerow(feats + [label, "webcam_user"])
                    saved += 1
                except Exception:
                    continue

        return {"saved": True, "count": saved, "label": label, "source": "webcam_user"}

    def get_sample_stats(self) -> Dict[str, Any]:
        csv_path = DATA_DIR / "static_gestures.csv"
        if not csv_path.exists():
            return {"total": 0, "by_class": {}, "by_source": {}}
        import pandas as pd

        df = pd.read_csv(csv_path)
        by_source = df["source"].value_counts().to_dict() if "source" in df.columns else {"baseline": int(len(df))}
        by_class = {}
        for lbl, grp in df.groupby("label"):
            src_counts = grp["source"].value_counts().to_dict() if "source" in grp.columns else {"baseline": int(len(grp))}
            by_class[str(lbl)] = {
                "total": int(len(grp)),
                "baseline": int(src_counts.get("baseline", 0)),
                "webcam_user": int(src_counts.get("webcam_user", 0)),
            }
        return {"total": int(len(df)), "by_source": by_source, "by_class": by_class}

    def get_all_metrics(self) -> Dict[str, Any]:
        return {
            "static": self.static_meta or None,
            "dynamic": self.dynamic_meta or None,
            "dna": self.dna_meta or None,
        }

