"""Generate baseline 30-frame dynamic gesture landmark sequences."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.features import extract_sequence_features
from ml.static_gesture.generate_baseline_data import _build_hand_pose

DYNAMIC_CLASSES = [
    "idle",
    "swipe_left",
    "swipe_right",
    "rotate_cw",
    "rotate_ccw",
    "zoom_in",
    "zoom_out",
]
SEQ_LEN = 30


def _generate_motion_sequence(label: str, rng: np.random.Generator) -> np.ndarray:
    """Return raw sequence of shape (SEQ_LEN, 21, 3)."""
    if label in ("zoom_in", "zoom_out"):
        base_pose = _build_hand_pose(
            {"index": 0.45, "middle": 0.85, "ring": 0.82, "pinky": 0.78},
            "pinch",
            rng,
        )
    elif label in ("swipe_left", "swipe_right"):
        base_pose = _build_hand_pose(
            {"index": 0.96, "middle": 0.96, "ring": 0.96, "pinky": 0.95},
            "extended",
            rng,
        )
    elif label in ("rotate_cw", "rotate_ccw"):
        base_pose = _build_hand_pose(
            {"index": 0.96, "middle": 0.06, "ring": 0.06, "pinky": 0.06},
            "tucked",
            rng,
        )
    else:
        base_pose = _build_hand_pose(
            {"index": 0.90, "middle": 0.90, "ring": 0.85, "pinky": 0.82},
            "extended",
            rng,
        )

    wrist = base_pose[0].copy()
    local = base_pose - wrist

    t = np.linspace(0.0, 1.0, SEQ_LEN, dtype=np.float32)
    frames = np.zeros((SEQ_LEN, 21, 3), dtype=np.float32)

    speed = rng.uniform(0.18, 0.34)
    radius = rng.uniform(0.09, 0.17)
    start_x = rng.uniform(0.32, 0.68)
    start_y = rng.uniform(0.35, 0.65)
    phase = rng.uniform(0, 2 * np.pi)

    for i, ti in enumerate(t):
        dx, dy, dz = 0.0, 0.0, 0.0
        scale_t = 1.0
        if label == "swipe_left":
            dx = (0.5 - ti) * speed
            dy = 0.01 * np.sin(ti * np.pi)
        elif label == "swipe_right":
            dx = (ti - 0.5) * speed
            dy = 0.01 * np.sin(ti * np.pi)
        elif label == "rotate_cw":
            ang = phase + ti * 2.0 * np.pi
            dx = radius * np.cos(ang)
            dy = radius * np.sin(ang)
        elif label == "rotate_ccw":
            ang = phase - ti * 2.0 * np.pi
            dx = radius * np.cos(ang)
            dy = radius * np.sin(ang)
        elif label == "zoom_in":
            dz = -0.18 * ti
            scale_t = 0.78 + 0.52 * ti
        elif label == "zoom_out":
            dz = 0.18 * ti
            scale_t = 1.30 - 0.52 * ti
        else:  # idle
            dx = 0.008 * np.sin(ti * 4.0)
            dy = 0.008 * np.cos(ti * 3.0)

        jitter = rng.normal(0.0, 0.0035, size=(21, 3)).astype(np.float32)
        frames[i] = local * scale_t + np.array([start_x + dx, start_y + dy, dz], dtype=np.float32) + jitter

    return frames


def generate_dataset(samples_per_class: int = 160, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    for idx, label in enumerate(DYNAMIC_CLASSES):
        for _ in range(samples_per_class):
            raw_seq = _generate_motion_sequence(label, rng)
            feats = extract_sequence_features(raw_seq, target_len=SEQ_LEN)
            X_list.append(feats)
            y_list.append(idx)

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def main() -> None:
    out_dir = ROOT / "ml" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dynamic_gestures.npz"
    X, y = generate_dataset(samples_per_class=160, seed=42)
    np.savez_compressed(out_path, X=X, y=y, classes=np.array(DYNAMIC_CLASSES))
    print(f"Saved dynamic gesture dataset: {out_path} (X={X.shape}, classes={len(DYNAMIC_CLASSES)})")


if __name__ == "__main__":
    main()

