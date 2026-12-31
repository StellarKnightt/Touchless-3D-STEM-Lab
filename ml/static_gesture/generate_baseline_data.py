"""Generate a realistic baseline 21-landmark static hand gesture dataset.

This lets the entire ML pipeline (feature engineering, training, comparison,
confusion matrices, live inference) run immediately out of the box.
Real webcam samples collected via the ML Lab append to the same CSV format
and can be mixed in or used to replace the baseline before retraining.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.features import extract_static_features, get_static_feature_names

GESTURE_CLASSES = ["fist", "open_hand", "pinch", "point", "peace", "thumbs_up"]

# Base MCP x positions relative to wrist (0,0,0) in palm-normalized space
FINGER_BASE_X = {
    "index": -0.30,
    "middle": 0.00,
    "ring": 0.28,
    "pinky": 0.54,
}
FINGER_LENGTHS = {
    "index": 0.90,
    "middle": 1.00,
    "ring": 0.90,
    "pinky": 0.72,
}


def _build_hand_pose(
    finger_ext: Dict[str, float],
    thumb_mode: str,
    rng: np.random.Generator,
    mirror_left_hand: bool = False,
    spread: float = 0.0,
) -> np.ndarray:
    """Synthesize a biomechanically plausible 21x3 hand pose."""
    pts = np.zeros((21, 3), dtype=np.float32)

    # Small random scale & 2D/3D pose rotation
    scale = rng.uniform(0.09, 0.16)
    cx, cy = rng.uniform(0.25, 0.75), rng.uniform(0.25, 0.75)

    # Wrist at origin
    pts[0] = [0.0, 0.0, 0.0]

    # Thumb landmarks 1..4
    if thumb_mode == "up":
        pts[1] = [-0.28, -0.18, 0.02]
        pts[2] = [-0.42, -0.45, 0.03]
        pts[3] = [-0.44, -0.78, 0.03]
        pts[4] = [-0.42, -1.12, 0.02]
    elif thumb_mode == "extended":
        pts[1] = [-0.30, -0.20, 0.02]
        pts[2] = [-0.55, -0.40, 0.03]
        pts[3] = [-0.78, -0.58, 0.03]
        pts[4] = [-0.98, -0.75, 0.02]
    elif thumb_mode == "pinch":
        pts[1] = [-0.28, -0.22, 0.02]
        pts[2] = [-0.46, -0.50, 0.04]
        pts[3] = [-0.42, -0.82, 0.05]
        pts[4] = [-0.30, -1.06, 0.03]
    else:  # tucked / folded across palm
        pts[1] = [-0.26, -0.18, 0.02]
        pts[2] = [-0.36, -0.42, 0.06]
        pts[3] = [-0.14, -0.56, 0.09]
        pts[4] = [0.08, -0.52, 0.11]

    # Four fingers (5..20)
    finger_start = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
    for fname, base_idx in finger_start.items():
        ext = float(np.clip(finger_ext[fname] + rng.normal(0.0, 0.06), 0.0, 1.0))
        bx = FINGER_BASE_X[fname] * (1.0 + spread)
        by = -1.00 if fname == "middle" else (-0.92 if fname in ("index", "ring") else -0.78)
        flen = FINGER_LENGTHS[fname]

        # MCP
        pts[base_idx] = [bx, by, 0.0]

        # Interpolate PIP, DIP, TIP between curled fist and straight extension
        splay_x = bx * 0.45 * spread
        # Straight targets
        pip_ext = np.array([bx + splay_x * 0.4, by - flen * 0.38, -0.02])
        dip_ext = np.array([bx + splay_x * 0.7, by - flen * 0.68, -0.03])
        tip_ext = np.array([bx + splay_x, by - flen * 0.96, -0.04])

        # Curled targets (folded forward toward palm)
        pip_curl = np.array([bx * 0.92, by - flen * 0.16, 0.10])
        dip_curl = np.array([bx * 0.85, by + flen * 0.12, 0.16])
        tip_curl = np.array([bx * 0.82, by + flen * 0.30, 0.08])

        pts[base_idx + 1] = ext * pip_ext + (1.0 - ext) * pip_curl
        pts[base_idx + 2] = ext * dip_ext + (1.0 - ext) * dip_curl
        pts[base_idx + 3] = ext * tip_ext + (1.0 - ext) * tip_curl

    # Special adjustment for pinch so thumb tip and index tip nearly touch
    if thumb_mode == "pinch":
        midpoint = (pts[4] + pts[8]) * 0.5
        offset = rng.normal(0.0, 0.04, size=3)
        pts[4] = midpoint + offset
        pts[8] = midpoint - offset

    # Mirror for left/right hand invariance
    if mirror_left_hand:
        pts[:, 0] = -pts[:, 0]

    # Small random 3D rotation
    yaw = rng.uniform(-0.28, 0.28)
    pitch = rng.uniform(-0.20, 0.20)
    roll = rng.uniform(-0.30, 0.30)

    rz = np.array(
        [[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]],
        dtype=np.float32,
    )
    ry = np.array(
        [[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]],
        dtype=np.float32,
    )
    rx = np.array(
        [[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]],
        dtype=np.float32,
    )
    pts = pts @ rz.T @ ry.T @ rx.T

    # Add realistic MediaPipe landmark jitter
    pts += rng.normal(0.0, 0.032, size=pts.shape).astype(np.float32)

    # Translate/scale into camera normalized [0,1] space
    pts = pts * scale
    pts[:, 0] += cx
    pts[:, 1] += cy
    return pts


def generate_dataset(samples_per_class: int = 350, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: List[List[float | str]] = []

    configs = {
        "fist": (
            {"index": 0.05, "middle": 0.05, "ring": 0.05, "pinky": 0.05},
            "tucked",
            0.0,
        ),
        "open_hand": (
            {"index": 0.96, "middle": 0.97, "ring": 0.96, "pinky": 0.95},
            "extended",
            0.35,
        ),
        "pinch": (
            {"index": 0.45, "middle": 0.85, "ring": 0.82, "pinky": 0.78},
            "pinch",
            0.12,
        ),
        "point": (
            {"index": 0.96, "middle": 0.06, "ring": 0.06, "pinky": 0.06},
            "tucked",
            0.05,
        ),
        "peace": (
            {"index": 0.96, "middle": 0.96, "ring": 0.06, "pinky": 0.06},
            "tucked",
            0.32,
        ),
        "thumbs_up": (
            {"index": 0.06, "middle": 0.06, "ring": 0.06, "pinky": 0.06},
            "up",
            0.0,
        ),
    }

    for label in GESTURE_CLASSES:
        f_ext, t_mode, spread = configs[label]
        for i in range(samples_per_class):
            mirror = bool(rng.integers(0, 2))
            spread_j = spread + rng.uniform(-0.08, 0.12)
            # Mildly rotate thumbs_up poses sideways occasionally like real users do
            pose = _build_hand_pose(f_ext, t_mode, rng, mirror_left_hand=mirror, spread=spread_j)
            feats = extract_static_features(pose)
            rows.append(feats.tolist() + [label, "baseline"])

    cols = get_static_feature_names() + ["label", "source"]
    df = pd.DataFrame(rows, columns=cols)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    out_dir = ROOT / "ml" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "static_gestures.csv"

    df = generate_dataset(samples_per_class=350, seed=42)
    df.to_csv(out_path, index=False)
    print(f"Saved static gesture dataset: {out_path} ({len(df)} samples, {df['label'].nunique()} classes)")


if __name__ == "__main__":
    main()

