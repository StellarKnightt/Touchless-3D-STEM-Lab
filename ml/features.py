"""Shared feature engineering for MediaPipe 21-point hand landmarks."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGER_CHAINS = [
    (THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP),
    (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
]

FINGERTIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]


def normalize_landmarks(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    """Center landmarks on the wrist and scale by palm size.

    Returns shape (21, 3) float32 array.
    """
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape == (63,):
        pts = pts.reshape(21, 3)
    if pts.shape != (21, 3):
        raise ValueError(f"Expected 21x3 landmarks, got shape {pts.shape}")

    wrist = pts[WRIST]
    centered = pts - wrist

    # Use distance from wrist to middle MCP as stable palm scale
    scale = float(np.linalg.norm(centered[MIDDLE_MCP]))
    if scale < 1e-6:
        scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale < 1e-6:
        scale = 1.0

    return centered / scale


def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.arccos(cos_theta) / np.pi)  # normalized [0, 1]


def extract_static_features(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    """Extract 83 invariant features from a single 21x3 hand pose.

    - 63 normalized (x, y, z) coordinates
    - 5 fingertip-to-wrist distances (extension ratios)
    - 5 fingertip-to-middle-MCP distances
    - 4 adjacent fingertip distances
    - 1 thumb-to-index pinch distance
    - 5 finger bend angles (at PIP/IP joints)
    """
    norm = normalize_landmarks(landmarks)
    flat_coords = norm.reshape(-1)  # 63

    # Extension ratios: distance from wrist to fingertip
    tip_to_wrist = np.array(
        [np.linalg.norm(norm[tip]) for tip in FINGERTIPS], dtype=np.float32
    )  # 5

    # Distance from fingertip to palm center (middle MCP)
    palm_center = norm[MIDDLE_MCP]
    tip_to_palm = np.array(
        [np.linalg.norm(norm[tip] - palm_center) for tip in FINGERTIPS], dtype=np.float32
    )  # 5

    # Adjacent fingertip distances
    adj_dists = np.array(
        [np.linalg.norm(norm[FINGERTIPS[i]] - norm[FINGERTIPS[i + 1]]) for i in range(4)],
        dtype=np.float32,
    )  # 4

    # Thumb-index pinch distance
    pinch_dist = np.array(
        [np.linalg.norm(norm[THUMB_TIP] - norm[INDEX_TIP])], dtype=np.float32
    )  # 1

    # Finger bend angles (normalized [0, 1]; ~1 = straight, smaller = bent)
    bend_angles = []
    for a, b, c, d in FINGER_CHAINS:
        v1 = norm[a] - norm[b]
        v2 = norm[c] - norm[b]
        angle1 = _angle_between(v1, v2)
        v3 = norm[b] - norm[c]
        v4 = norm[d] - norm[c]
        angle2 = _angle_between(v3, v4)
        bend_angles.append(0.5 * (angle1 + angle2))
    bend_angles_arr = np.array(bend_angles, dtype=np.float32)  # 5

    return np.concatenate(
        [flat_coords, tip_to_wrist, tip_to_palm, adj_dists, pinch_dist, bend_angles_arr]
    ).astype(np.float32)


def get_static_feature_names() -> List[str]:
    names: List[str] = []
    for i in range(21):
        names.extend([f"lm_{i}_x", f"lm_{i}_y", f"lm_{i}_z"])
    finger_names = ["thumb", "index", "middle", "ring", "pinky"]
    names.extend([f"{f}_tip_wrist_dist" for f in finger_names])
    names.extend([f"{f}_tip_palm_dist" for f in finger_names])
    names.extend(["adj_t_i", "adj_i_m", "adj_m_r", "adj_r_p"])
    names.append("pinch_dist")
    names.extend([f"{f}_bend_angle" for f in finger_names])
    return names


def extract_sequence_features(
    sequence: Sequence[Sequence[Sequence[float]]],
    target_len: int = 30,
) -> np.ndarray:
    """Convert a sequence of frames of 21x3 landmarks to (target_len, 66) features.

    Per frame: 63 normalized coords + 3 wrist velocity deltas (dx, dy, dz) in raw frame coords.
    Pads or resamples cleanly to target_len.
    """
    raw_frames = np.asarray(sequence, dtype=np.float32)
    if raw_frames.ndim == 2 and raw_frames.shape[1] == 63:
        raw_frames = raw_frames.reshape(-1, 21, 3)
    if raw_frames.ndim != 3 or raw_frames.shape[1:] != (21, 3):
        raise ValueError(f"Expected sequence of (T, 21, 3), got {raw_frames.shape}")

    t_in = raw_frames.shape[0]
    if t_in == 0:
        return np.zeros((target_len, 66), dtype=np.float32)

    if t_in != target_len:
        idx = np.linspace(0, t_in - 1, target_len).round().astype(int)
        raw_frames = raw_frames[idx]

    norm_frames = np.stack([normalize_landmarks(f) for f in raw_frames], axis=0)  # (T, 21, 3)
    flat_norm = norm_frames.reshape(target_len, 63)

    wrists = raw_frames[:, WRIST, :]  # (T, 3)
    vel = np.zeros_like(wrists)
    vel[1:] = wrists[1:] - wrists[:-1]

    # Scale velocity gently so it sits on a comparable scale to normalized coordinates
    return np.concatenate([flat_norm, vel * 10.0], axis=1).astype(np.float32)

