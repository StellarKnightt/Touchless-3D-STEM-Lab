"""Signal smoothing utilities for jitter-free 3D gesture control."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


class EMASmoother:
    """Exponential Moving Average smoother for 1D/ND arrays or scalars."""

    def __init__(self, alpha: float = 0.35):
        self.alpha = float(np.clip(alpha, 0.05, 1.0))
        self.state: Optional[np.ndarray] = None

    def update(self, value: np.ndarray | List[float] | float) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float32)
        if self.state is None or self.state.shape != arr.shape:
            self.state = arr.copy()
        else:
            self.state = self.alpha * arr + (1.0 - self.alpha) * self.state
        return self.state.copy()

    def reset(self) -> None:
        self.state = None


class ScalarKalmanFilter:
    """Lightweight 1D Kalman filter for smooth zoom/rotation values."""

    def __init__(self, process_var: float = 1e-3, measurement_var: float = 2e-2):
        self.q = float(process_var)
        self.r = float(measurement_var)
        self.x: Optional[float] = None
        self.p: float = 1.0

    def update(self, measurement: float) -> float:
        z = float(measurement)
        if self.x is None:
            self.x = z
            self.p = 1.0
            return self.x
        # Predict
        self.p += self.q
        # Update
        k = self.p / (self.p + self.r)
        self.x = self.x + k * (z - self.x)
        self.p = (1.0 - k) * self.p
        return self.x

    def reset(self) -> None:
        self.x = None
        self.p = 1.0


class GestureSmootherRegistry:
    """Per-client smoother keeping landmarks and scalar controls jitter-free."""

    def __init__(self) -> None:
        self._landmark_smoothers: Dict[str, EMASmoother] = {}
        self._zoom_filters: Dict[str, ScalarKalmanFilter] = {}
        self._rot_filters: Dict[str, Tuple[ScalarKalmanFilter, ScalarKalmanFilter]] = {}

    def smooth_landmarks(self, session_id: str, landmarks: List[List[float]]) -> List[List[float]]:
        if session_id not in self._landmark_smoothers:
            self._landmark_smoothers[session_id] = EMASmoother(alpha=0.45)
        return self._landmark_smoothers[session_id].update(landmarks).tolist()

    def smooth_zoom(self, session_id: str, value: float) -> float:
        if session_id not in self._zoom_filters:
            self._zoom_filters[session_id] = ScalarKalmanFilter(process_var=2e-3, measurement_var=3e-2)
        return float(self._zoom_filters[session_id].update(value))

    def smooth_rotation(self, session_id: str, rx: float, ry: float) -> Tuple[float, float]:
        if session_id not in self._rot_filters:
            self._rot_filters[session_id] = (
                ScalarKalmanFilter(process_var=5e-3, measurement_var=4e-2),
                ScalarKalmanFilter(process_var=5e-3, measurement_var=4e-2),
            )
        fx, fy = self._rot_filters[session_id]
        return float(fx.update(rx)), float(fy.update(ry))

