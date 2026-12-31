"""One-command runner to generate datasets, train all 3 ML/DL pipelines, and export metrics/plots."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STEPS = [
    ("Generate static gesture dataset", ROOT / "ml" / "static_gesture" / "generate_baseline_data.py"),
    ("Train static gesture models (RF/SVM/XGB/MLP)", ROOT / "ml" / "static_gesture" / "train.py"),
    ("Generate dynamic gesture dataset", ROOT / "ml" / "dynamic_gesture" / "generate_baseline_data.py"),
    ("Train dynamic sequence DL models (BiGRU/1D-CNN)", ROOT / "ml" / "dynamic_gesture" / "train.py"),
    ("Generate DNA sequence dataset", ROOT / "ml" / "dna_classifier" / "generate_data.py"),
    ("Train DNA k-mer classifiers (NB/LogReg/RF)", ROOT / "ml" / "dna_classifier" / "train.py"),
]


def main() -> None:
    for title, script in STEPS:
        print(f"\n=== {title} ===")
        proc = subprocess.run([sys.executable, str(script)], cwd=str(ROOT))
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
    print("\nAll ML/DL pipelines trained successfully!")


if __name__ == "__main__":
    main()

