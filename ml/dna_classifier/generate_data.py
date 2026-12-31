"""Generate a realistic, noisy, overlapping DNA sequence dataset for k-mer ML.

Includes variable sequence lengths, natural base mutation noise, and overlapping
GC ratios across biological classes so different classifiers (Naive Bayes,
Logistic Regression, Random Forest) exhibit realistic, distinguishable metrics.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DNA_CLASSES = [
    "gc_rich_regulatory",
    "at_rich_intergenic",
    "repeat_low_complexity",
    "balanced_coding",
]


def _mutate(seq: List[str], rng: np.random.Generator, rate: float) -> List[str]:
    bases = ["A", "T", "G", "C"]
    out = seq.copy()
    for i in range(len(out)):
        if rng.random() < rate:
            out[i] = str(rng.choice(bases))
    return out


def _make_sequence(label: str, rng: np.random.Generator) -> str:
    length = int(rng.integers(32, 72))

    if label == "gc_rich_regulatory":
        # Overlapping GC probability (not artificially extreme)
        gc_p = float(rng.uniform(0.54, 0.72))
        at_p = 1.0 - gc_p
        probs = [at_p / 2, at_p / 2, gc_p / 2, gc_p / 2]
        seq = list(rng.choice(["A", "T", "G", "C"], size=length, p=probs))
        # Sprinkle occasional regulatory motif
        for motif in ("CGCG", "GGCG", "CCGG", "CG"):
            if rng.random() < 0.45 and length > len(motif):
                pos = int(rng.integers(0, length - len(motif)))
                seq[pos : pos + len(motif)] = list(motif)
        seq = _mutate(seq, rng, rate=float(rng.uniform(0.05, 0.14)))
        return "".join(seq)

    if label == "at_rich_intergenic":
        at_p = float(rng.uniform(0.54, 0.72))
        gc_p = 1.0 - at_p
        probs = [at_p / 2, at_p / 2, gc_p / 2, gc_p / 2]
        seq = list(rng.choice(["A", "T", "G", "C"], size=length, p=probs))
        if rng.random() < 0.45 and length > 6:
            pos = int(rng.integers(0, length - 6))
            seq[pos : pos + 6] = list("TATAAA")
        seq = _mutate(seq, rng, rate=float(rng.uniform(0.05, 0.14)))
        return "".join(seq)

    if label == "repeat_low_complexity":
        unit = str(rng.choice(["AT", "TA", "CG", "GC", "AAG", "CAG", "GGA", "AA", "TT", "CGG"]))
        reps = (length // len(unit)) + 1
        seq = list((unit * reps)[:length])
        # Realistic sequencing/evolutionary mutation noise so repeats aren't trivial
        seq = _mutate(seq, rng, rate=float(rng.uniform(0.14, 0.34)))
        return "".join(seq)

    # balanced_coding — overlapping GC with both regulatory and intergenic tails
    gc_p = float(rng.uniform(0.38, 0.62))
    at_p = 1.0 - gc_p
    probs = [at_p / 2, at_p / 2, gc_p / 2, gc_p / 2]
    codons = [
        "ATG", "GCT", "GCC", "GCA", "CGT", "CGC", "AAC", "GAC", "GAG",
        "GAA", "GGC", "ATC", "CTG", "CTC", "AAA", "AAG", "TTC", "CCA",
        "ACC", "ACG", "GTG", "GTC", "TAC", "TAT", "TTT", "TTA",
    ]
    n_codons = max(10, length // 3)
    seq_str = "".join(rng.choice(codons, size=n_codons).tolist())
    # Mix with background composition noise
    seq = list(seq_str[:length])
    if len(seq) < length:
        seq.extend(rng.choice(["A", "T", "G", "C"], size=length - len(seq), p=probs).tolist())
    if rng.random() < 0.40 and len(seq) >= 3:
        seq[:3] = list("ATG")
    if rng.random() < 0.35 and len(seq) >= 3:
        seq[-3:] = list(str(rng.choice(["TAA", "TAG", "TGA"])))
    seq = _mutate(seq, rng, rate=float(rng.uniform(0.08, 0.18)))
    return "".join(seq)


def generate_dataset(samples_per_class: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: List[dict] = []
    for label in DNA_CLASSES:
        for _ in range(samples_per_class):
            seq = _make_sequence(label, rng)
            gc = (seq.count("G") + seq.count("C")) / max(len(seq), 1)
            rows.append({"sequence": seq, "length": len(seq), "gc_ratio": round(gc, 4), "label": label})
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    out_dir = ROOT / "ml" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dna_sequences.csv"
    df = generate_dataset(samples_per_class=400, seed=42)
    df.to_csv(out_path, index=False)
    print(f"Saved realistic DNA dataset: {out_path} ({len(df)} sequences, {df['label'].nunique()} classes)")


if __name__ == "__main__":
    main()
