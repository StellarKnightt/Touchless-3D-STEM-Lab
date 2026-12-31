# Touchless 3D STEM Lab

A **unified gesture-controlled 3D STEM learning platform** combining real-time MediaPipe hand tracking, custom-trained ML/DL gesture classifiers, a bioinformatics k-mer DNA classifier, and a local RAG AI assistant with natural-language 3D scene control.

---

## Why This Project Exists
Instead of touching a keyboard or mouse, users explore interactive 3D STEM models hands-free — ideal for:
- **Classroom Presentations**: Manipulate 3D geometry solids and DNA double helices while standing away from the laptop.
- **Sterile / Wet-Lab Environments**: Touchless control when gloves or sterile protocols prevent peripheral use.
- **Accessible Interactive Kiosks**: Dual-mode interaction via hand gestures **or** natural-language chat commands.

## Unified 6-Gesture Grammar (Identical Across All Modules)
| Gesture | Action |
| :--- | :--- |
| `point` | Rotate 3D model |
| `pinch` | Zoom / Scale |
| `open_hand` | Pan / Move |
| `peace` | Reset View |
| `fist` | Pause / Lock transform |
| `thumbs_up` | Next 3D Shape / Generate New DNA |

---

## AIML Architecture
1. **Static Hand Gesture ML (`ml/static_gesture/`)**
   - 83 engineered invariant features (wrist-centered, palm-scale-normalized 21×3 landmarks + extension ratios + inter-finger distances + pinch distance + bend angles).
   - Trains & compares **Random Forest**, **SVM (RBF)**, **XGBoost**, and **PyTorch MLP**.
   - Live browser webcam collector (`AIML Evaluation Lab` tab) appends real user samples (`source="webcam_user"`) to `ml/data/static_gestures.csv` and retrains live via `POST /api/ml/retrain`.

2. **Dynamic Motion Gesture Deep Learning (`ml/dynamic_gesture/`)**
   - 30-frame rolling motion windows `(30, 66)` across 7 classes (`idle`, `swipe_left`, `swipe_right`, `rotate_cw`, `rotate_ccw`, `zoom_in`, `zoom_out`).
   - Compares **PyTorch BiGRU** vs **1D-CNN**.
   - **EMA + 1D Kalman smoothing** (`ml/smoothing.py`) with a live toggle and jitter reduction readout (`σ raw` vs `σ smooth`).

3. **DNA Bioinformatics k-mer Classifier (`ml/dna_classifier/`)**
   - TF-IDF **3-mer & 4-mer** features over noisy, overlapping sequences (4 classes: `gc_rich_regulatory`, `at_rich_intergenic`, `repeat_low_complexity`, `balanced_coding`).
   - Realistic differentiated results comparing **Multinomial Naive Bayes**, **Random Forest**, and **Logistic Regression** (best).

4. **RAG AI Assistant + NL → 3D/DNA Scene Control (`project/chatbot_server.py`, `project/rag/`)**
   - Local TF-IDF cosine-similarity retriever over domain markdown docs with **source citations**.
   - Multi-turn session conversation memory (`/reset`).
   - Deterministic NL command routing (*"switch to a torus"*, *"generate a 30 bp DNA sequence"*, *"analyze DNA sequence ..."*) with graceful offline RAG-only fallback.

---

## Quick Start (One Command)
```powershell
.\start_all.ps1
```
Then open **`http://localhost:5173/`** in your browser.

To retrain all ML/DL pipelines from scratch:
```powershell
python ml/train_all.py
```

### Services
| Service | URL |
| :--- | :--- |
| React Dashboard (`Live Workspace`, `RAG Chat`, `AIML Lab`) | `http://localhost:5173/` |
| RAG AI Assistant API | `http://127.0.0.1:5001/` |
| 3D Geometry Explorer | `http://127.0.0.1:5500/` |
| DNA Explorer + Unified ML Inference API | `http://localhost:8000/` (`/api/docs`) |

