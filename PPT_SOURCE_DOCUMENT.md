# Touchless 3D STEM Lab — Project Documentation & PPT Content Source

> **Purpose of this document:** Complete, structured, slide-ready content containing Introduction, Problem Statement, Objectives, Real-World Motivation, System Architecture, Methodology, Datasets, Exact Model Evaluation Metrics, Key Features, Live Demo Flow, Challenges, Future Scope, and Conclusion. Designed to be uploaded directly to Claude to generate a polished academic/technical PowerPoint presentation (PPTX).

---

## Suggested Slide Deck Outline (14–16 Slides)

1. **Title Slide**
2. **Introduction**
3. **Problem Statement & Why Existing Approaches Fall Short**
4. **Objectives**
5. **Real-World Applications & Why Touchless Control**
6. **System Architecture Overview**
7. **Unified 6-Gesture Grammar & Live Workspace**
8. **Methodology — End-to-End Pipeline**
9. **Module 1: Static Hand Gesture ML (Feature Engineering + Dataset + Results)**
10. **Module 2: Dynamic Motion Gesture Deep Learning (BiGRU vs 1D-CNN + Smoothing)**
11. **Module 3: DNA Bioinformatics k-mer ML Classifier**
12. **Module 4: RAG AI Assistant + Natural-Language 3D/DNA Control**
13. **Live Retraining & Human-in-the-Loop Evaluation Lab**
14. **Comparative Results Summary & Evaluation Visualizations**
15. **Challenges, Limitations & Future Scope**
16. **Conclusion & References / Tech Stack**

---

## 1. Title Slide Details
- **Title:** Touchless 3D STEM Lab
- **Subtitle:** Gesture-Controlled 3D Visualization, Deep Sequence Modeling, DNA k-mer Bioinformatics & RAG-Powered Natural-Language Control
- **Domain:** Artificial Intelligence & Machine Learning (AIML) / Computer Vision / NLP / Interactive 3D Web Systems
- **Tech Stack Badges:** Python • PyTorch • Scikit-Learn • XGBoost • MediaPipe Hands • Three.js • FastAPI • Flask • React + TypeScript • Tailwind CSS • Gemini API + Local TF-IDF RAG

---

## 2. Introduction
The **Touchless 3D STEM Lab** is an end-to-end, AI-powered interactive learning platform that unifies **computer vision**, **supervised machine learning**, **temporal deep learning**, **bioinformatics sequence classification**, and **Retrieval-Augmented Generation (RAG)** inside a single browser-based workspace.

Instead of relying on traditional mouse/keyboard input or hardcoded gesture rules, users interact with pluggable 3D STEM learning modules — **3D Geometry Explorer** (6 solids) and **DNA Double-Helix Explorer** — using either:
1. **Real-time hand gestures** captured via a standard webcam and classified by custom-trained ML/DL models, or
2. **Natural-language commands and questions** handled by a RAG-powered AI assistant with multi-turn memory.

All models are trained, benchmarked, evaluated with standard ML metrics (Accuracy, Macro Precision, Macro Recall, Macro F1, Confusion Matrix, Training Time, Inference Latency), and served live via REST/WebSocket APIs.

---

## 3. Problem Statement
Conventional 3D educational and scientific visualization tools suffer from four key limitations:
1. **Peripheral Dependency:** Mice and keyboards are inconvenient in classrooms (where presenters move away from the laptop), unhygienic or impractical in sterile/wet-lab environments, and limiting for touchless kiosks/accessibility.
2. **Rule-Based Brittle Gesture Systems:** Most student/prototype gesture apps rely on hardcoded `if/else` heuristics on raw landmark coordinates (e.g., fixed pixel thresholds), which break across different users, camera distances, and hand sizes.
3. **Lack of End-to-End AIML Rigor:** Many "AI" prototypes only wrap an external LLM API or pretrained detector without custom feature engineering, model comparison, quantitative evaluation, or retraining loops.
4. **Fragmented User Experience:** Separate visualization tools often lack shared interaction grammars, noise smoothing, domain-grounded tutoring, or direct natural-language scene control.

**Problem Statement Summary:**
> *To design, train, evaluate, and deploy a unified, touchless, AI-driven 3D STEM visualization platform that replaces brittle rule-based gesture detection with invariant ML/DL models, incorporates bioinformatics sequence classification, and provides grounded RAG-based natural-language control and tutoring — all with real-time human-in-the-loop retraining.*

---

## 4. Objectives
1. **Invariant Hand Gesture Recognition (Static ML):** Engineer scale- and translation-invariant geometric features from 21 3D hand landmarks and train/compare **Random Forest, SVM (RBF), XGBoost, and a PyTorch MLP**.
2. **Temporal Motion Recognition (Dynamic DL):** Capture rolling 30-frame hand landmark sequences and compare **PyTorch BiGRU** vs **1D-CNN** to recognize continuous motion gestures (`swipe_left`, `swipe_right`, `rotate_cw`, `rotate_ccw`, `zoom_in`, `zoom_out`, `idle`).
3. **Signal Smoothing:** Apply **Exponential Moving Average (EMA)** and **1D Kalman Filters** to eliminate landmark jitter in 3D rotation and zoom.
4. **Bioinformatics ML Module:** Build a **TF-IDF k-mer (k = 3, 4)** DNA sequence classifier comparing **Multinomial Naive Bayes, Logistic Regression, and Random Forest** on noisy, overlapping sequences.
5. **RAG AI Assistant & Scene Control:** Replace stateless LLM prompting with a **local TF-IDF cosine-similarity RAG retriever** (with source citations and offline fallback), multi-turn conversation memory, and **natural-language → 3D/DNA command routing**.
6. **Human-in-the-Loop Retraining:** Provide an in-browser webcam data collector and one-click retraining pipeline to record real user hand samples and update live models immediately.
7. **Unified UX:** Standardize a single 6-gesture grammar across all 3D modules inside a split-screen React dashboard (**Touchless 3D STEM Lab**).

---

## 5. Why Touchless Control? (Real-World Applications)
- **Classroom & Lecture Presentations:** Instructors rotate, zoom, and switch 3D solids or DNA helices from across the room without returning to a laptop.
- **Sterile / Wet-Lab & Healthcare Environments:** Hands-free model inspection when gloves or sterile protocols prevent touching keyboards/screens.
- **Accessible Interactive Kiosks & Museums:** Dual-mode control combining hand gestures with natural-language chat commands.
- **Bioinformatics Education:** Real-time visualization paired with instant k-mer ML classification and GC-content/melting-temperature ($T_m$) analysis.

---

## 6. System Architecture (4-Service Modular Architecture)

| Service | Port | Tech Stack | Role |
| :--- | :--- | :--- | :--- |
| **React Dashboard (Main UI)** | `5173` | Vite, React 18, TypeScript, Tailwind CSS | Unified portal with 4 tabs: *Overview*, *Live Workspace* (split-screen 3D + Chat), *RAG AI Assistant*, and *AIML Evaluation Lab* |
| **RAG AI Assistant Server** | `5001` | Flask, Scikit-Learn TF-IDF, Gemini `gemini-3.5-flash-lite` | Local RAG retrieval with source citations, session memory, NL → 3D/DNA intent router, offline fallback |
| **3D Geometry Explorer** | `5500` | Flask, Three.js, MediaPipe Hands (browser) | Interactive 3D solids (cube, sphere, cylinder, cone, pyramid, torus), formulas, live ML gesture HUD, NL command listener |
| **DNA Explorer + ML API** | `8000` | FastAPI, WebSockets, PyTorch, Sklearn, XGBoost, Joblib | 3D double-helix explorer + unified `/api/ml/*` inference, sample logging, retraining, metrics, and plots |

**Data Flow:**
1. Browser webcam captures hand frame → **MediaPipe Hands** extracts 21 3D landmarks `(x, y, z)`.
2. Throttled landmarks (~8–10 FPS) are sent to **FastAPI `:8000/api/ml/gesture/static`** (and a 30-frame rolling buffer to `/api/ml/gesture/dynamic`).
3. Python backend applies **EMA/Kalman smoothing**, extracts **83 invariant features** (or `(30, 66)` temporal sequence), runs inference on the best trained model, and returns predicted gesture + **real probability distribution**.
4. Both 3D modules render a **Live ML Probability HUD** and execute the **unified 6-gesture grammar**.
5. Simultaneously, user chat messages hit **Flask `:5001/chat`**, which retrieves top-k RAG chunks, dispatches structured NL commands directly to `:5500/api/command` or `:8000/api/command`, and returns a grounded response with source citations.

---

## 7. Unified 6-Gesture Grammar (Consistent Across All Modules)

| Gesture | Icon | 3D Geometry Explorer Action | DNA Double-Helix Explorer Action |
| :--- | :--- | :--- | :--- |
| `point` | 👆 | Rotate 3D solid | Rotate DNA double helix |
| `pinch` | 👌 | Scale / Zoom | Zoom in / out |
| `open_hand` | ✋ | Pan / Move | Pan / Move |
| `peace` | ✌️ | Reset camera & transform | Reset camera & transform |
| `fist` | ✊ | Pause / Lock transform | Pause / Lock transform |
| `thumbs_up` | 👍 | Switch to next 3D shape | Generate new DNA sequence |

---

## 8. Methodology

### Step 1 — Data Acquisition & Generation
- **Static Gesture Dataset (`ml/data/static_gestures.csv`):**
  - Total: **3,480 labeled samples** across 6 classes (`fist`, `open_hand`, `peace`, `pinch`, `point`, `thumbs_up`).
  - **Hybrid Dataset:** **2,100 baseline biomechanical samples** (`source="baseline"`) + **1,380 real webcam user-recorded samples** (`source="webcam_user"`) captured directly via the in-browser MediaPipe collector.
  - Stratified train/test split: **2,714 train / 766 test (78% / 22%)**.
- **Dynamic Motion Sequence Dataset (`ml/data/dynamic_gestures.npz`):**
  - Total: **1,120 temporal sequences** of shape **`(30, 66)`** across 7 classes (`idle`, `swipe_left`, `swipe_right`, `rotate_cw`, `rotate_ccw`, `zoom_in`, `zoom_out`).
  - Stratified train/test split: **873 train / 247 test (78% / 22%)**.
- **DNA Sequence Dataset (`ml/data/dna_sequences.csv`):**
  - Total: **1,600 noisy, variable-length (32–72 bp) DNA sequences** with overlapping GC ratios and base mutations across 4 biological classes (`at_rich_intergenic`, `balanced_coding`, `gc_rich_regulatory`, `repeat_low_complexity`).
  - Stratified train/test split: **1,248 train / 352 test (78% / 22%)**.

### Step 2 — Feature Engineering
- **Static Hand Pose (83 Features per Frame):**
  1. Wrist-centered (`p_i - p_0`) and palm-scale-normalized (divided by `||p_9 - p_0||`) coordinates → **63 features** (translation & scale invariant).
  2. 5 fingertip-to-wrist extension ratios → **5 features**.
  3. 5 fingertip-to-palm-center (`p_9`) distances → **5 features**.
  4. 4 adjacent fingertip spread distances → **4 features**.
  5. 1 thumb-to-index pinch distance → **1 feature**.
  6. 5 normalized PIP/DIP finger bend angles (`arccos` normalized to `[0, 1]`) → **5 features**.
  - Feature scaling: `StandardScaler` fit on training split only (no leakage).
- **Dynamic Motion Sequence (`30 × 66` Tensor):**
  - 63 normalized landmark coordinates + 3 scaled wrist velocity deltas `(dx, dy, dz) × 10` per frame across 30 frames.
- **DNA Sequence Representation (320 Features):**
  - Overlapping **3-mer and 4-mer** substrings vectorized with **TF-IDF** (`token_pattern=\b[ATGC]{3,4}\b`, `min_df=2`, `lowercase=False`).

### Step 3 — Signal Smoothing (`ml/smoothing.py`)
- **Exponential Moving Average (EMA):** `α = 0.45` applied per-session to 21×3 landmarks.
- **1D Kalman Filter:** Applied to continuous scalar rotation (`Q = 5e-3, R = 4e-2`) and zoom (`Q = 2e-3, R = 3e-2`) outputs.
- UI exposes a live **`EMA+KF` toggle** and real-time jitter reduction readout (`σ raw` vs `σ smooth`).

### Step 4 — Model Training, Selection & Evaluation
- Automated via `python ml/train_all.py` and live `POST /api/ml/retrain`.
- Evaluated using **Accuracy**, **Macro Precision**, **Macro Recall**, **Macro F1-Score**, **Training Time (s)**, **Inference Latency (ms/sample)**, **Confusion Matrices**, and **Learning Curves**.
- Best model per task is serialized automatically (`joblib` / PyTorch `.pt`) and loaded into `MLInferenceHub`.

---

## 9. Evaluation Metric Results (Exact Live Results)

### A. Module 1 — Static Hand Gesture Classification (83 Features, 6 Classes, N = 3,480)
*Dataset Breakdown: **2,100 baseline** + **1,380 real webcam samples** | Split: 2,714 train / 766 test*

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Train Time (s) | Inference (ms/sample) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | 2.607 s | 0.0440 ms | **Selected Best** |
| **SVM (RBF)** | 100.00% | 100.00% | 100.00% | 100.00% | **0.474 s** | 0.0522 ms | Tied |
| **XGBoost** | 99.87% | 99.90% | 99.83% | 99.86% | 3.232 s | 0.0075 ms | Runner-up |
| **PyTorch MLP** | 100.00% | 100.00% | 100.00% | 100.00% | 5.443 s | **0.0014 ms** | Fastest Infer |

**Per-Class Test Report (Best Model: Random Forest, 766 test samples):**

| Gesture Class | Precision | Recall | F1-Score | Support (Test Samples) |
| :--- | :---: | :---: | :---: | :---: |
| `fist` | 1.0000 | 1.0000 | 1.0000 | 163 |
| `open_hand` | 1.0000 | 1.0000 | 1.0000 | 117 |
| `peace` | 1.0000 | 1.0000 | 1.0000 | 136 |
| `pinch` | 1.0000 | 1.0000 | 1.0000 | 123 |
| `point` | 1.0000 | 1.0000 | 1.0000 | 97 |
| `thumbs_up` | 1.0000 | 1.0000 | 1.0000 | 130 |

*Key Insight for Presentation:* Even after adding **1,380 real webcam samples** alongside baseline poses, engineered invariant features achieve near-perfect separation. Random Forest was selected for robust ensemble generalization and direct calibrated probability outputs; PyTorch MLP achieved the fastest inference (`0.0014 ms/sample`).

*(Available Charts to Embed: `ml/artifacts/static/model_comparison.png`, `ml/artifacts/static/confusion_matrix.png`, `ml/artifacts/static/mlp_learning_curve.png`)*

---

### B. Module 2 — Dynamic Motion Gesture Deep Learning (30×66 Sequences, 7 Classes, N = 1,120)
*Split: 873 train / 247 test | Optimizer: Adam (`lr=1.5e-3`, `weight_decay=1e-4`), CrossEntropyLoss, 24 epochs*

| Deep Learning Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Train Time (s) | Inference (ms/sample) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch BiGRU (2-layer)** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | 35.875 s | 0.1516 ms | **Selected Best** |
| **PyTorch 1D-CNN** | 99.60% | 99.60% | 99.59% | 99.59% | **3.979 s** | **0.0192 ms** | ~9× faster train |

*Key Insight for Presentation:* Bidirectional GRU captures forward and backward temporal motion context with global mean pooling for 100% accuracy, while the 1D-CNN trains **9× faster** (`3.98s` vs `35.88s`) and infers **~8× faster** (`0.0192 ms` vs `0.1516 ms`) with only a `0.40%` accuracy trade-off — an ideal speed-vs-accuracy comparison slide!

*(Available Charts to Embed: `ml/artifacts/dynamic/training_curve.png`, `ml/artifacts/dynamic/confusion_matrix.png`)*

---

### C. Module 3 — DNA Sequence k-mer ML Classifier (TF-IDF 3/4-mers, 4 Classes, N = 1,600)
*Noisy, variable-length (32–72 bp), overlapping GC ratios | Vocab: 320 k-mers | Split: 1,248 train / 352 test*

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Train Time (s) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **91.76%** | **91.81%** | **91.76%** | **91.78%** | 0.096 s | **Selected Best** |
| **Random Forest** | 88.92% | 89.37% | 88.92% | 89.07% | 1.855 s | Runner-up |
| **Multinomial Naive Bayes** | 84.38% | 85.85% | 84.38% | 84.25% | **0.058 s** | Fast baseline |

*Key Insight for Presentation:* Unlike trivial toy datasets, the realistic DNA benchmark includes overlapping GC distributions and mutation noise. **Logistic Regression** outperforms Naive Bayes (`+7.53% F1`) and Random Forest (`+2.71% F1`) because sparse high-dimensional TF-IDF k-mer vectors are well-suited to L2-regularized linear decision boundaries.

*(Available Chart to Embed: `ml/artifacts/dna/confusion_matrix.png`)*

---

## 10. Module 4 — RAG AI Assistant & Natural-Language Control
- **Local RAG Retriever (`project/rag/retriever.py`):**
  - Chunks 4 curated markdown knowledge-base docs (`geometry_3d.md`, `gesture_ml.md`, `dna_bioinformatics.md`, `rag_and_applications.md`).
  - Indexes with **TF-IDF (unigrams + bigrams)** and ranks top-3 chunks by **cosine similarity**.
  - Displays clickable **source citation chips** with similarity scores under every response.
  - Zero embedding API cost; **graceful offline fallback** returns grounded RAG content automatically if the Gemini API hits rate limits or loses internet.
- **Multi-Turn Conversation Memory:** Rolling session-scoped history (`MAX_HISTORY_TURNS = 8`) with one-click `/reset`.
- **Natural-Language → 3D/DNA Scene Control:**
  - *"Switch to a torus and double its radius"* → executes on 3D Geometry Explorer.
  - *"Reset view"* / *"Rotate faster"* / *"Stop rotation"* → executes on 3D Geometry Explorer.
  - *"Generate a 30 bp DNA sequence"* → generates & visualizes helix in DNA Explorer.
  - *"Analyze DNA sequence CGCGGCCGCGGCGCGTACGC"* → runs live k-mer ML classifier in DNA Explorer.

---

## 11. Artifact Visualization Files Available for PPT Slides
You can embed these generated PNG charts directly into your slides:
- `ml/artifacts/static/model_comparison.png` — Static Gesture Model Comparison Bar Chart
- `ml/artifacts/static/confusion_matrix.png` — Static Gesture Confusion Matrix (Random Forest)
- `ml/artifacts/static/mlp_learning_curve.png` — PyTorch MLP Loss & Accuracy Learning Curve
- `ml/artifacts/dynamic/training_curve.png` — Dynamic Gesture BiGRU vs 1D-CNN Training Curves
- `ml/artifacts/dynamic/confusion_matrix.png` — Dynamic Gesture Confusion Matrix (BiGRU)
- `ml/artifacts/dna/confusion_matrix.png` — DNA k-mer Classifier Confusion Matrix (Logistic Regression)

---

## 12. Key Highlights for Viva / Presentation
1. **Not just an API wrapper:** Includes 3 real, custom-trained ML/DL pipelines (9 total trained models compared across classical ML, boosting, MLP, BiGRU, 1D-CNN, and NLP-style k-mer TF-IDF).
2. **Real user data collected:** **1,380 real webcam samples** captured via the in-browser collector and mixed into the 3,480-sample static gesture dataset (`source="webcam_user"`).
3. **Live end-to-end inference:** Both 3D apps send real MediaPipe landmarks to the FastAPI ML backend and display live per-class probability bars.
4. **Speed vs. accuracy trade-offs quantified:** BiGRU vs 1D-CNN and Logistic Regression vs RF vs Naive Bayes show clear quantitative engineering insights.
5. **Resilient RAG AI:** Works both online (Gemini `gemini-3.5-flash-lite` + RAG) and offline (local TF-IDF RAG fallback) with source citations and live 3D command execution.

---

## 13. Challenges, Limitations & Future Scope

### Challenges & Limitations
- Extreme lighting changes or hand occlusion can degrade MediaPipe landmark quality.
- The 6 static classes were collected from a limited set of hands/environments; **cross-user generalization** requires collecting samples from diverse users.
- Dynamic gesture model currently trains on baseline motion trajectories; recording real dynamic webcam trajectories would further strengthen real-world robustness.
- Multi-service local setup (4 ports) uses HTTP polling for NL commands (1.2–1.5s interval) rather than persistent WebSockets for the 3D Geometry Explorer.

### Future Scope
- **Cross-User Benchmarking:** Collect multi-subject webcam datasets and report **k-fold / Leave-One-Subject-Out (LOSO)** validation.
- **In-Browser Dynamic Gesture Recorder:** Extend the webcam collector to record real 30-frame motion trajectories (`swipe`, `rotate`, `zoom`).
- **Real Genomic Benchmarks:** Evaluate the k-mer DNA pipeline on public NCBI/UCI Promoter datasets (with DNABERT / transformer embeddings).
- **Voice + AR/VR Integration:** Add Web Speech API voice commands and WebXR support for headset-based STEM labs.
- **Unified Docker Deployment:** Containerize all 4 services with `docker-compose` for one-click cloud hosting.

---

## 14. Conclusion
**Touchless 3D STEM Lab** demonstrates how modern AIML techniques — invariant feature engineering, ensemble & deep learning classifiers, temporal sequence modeling, signal smoothing, bioinformatics k-mer NLP, and RAG-powered agentic control — can transform traditional 3D educational tools into an intelligent, touchless, real-time learning platform. Every model is quantitatively benchmarked, visually inspectable, and updatable live through human-in-the-loop webcam data collection.

---

## 15. One-Command Run Reference
```powershell
# Launch all 4 services
.\start_all.ps1

# Retrain all 3 ML/DL pipelines from scratch
python ml/train_all.py
```
- **Main Dashboard:** `http://localhost:5173/` (`Overview`, `Live Workspace`, `RAG AI Assistant`, `AIML Evaluation Lab`)
- **RAG AI Server:** `http://127.0.0.1:5001/`
- **3D Geometry Explorer:** `http://127.0.0.1:5500/`
- **DNA Explorer & ML API Docs:** `http://localhost:8000/api/docs`

