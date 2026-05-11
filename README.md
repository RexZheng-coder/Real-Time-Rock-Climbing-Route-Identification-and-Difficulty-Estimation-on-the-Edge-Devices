# RCRI: Real-Time Rock Climbing Route Identification and Difficulty Estimation on Edge Devices

EECS E6792 Deep Learning on the Edge · 2026 Spring · Columbia University

**Team RCRI** — Haohui Zheng (`hz3078`) · Yijing Jia (`yj2923`)

RCRI takes a wall image or a live USB-camera feed and returns, in real time on a Jetson Nano 2 GB at 5 W:
- per-hold bounding boxes,
- the grip type of each hold (Crimp / Jug / Pinch / Pocket / Sloper / Volume),
- the colour-route every hold belongs to,
- a numeric V-grade difficulty score with a six-feature breakdown.

Three YOLOv8 detectors (hold / 5–6-class type / volume) run in parallel per frame and are reconciled by an IoU-matched cross-stage merge with NMS. A scale-invariant difficulty score (six dimensionless ratios) maps the merged detections to a V-grade.

| Metric | Value |
|---|---|
| Hold detector mAP$_{50}$ | **0.825** (YOLOv8 s, 5 341-image set) |
| 6-class merged pipeline mAP$_{50}$ | **0.71** |
| Jetson Nano live FPS — Stage 1 only | **12 fps** |
| Jetson Nano live FPS — full 6-class merged | **5 fps** |
| Power envelope | < 5 W |

---

## Submission Artifacts

| File | Location |
|---|---|
| Final report (PDF + LaTeX source) | submitted to Courseworks |
| Slide deck (final presentation) | [Google Slides](https://docs.google.com/presentation/d/1Ae_dAR2c1O4BLgVYorfgZia2ZfCD8xdA/edit?usp=sharing&ouid=112903415367030104619&rtpof=true&sd=true) — requires a Columbia LionMail account |
| Demo video (31 s) | submitted to Courseworks |
| Trained weights (`.pt`, `.onnx`, TensorRT `.engine`) | `weights/` |

Model weights too large for GitHub (>50 MB) are mirrored on Columbia LionDrive — see `weights/README.md` for the link.

---

## Repository Layout

```
e6792-2026Spring-FinalProject-RCRI-hz3078-yj2923/
├── README.md                        # this file
├── requirements.txt                 # Python dependencies
├── report/
│   └── figures/                    # figures used by the report (report itself on Courseworks)
├── docs/                            # design docs, business plan, dataset analysis
├── notebooks/
│   └── rcri_realtime_inference.ipynb   # ★ main notebook — reproduces all results
├── scripts/                         # production Python modules (see below)
├── jetson_webui/                    # Flask browser UI for live deployment
├── app.py                           # Streamlit dev dashboard (4 tabs)
├── weights/                         # PyTorch + ONNX + TensorRT engines
├── outputs/                         # demo video, sample inference outputs
├── datasets/                        # data symlinks; see "Datasets" below
└── config/                          # data_*.yaml + colors.yaml + recognition params
```

### Main Jupyter Notebook

**`notebooks/rcri_realtime_inference.ipynb`** — runs end-to-end inside the Jetson Docker container. Eight cells walk through:

1. Auto-detect project root, list available Jetson weights.
2. Build a single-stage hold-detector inference engine (with fallback chain).
3. Single-image sanity check.
4. Real-time USB-camera loop, Stage 1 only (writes `outputs/camera_output.mp4`).
5. Output viewer / CLI alternatives / system info.
6. Same single-image check on the 6-class merged pipeline.
7. Real-time 6-class merged camera loop (`outputs/camera_output_class6.mp4`).
8. Cleanup and process teardown.

---

## Key Python Modules

| File | LOC | Responsibility |
|---|---:|---|
| `scripts/jetson_inference_lite.py` | 796 | Three-stage merge engine, TRT/ORT backends, IoU-match (Algorithm 1) |
| `scripts/beta_recommender.py` | 828 | A\* over hold graph, climbing-sequence beta + animation |
| `scripts/difficulty_estimator.py` | 463 | Six sub-scores → V-grade (with scale-invariant ratios) |
| `scripts/realtime_inference.py` | 463 | Camera / video / image-dir runners, FPS deque |
| `scripts/route_visualizer.py` | 424 | Route arrows, per-route cards, BGR colour assignment |
| `scripts/color_recognizer.py` | 395 | HSV bucketing, foreground masking, ellipse / centre crop |
| `scripts/route_aggregator.py` | 383 | Same-colour grouping, vertical-continuity clustering |
| `scripts/pipeline.py` | 256 | End-to-end orchestrator used by every front-end |
| `scripts/train_*.py` | 154 | Ultralytics wrappers for Stage 1 / 2 / 3 |
| `jetson_webui/app.py` | 1 153 | Flask routes, merged-engine dispatcher, model registry |
| `app.py` (Streamlit dev UI) | 1 061 | 4-tab dashboard + Pose & Beta tab |

Total Python: **~9 800 LOC** (excluding tests).

---

## Datasets

| Stage | Images | Source / Classes |
|---|---:|---|
| Stage 1 (Hold) | 5 341 | CHV ∪ CHD; single class `Hold` |
| Stage 2 (5-class) | 1 040 | CHD; Crimp, Jug, Pinch, Pocket, Sloper |
| Stage 2 (6-class) | 2 182 | CHV ∪ CHD; 5-class + Volume |
| Stage 3 (Volume) | 2 182 | CHV; single class `Volume` |

- **CHV** — *Climbing Holds and Volumes Computer Vision Dataset* (Roboflow Universe, 373 MB, 1 717 images) — <https://universe.roboflow.com/blackcreed-xpgxh/climbing-holds-and-volumes>
- **CHD** — *Climbing Hold Detection Dataset* (Roboflow Universe, 44 MB, 436 images) — <https://universe.roboflow.com/climbing-wall/climbingholddetection>

Both datasets are downloaded into `datasets/` via the helper scripts in `scripts/data/`; the YAML configs that point at the merged splits are in `config/data_*.yaml`.

---

## How to Run

### 1. Install dependencies

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

A working CUDA / MPS / CPU PyTorch install plus Ultralytics 8.4.x is the only hard requirement for inference. Jetson deployment uses the official L4T-ML container (`nvcr.io/nvidia/l4t-ml:r32.7.1-py3`).

### 2. Reproduce all paper results (notebook)

```bash
jupyter lab notebooks/rcri_realtime_inference.ipynb
```

Run cells 1–8 top-to-bottom. Cell 3 produces a single-image overlay, cell 4 starts the live camera loop.

### 3. Streamlit dev dashboard (local laptop)

```bash
streamlit run app.py
```

Four tabs expose every intermediate output of the pipeline (Hold Detection → Hold Classification → Colour & Routes → Difficulty Analysis) plus an optional Pose & Beta tab on uploaded videos.

### 4. Jetson browser WebUI (edge deployment)

```bash
cd jetson_webui
python app.py            # starts Flask on port 5000
```

Endpoints:
- `GET /` — image-upload analysis form.
- `GET /realtime/feed` — MJPEG stream from `/dev/video0`.
- `POST /realtime/stop` — release the V4L2 device.

### 5. Re-train (optional)

```bash
python scripts/train_stage1.py    # hold detector, YOLOv8 s, 100 epochs
python scripts/train_stage2.py    # 5- or 6-class classifier, YOLOv8 n
python scripts/train_stage3.py    # volume detector
```

Hyperparameters live in `config/data_*.yaml` (data) and inside each `train_*.py` (model + augmentation). Defaults reproduce the numbers in Table II of the report.

### 6. Export ONNX / TensorRT engines

```bash
yolo export model=weights/hold_s_416.pt format=onnx imgsz=416 opset=12 simplify=True
# Then on the Jetson:
/usr/src/tensorrt/bin/trtexec --onnx=hold_s_416.onnx --fp16 --saveEngine=hold_s_416.engine
```

---

## Branches

| Branch | Purpose |
|---|---|
| `main` | Final submission code. **Grade from here.** |
| `feature/beta-pipeline` | A\* climbing-sequence recommender (Sec. V.E of the report) |
| `feature/pose-estimation` | YOLOv8 pose work for the future beta-vs-hold matching extension |
| `rex-gesture` | Haohui's gesture-based UI experiments |
| `rex-v1` | Earliest two-stage prototype (kept for reference) |

---

## References

- Final report (PDF + LaTeX) — submitted to Courseworks
- Final slide deck — [Google Slides](https://docs.google.com/presentation/d/1Ae_dAR2c1O4BLgVYorfgZia2ZfCD8xdA/edit?usp=sharing&ouid=112903415367030104619&rtpof=true&sd=true) (requires a Columbia LionMail account)
- YOLOv8 — Ultralytics, 2023, <https://github.com/ultralytics/ultralytics>
- ClimbingCrux (closest prior work) — <https://github.com/MysticDoll/climbingcrux_model>
- "AI-Driven Route Mapping for Indoor Climbing" — IEEE Xplore 11404880
- UCSD "Computer Vision Based Indoor Rock Climbing Analysis" — <https://kastner.ucsd.edu/ryan/wp-content/uploads/sites/5/2022/06/admin/rock-climbing-coach.pdf>

---

## Author Contributions

| Author | Share | Specific contributions |
|---|---:|---|
| **Yijing Jia** (`yj2923`) | 50 % | Stage 1 / 2 / 3 training; ONNX export and TensorRT FP16 conversion; Jetson deployment (`jetson_inference_lite.py`, `jetson_webui/app.py`); IoU-matched cross-stage merge engine; difficulty estimator v2; real-time benchmarking and demo video; Streamlit dashboard; report sections I, III, IV, VI, VII. |
| **Haohui Zheng** (`hz3078`) | 50 % | Dataset acquisition, merging, label-space unification (CHV ∪ CHD); HSV colour recogniser; route aggregator and visualiser; Volume detector training and size-filter calibration; Docker image and JetPack 4.6 compatibility; report sections II, V, VIII, IX. |

Both authors satisfy the ≥ 5-commit minimum and contributed to all four project components (reading, understanding, coding, experimentation, report).
