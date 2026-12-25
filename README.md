<div align="center">

# ⚡ Edge Vision

**Real-time, privacy-preserving skeleton violence detection powered by YOLOv8n-Pose, 8-D Kalman Tracking, and ST-GCN across 512 MB Cloud &amp; Multi-Threaded Browser WebAssembly.**

<p>
  <a href="https://github.com/Parth-Aish/Violence-Detection-Edge/actions/workflows/ci.yml"><img src="https://github.com/Parth-Aish/Violence-Detection-Edge/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://violence-detection-edge.onrender.com"><img src="https://img.shields.io/badge/Live_Demo-Render-22C55E?style=flat-square" alt="Live Demo" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License" /></a>
  <a href="https://nextjs.org/"><img src="https://img.shields.io/badge/Next.js_16-000000?style=flat-square&logo=nextdotjs&logoColor=white" alt="Next.js 16" /></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/ONNX_Runtime-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX Runtime" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" /></a>
</p>

<h3>
  🌐 <a href="https://violence-detection-edge.onrender.com">Launch Live Cloud &amp; WASM Demo</a> &nbsp;•&nbsp;
  📄 <a href="./paper/Edge_Vision_Paper.pdf">Read the IEEE Research Paper (PDF)</a>
</h3>

<div align="left">

| Method | Endpoint | Purpose | Security / Guardrails |
| :---: | :--- | :--- | :--- |
| `GET` | `/health` *(alias: `/api/health`)* | Readiness, model paths, ORT threads & thresholds | COOP/COEP headers for WASM `SharedArrayBuffer` |
| `GET` | `/api/samples` | Lists built-in safe & violent demo clips | Safe allowlisted IDs |
| `POST` | `/api/analyze_video` | Batch video inference (upload or sample) | Magic-byte checks, `MAX_UPLOAD_BYTES`, per-IP rate limiting, SQLite audit log |

</div>

<p>
  <code>Accuracy: 82.94%</code> &nbsp;•&nbsp;
  <code>F1 Score: 0.854</code> &nbsp;•&nbsp;
  <code>Recall: 97.33%</code> &nbsp;•&nbsp;
  <code>Precision: 76.04%</code> &nbsp;•&nbsp;
  <code>Throughput: 45.4 Processed-Frame FPS</code>
</p>

<p>
  <a href="#-architecture-overview">Architecture</a> •
  <a href="#-visual-showcase">Showcase</a> •
  <a href="#-benchmarks--deep-dives">Benchmarks</a> •
  <a href="#-benchmarks--deep-dives">Local Setup</a> •
  <a href="./paper/paper.tex">LaTeX Source</a>
</p>

</div>

---

## 🧩 Core Engineering Pillars

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>🧬 1. ST-GCN &amp; Skeletal Kinematics</h3>
      <p>
        Compresses dense <code>1920×1080×3</code> RGB frames (6.22 MB) into normalized <code>(17, 2)</code> 32-bit float topological graphs (<code>136 B</code> per actor for ST-GCN, parsed from <code>17×3</code> pose triplets)—achieving <b>&gt;99.9% per-frame, per-actor input dimensionality reduction</b> (with final classification operating over a 30-frame temporal graph tensor <code>(1, 2, 30, 17)</code>) while decoupling motion from lighting, clothing, and background clutter.
      </p>
      <ul>
        <li><b>YOLOv8n-Pose (<code>320×320</code> ONNX):</b> Letterboxed RGBA/RGB NCHW extraction with NMS (<code>0.45</code>).</li>
        <li><b>Mid-Hip &amp; Torso Scaling:</b> Preserves missing joints strictly at <code>[0.0, 0.0]</code> via explicit validity masking.</li>
        <li><b>ST-GCN Topology:</b> Symmetric normalized adjacency across <code>2→16→32→64</code> residual spatial-temporal blocks over <code>T=30</code> frames (single <code>257 KB</code> self-contained ONNX binary).</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>🎯 2. Multi-Agent Kalman Tracking</h3>
      <p>
        Physical altercations cause heavy mutual occlusion during clinches, tackles, and grappling. Naive greedy centroid trackers swap identities and corrupt pose velocity derivatives.
      </p>
      <ul>
        <li><b>8-D State Vector:</b> Tracks <code>[cx, cy, w, h, vx, vy, vw, vh]</code> per subject under a constant-velocity motion prior.</li>
        <li><b>Hungarian Bipartite Assignment:</b> Solves optimal global matching via an IoU cost matrix (<code>1 - IoU</code>).</li>
        <li><b>Occlusion Persistence:</b> Retires unmatched tracks after <code>max_age = 10</code> frames; qualitative observation during validation indicates the 8-D state vector preserves track identities through transient occlusions, reducing ID switches compared to greedy IoU matching.</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>🛡️ 3. Relational Strike Gating</h3>
      <p>
        Raw action classifiers frequently misfire on energetic solo gestures such as waving, dancing, or jumping. Deterministic geometric invariants suppress isolated false alarms before alerts latch.
      </p>
      <ul>
        <li><b>Effector-to-Target Bounds:</b> Evaluates Euclidean proximity from attacker wrists/ankles (<code>9, 10, 15, 16</code>) to opponent torso/head joints (<code>0–12</code>) and bounding boxes.</li>
        <li><b>Convergence Guardrail:</b> Attenuates triggers (<code>p → 0.25</code>) unless <code>d_strike &lt; 0.22·W</code> and inter-actor bounding boxes intersect (<code>IoU &gt; 0.0</code>).</li>
        <li><b>Context Hysteresis:</b> Optional 1 FPS MobileNetV3 scene gate elevates threshold to <code>0.85</code> in sports/gym arenas.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>⚡ 4. 512 MB Cloud vs. Multi-Core WASM Edge</h3>
      <p>
        Partitioned dual-tier deployment serving both ultra-lean cloud containers and zero-upload client browsers from one canonical set of ONNX weights.
      </p>
      <ul>
        <li><b>Cloud Mode (FastAPI / Render):</b> Excludes PyTorch (<code>HAS_TORCH=False</code>), caps ONNX threads (<code>intra_op=1</code>), enforces container magic-byte checks and IP rate limits within 512 MB RAM.</li>
        <li><b>Edge WASM Mode (Next.js 16):</b> Executes locally via <code>onnxruntime-web</code> (<code>WebGPU → WASM SIMD</code>) unlocked by server-injected <code>COOP/COEP</code> headers enabling <code>SharedArrayBuffer</code> multi-threading.</li>
      </ul>
    </td>
  </tr>
</table>

---

## 🏗️ Architecture Overview

```mermaid
flowchart LR
    IN["Video Source<br/>(Browser MP4 / Webcam / RTSP)"] --> SPLIT{"Execution Tier"}
    SPLIT -->|"Privacy: High (Client)"| WASM["Browser ONNX Runtime Web<br/>WebGPU / COOP-COEP 4T WASM"]
    SPLIT -->|"Cloud Batch API"| API["FastAPI Microservice<br/>C++ ORT (&lt;512 MB RAM)"]
    SPLIT -->|"On-Premise Native"| CLI["Python OpenCV HUD<br/>45.4 Processed-Frame FPS"]

    WASM --> PIPE
    API --> PIPE
    CLI --> PIPE

    subgraph PIPE["Shared Mathematical Core"]
        direction LR
        Y["YOLOv8n-Pose<br/>320x320 ONNX"] --> K["8-D Kalman +<br/>Hungarian IoU"]
        K --> G["ST-GCN Graph<br/>(1, 2, 30, 17)"]
        G --> R{"Relational<br/>Strike Gate"}
    end

    R -->|"d_strike &lt; 0.22W &amp;&amp; IoU &gt; 0"| OUT["Confirmed Alert + Timestamps"]
    R -->|"Isolated / Distant Motion"| SAFE["Attenuated (Normal / Safe)"]
```

---

## 📸 Visual Showcase

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="assets/dashboard_preview.png" alt="Edge Vision Cloud &amp; WASM Web Console" width="100%" />
      <br />
      <sub><b>Next.js 16 Diagnostics Console</b> — Cloud API &amp; local WebGPU/WASM execution with clickable incident scrubbing.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/edge_hud_preview.png" alt="Real-Time OpenCV Edge HUD" width="100%" />
      <br />
      <sub><b>Native OpenCV Edge HUD (50+ FPS)</b> — Live COCO-17 skeletons, Kalman track IDs, and strike proximity vectors.</sub>
    </td>
  </tr>
</table>

---

## 🔬 Benchmarks &amp; Deep Dives

<details>
<summary><b>📊 Ordered Source-ID Partitioned Evaluation, Unbundled Ablation Study &amp; Confusion Matrix (293 Held-Out Test Videos)</b></summary>
<br />

Evaluated on **1,951 verified MP4 clips** from the 2,000-clip *Real Life Violence Situations* corpus (**49 Non-Violent legacy `.avi` clips** [`NV_602.avi`, `NV_863.avi`–`NV_910.avi`] excluded prior to splitting to standardize on H.264/MP4 streams; near-balanced **1,000 Violent [51.3%]** vs. **951 Non-Violent [48.7%]**), partitioned by source-video ID via a frozen ordered source-ID **70/15/15 split** ([`backend/data/splits_manifest.json`](backend/data/splits_manifest.json)) to prevent source-level data leakage:
- **Training Split (70%):** `1,365` videos
- **Validation Split (15%):** `293` videos (all thresholds &amp; Relational Strike Gate bounds tuned exclusively here)
- **Held-Out Test Split (15%):** `293` unseen videos (`45,754` frames; `150` Violent, `143` Non-Violent, `Train ∩ Test = ∅`)

| Architecture Configuration | Precision | Recall | Specificity | F1 Score | False Positives |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline ST-GCN (Raw Pose Graph) | 69.86% | 97.33% | 55.94% | 0.813 | 63 / 143 (44.1%) |
| ST-GCN + 8-D Kalman Tracking (only) | 69.19% | 97.33% | 54.55% | 0.809 | 65 / 143 (45.5%) |
| ST-GCN + Naive Centroid Gate (`d <= 0.22W`) | 69.86% | 97.33% | 55.94% | 0.813 | 63 / 143 (44.1%) |
| ST-GCN + Relational Strike Gate (only) | 70.19% | 97.33% | 56.64% | 0.816 | 62 / 143 (43.4%) |
| ST-GCN + Tracking + Naive Centroid Gate | 71.22% | 97.33% | 58.74% | 0.823 | 59 / 143 (41.3%) |
| ST-GCN + Tracking + Strike Gate (Cloud Config) | 70.53% | 97.33% | 57.34% | 0.818 | 61 / 143 (42.7%) |
| **Full System (+ MobileNetV3 Scene Gating)** | **76.04%** | **97.33%** | **67.83%** | **0.854** | **46 / 143 (32.2%)** |

```text
CONFUSION MATRIX (Held-Out Test Set — 293 Videos / 45,754 Frames):
                       Predicted Safe    Predicted Violence      Total
  Actual Safe (NV)             97                  46              143
  Actual Violence (V)           4                 146              150
  Total                       101                 192              293

Accuracy: 82.94% | Precision: 76.04% | Recall: 97.33% | Specificity: 67.83% | F1 Score: 0.854
```

> **Operational &amp; Stratified Analysis Notes:**
> - **Privacy Posture:** Client-side **Edge Mode** guarantees strict zero-upload video privacy (video stays inside local browser WASM/WebGPU or local OpenCV); **Cloud Mode** operates as a standard FastAPI REST API (`POST /api/analyze_video`) receiving uploaded video payloads for server-side inference.
> - **Operational Specificity & Alert Fatigue:** The system achieves a 67.83% specificity, meaning approximately 32% of non-violent test videos trigger false positives. In real-world continuous surveillance, this false-alarm rate could contribute to alert fatigue, necessitating further temporal smoothing.
> - **Stratified Error Analysis (Strike Gate vs. Naive Centroid):** In aggregate, scalar Centroid Gating (`59` FPs) rejects 2 additional benign crowded scenes outside `0.22*W`. We hypothesize that the Relational Strike Gate excels in wide-limb and partial-occlusion edge cases, though dedicated quantitative subgroup evaluation is required for future work (functioning as a specialized boundary defense on wide-limb strikes and asymmetric partial occlusions).
> - **Scene Gating Trade-Off:** MobileNetV3 scene classification raises thresholds (`0.85`, `\alpha=0.12`) in detected gym/sports settings to drop FPs (`61 -> 46`). This measured gain results from the combined effect of the MobileNetV3 classification and its associated threshold adjustments ($\alpha=0.12, \tau=0.85$). Future ablations are required to decouple the classifier's isolated contribution from the threshold shift. Disable (`enable_scene_gating=False`) when monitoring high-security athletic venues.

</details>

<details>
<summary><b>⚡ Hardware Latency Variance &amp; Percentiles (45.4 Processed-Frame FPS E2E / 61.3 FPS Process-Only CPU)</b></summary>
<br />

Measured on an **11th Gen Intel Core i5-1135G7 @ 2.40 GHz CPU (4 cores / 8 threads)** over **100 timed iterations (after 10 warm-up iterations)** on `violence_sample.mp4`, explicitly including OpenCV `cv2.VideoCapture.read()` decode &amp; YOLOv8n-Pose extraction (**FPS = 1000 / Mean_ms**; because `pose_stride=2` is used, 45.4 FPS represents the model's strided frame processing speed rather than source-video ingestion rate):

| Profile (w/ OpenCV Decode) | Mean ± Std Dev | Median (P50) | P95 | FPS (`1000/Mean`) |
| :--- | :---: | :---: | :---: | :---: |
| Uniform Stride-1 (4T w/ Decode) | 37.55 ± 14.59 ms | 32.36 ms | 67.53 ms | 26.6 FPS |
| Strided Cloud (Stride-2, 1T w/ Decode) | 28.74 ± 21.20 ms | 34.36 ms | 58.99 ms | 34.8 FPS |
| **Strided Edge/Local (Stride-2, 4T w/ Decode)** | **22.04 ± 14.87 ms** | **24.05 ms** | **48.52 ms** | **45.4 Processed-Frame FPS** |
| **Strided Edge/Local (Stride-2, 4T Process-Only)** | **16.32 ± 14.11 ms** | **14.82 ms** | **38.55 ms** | **61.3 FPS** |

Per-stage stride-1 breakdown (`Mean ± Std Dev`): OpenCV Decode `6.38 ± 8.35 ms`, YOLOv8n-Pose `29.17 ± 6.25 ms`, Kalman Tracker `0.44 ± 0.13 ms`, Normalization `2.09 ± 0.43 ms`, ST-GCN `0.91 ± 0.59 ms`, Relational Strike Gate `0.62 ± 0.17 ms`.

To evaluate continuous temporal transition stability, a separate live-stream stress test (`python backend/benchmark_tests.py`) concatenating a 66-frame non-violent clip (`NV_1.mp4`) directly into a 103-frame violent clip (`V_1.mp4`) recorded **0 / 66 (0.0%) false-alarm frames** and **1.0000 precision** (distinct from the 293-video held-out test set), while browser WASM inference successfully reproduces the expected classification outputs on two regression test clips (`peak=0.727` on `violence_sample.mp4` and `peak=0.217` on `safe_sample.mp4`), demonstrating functional parity with the Python backend.

</details>

<details>
<summary><b>🛠️ Local Setup, Live Camera CLI, Web Dashboard &amp; Docker Deployment</b></summary>
<br />

#### 1. Native Python Setup (Live Webcam / RTSP / Benchmarks)
```bash
git clone https://github.com/Parth-Aish/Violence-Detection-Edge.git
cd Violence-Detection-Edge
pip install -r requirements.txt

# Real-time webcam surveillance HUD (~50 FPS)
python backend/run_live.py --source 0

# Run FastAPI cloud microservice + static frontend on port 8000
uvicorn --app-dir backend main:app --host 0.0.0.0 --port 8000

# Run automated concatenated stream benchmark suite
python backend/benchmark_tests.py
```

#### 2. Frontend Next.js 16 Development Server
```bash
cd frontend
npm install
npm run dev   # Proxies /api/* to localhost:8000 with COOP/COEP headers enabled
```

#### 3. Production Container Build (Render / Docker)
```bash
docker build -t edge-vision .
docker run -p 10000:10000 edge-vision
```

> **Pro-Tip for Long-Form Videos:** For videos longer than 30 seconds in the web UI, toggle **Edge WASM (Privacy: High)** to analyze locally via multi-threaded WebAssembly/WebGPU with zero network upload overhead.

</details>

<details>
<summary><b>🗂️ Repository Structure</b></summary>
<br />

```text
Violence-Detection-Edge/
├── assets/
│   ├── dashboard_preview.png              # Web UI showcase
│   └── edge_hud_preview.png               # Native OpenCV HUD showcase
├── backend/
│   ├── core/
│   │   ├── graph.py                       # COCO-17 skeletal adjacency matrix
│   │   ├── inference.py                   # PoseSTGCNDetector + Relational Strike Gate
│   │   ├── model.py                       # Residual ST-GCN PyTorch architecture
│   │   ├── scene_gating.py                # MobileNetV3 athletic context classifier
│   │   ├── tracking.py                    # 8-D KalmanBoxTracker & Hungarian matching
│   │   └── transforms.py                  # Mid-hip normalization & [0,0] joint masking
│   ├── data/
│   │   ├── evaluation_report.json         # Evaluation output artifacts
│   │   ├── splits_manifest.json           # Frozen 70/15/15 split (1,951 videos)
│   │   └── video_ids.json                 # Source-ID manifest for training
│   ├── benchmark_tests.py                 # Concatenated accuracy & FPS regression suite
│   ├── evaluate_all.py                    # Held-out & full dataset evaluator
│   ├── logger.py                          # Thread-safe SQLite + JSONL incident logger
│   ├── main.py                            # FastAPI service + COOP/COEP middleware
│   ├── prepare_dataset.py                 # Dataset keypoint extraction pipeline
│   ├── run_live.py                        # Live RTSP / webcam OpenCV HUD runner
│   └── train_stgcn.py                     # ST-GCN trainer & self-contained ONNX exporter
├── frontend/
│   ├── public/
│   │   ├── models/                        # Single canonical store: yolov8n-pose.onnx & violence_stgcn.onnx
│   │   ├── ort-wasm/                      # Multi-threaded ONNX Runtime Web WASM/JSEP assets
│   │   └── samples/                       # Bundled safe_sample.mp4 & violence_sample.mp4
│   └── src/
│       ├── app/page.tsx                   # De-slopped Edge/Cloud kinematics console
│       ├── components/Documentation.tsx   # In-app technical reference & CLI instructions
│       └── lib/
│           ├── edgeEngine.ts              # Client WebGPU / WASM ONNX inference engine
│           └── kinematics.ts              # Browser transforms, NMS & Relational Strike Gate
├── paper/
│   ├── Edge_Vision_Paper.pdf              # Compiled double-column IEEE research paper
│   ├── paper.md                           # IEEE Markdown manuscript
│   └── paper.tex                          # Publication-ready LaTeX IEEEtran source
├── Dockerfile                             # Multi-stage Node 20 + Python 3.11 Render image
├── render.yaml                            # Render deployment spec
├── requirements.txt                       # Lightweight runtime Python dependencies
└── training-requirements.txt              # Full PyTorch training dependencies
```

</details>

---

<div align="center">
  <sub>Authored by <b>Parth Aishpunani</b> • Apex Institute of Technology, Chandigarh University • MIT License</sub>
</div>
