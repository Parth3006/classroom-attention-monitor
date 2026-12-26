# AI-Based Classroom Attention Monitoring System

A lightweight, **CPU-only** web application built with Flask, OpenCV, MediaPipe Face Mesh, NumPy, Pandas, and Chart.js to monitor aggregate classroom attention in real time at ~10–15 FPS on standard laptops and desktops (no dedicated GPU required).

## Project Structure

```text
├── app.py                  # Flask server & HTTP/MJPEG routes
├── attention_engine.py     # Real-time MediaPipe Face Mesh attention pipeline
├── templates/
│   └── index.html          # Dark-mode live monitoring dashboard
├── reports/                # Exported anonymous session CSV reports
├── requirements.txt        # Pinned Python dependencies
└── README.md               # Setup, usage, and DPDP Act privacy notice
```

## Setup & Installation

Requires **Python 3.10+**.

```bash
python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Run the Application

```bash
python app.py
```

Open your browser at `http://127.0.0.1:5000`.

### Endpoints

| Route | Description |
| --- | --- |
| `/` | Live dark-mode monitoring dashboard |
| `/video_feed` | MJPEG stream of annotated `640×480` frames |
| `/stats` | JSON API returning `{ attention_pct, total_students, attentive_count, distracted_count, drowsy_count, alert, timestamp }` |
| `/export_report` | Downloads a timestamped CSV of anonymous session engagement logs generated via Pandas |

## How Attention Scoring Works

Each detected face (up to 5 per frame) is evaluated on three cues:

1. **Head Pose (45%)** — Yaw & pitch estimated via `cv2.solvePnP` using 6 standard facial landmarks (nose tip, chin, eye corners, mouth corners). Flagged as looking away if `|yaw| > 25°` or `|pitch| > 20°`.
2. **Iris Gaze Direction (30%)** — Horizontal iris center position relative to inner/outer eye corners (using `refine_landmarks=True`).
3. **Drowsiness / EAR (25%)** — Eye Aspect Ratio computed per eye. Flagged as **Drowsy** (yellow box) if `EAR < 0.22` continuously for ~1.5 seconds.

Scores (0–100) are smoothed over a **30-frame rolling average** to prevent flicker:
- **Attentive** (green): `≥ 60`
- **Distracted** (red): `< 60`
- **Drowsy** (yellow): sustained `EAR < 0.22` for `≥ 1.5s` (counted in `drowsy_count` and `distracted_count`)

A **Low-Attention Alert** banner triggers when overall class attention remains below **50%** for **10+ continuous seconds** while at least one student is detected.

## Privacy Notice (DPDP Act, 2023 Compliance)

This system is designed with **privacy-by-design** principles aligned with India's **Digital Personal Data Protection (DPDP) Act, 2023**:

- **No Video or Image Storage**: Webcam frames are processed strictly in volatile memory (RAM) and immediately discarded after generating anonymous overlay frames and aggregate statistics. Raw video, screenshots, and facial images are never written to disk.
- **No Facial Recognition or Identity Tracking**: The system does not perform facial recognition, extract biometric embeddings, or link faces to student names, roll numbers, or profiles. Labels (`S1`–`S5`) are ephemeral, position-based session IDs that expire as soon as a face leaves the frame or the app stops.
- **Data Minimization & Aggregate Logging**: Exported CSV reports inside `reports/` contain only timestamped, non-personal summary metrics (`attention_pct`, headcounts, alert state, and mean pose/EAR values).
- **Notice, Consent & Purpose Limitation**: Before deploying in an actual classroom—especially where minors are present—institutions must display clear notice, obtain verifiable consent (including parental/guardian consent as required under Section 9 of the DPDP Act, 2023), and restrict use strictly to aggregate instructional quality insights (never automated disciplinary action).
