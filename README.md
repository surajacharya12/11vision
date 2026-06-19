Soccer Insights — Player & Ball Tracking (La Liga clips)

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-orange.svg)](https://www.python.org/)

## Overview

This repository contains tools and code to extract rich, actionable insights from soccer (football) video clips — specifically from La Liga game footage. The project uses a YOLO-based object detection pipeline to detect and track players and the ball, then derives spatial metrics such as distance covered, trajectories, passes, and ball possession.

## Key features

- Player detection and tracking using YOLO
- Team assignment by jersey colour segmentation and clustering
- Ball interpolation to fill tracking gaps and attribute possession
- Preprocessing pipeline for clip datasets (La Liga)
- Data-centric guidance for improving accuracy and performance

## Why this approach

Object detection + tracking allows automated collection of spatial events (runs, passes, shots) at scale. By focusing on data quality (clean clips, balanced scenes, labelled edge cases), models become more reliable for live-game analytics.

## Core components

- Player Detection (YOLO)
  - Uses bounding boxes to locate players and the ball per frame.
  - Each box encodes (x, y, width, height, confidence).
  - Intersection over Union (IoU) is used to match predictions to ground truth during training and to filter overlapping candidates at inference.

- Assigning Player Colour
  - For team assignment we segment the player region (foreground) from the background and cluster colours (k=2) to separate jersey and background.
  - The average colour of the player cluster is used to assign a team label.

- Ball Interpolation
  - When the detector loses the ball for short gaps, interpolation fills missing positions to preserve continuity in trajectories and possession labels.

## Dataset

This work uses curated clips from La Liga matches covering plays, challenges, throw-ins, and open play sequences. Clips should be organized into a `inputs_data/` folder with subfolders for `train/`, `val/`, and `test/` along with annotations in COCO/YOLO format.

## Quick start

1. Create a Python environment (recommended Python 3.8+):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Prepare your dataset under `inputs_data/` with the expected layout (images/videos + annotations).

3. Train (example):

```bash
python train.py --data inputs_data/config.yaml --weights yolov5s.pt --epochs 50
```

4. Run inference on a clip (example):

```bash
python detect.py --source clips/match_01.mp4 --output runs/detect
```

## Outputs & Visualizations

- Per-frame bounding-box exports (JSON/CSV) with object id, class, box coords, and confidence.
- Trajectory plots and heatmaps for distance and movement patterns.
- Per-player metrics: distance covered, time in possession, pass/shot events (when combined with event detection).

## Data-centric improvement checklist

These practical steps help improve model accuracy and runtime:

- Increase diverse examples of occlusions and group plays (corner kicks, crowded penalties).
- Add labelled edge cases for small or partially visible balls.
- Balance training clips across lighting, stadiums, and camera angles.
- Improve segmentation masks for jersey region to reduce background bleed when assigning colours.
- Use frame-level smoothing and temporal models (e.g., Kalman filters) to stabilize tracks.

## Evaluation

- Use mAP (mean Average Precision) for detection quality.
- Track using identity F1 (IDF1) or Multiple Object Tracking Accuracy (MOTA) for tracking consistency.
- Track interpolation quality via average position error across interpolated frames.

## Best practices for live deployment

- Optimize model size (prune/quantize) for lower-latency inference.
- Batch frames and use GPU inference pipelines for throughput.
- Maintain a short buffer to smooth detections before emitting real-time analytics.

## Links

- Code & full examples: (link to GitHub repository)

## Contributing

Contributions are welcome — open issues for dataset curation, model improvements, or adding new visualization dashboards.

## License

This project is released under the MIT License. See the `LICENSE` file for details.

## Contact

If you try this repo, please open an issue or contact the maintainer with feedback and notes about dataset variations you used.

# VISION11

## Backend & Frontend Quickstart

- Start the backend (FastAPI):

```bash
source venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8001
```

- Start the frontend (Next.js):

```bash
cd frontend
npm install
npm run dev
```

The frontend expects the backend at `http://localhost:8000` and will upload videos via `/upload`.

## Pushing this project to GitHub (step-by-step)

See `GITHUB_PUSH.md` for commands and options to create a remote repository and push this code.
# 11vision
