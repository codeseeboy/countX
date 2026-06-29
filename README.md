# 🔍 CountX — Retail Shelf Intelligence

> YOLOv8 pipeline that detects products on a retail shelf, counts inventory, and reads prices from images, video, and a live camera feed. Built for a US retail client (CStoreExpert).

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-111F68?style=flat-square&logo=ultralytics&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-F97316?style=flat-square&logo=gradio&logoColor=white)
![EasyOCR](https://img.shields.io/badge/OCR-EasyOCR-009688?style=flat-square)

A Gradio app with three modes — **image**, **video**, and **real-time webcam** — backed by a pricebook for inventory tables and optional OCR of product labels.

## Project Structure

```
COUNTX_PROJECT/
├── data/retail_v1/          # Training dataset (train + val split)
├── models/retail_v1/        # Saved model weights (best.pt)
├── runs/                    # YOLO training & inference outputs
├── scripts/                 # Training, validation, and inference code
├── experiments/             # Experiment logs and results
├── requirements.txt
└── README.md
```

## Setup

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows

# Install dependencies
pip install -r requirements.txt
```

## Usage

All commands assume you are in the `COUNTX_PROJECT/` directory.

### 1. Smoke Test (verify setup)
```bash
python scripts/train.py --smoke-test
```

### 2. Train Baseline Model
```bash
python scripts/train.py
```

### 3. Evaluate Model
```bash
python scripts/validate.py
```

### 4. Run Inference on Shelf Image
```bash
python scripts/infer.py path/to/shelf_image.jpg --save-img
```

## Dataset

- **12 classes**: 4 Pepsi variants + 8 Red Bull variants
- **178 images** (145 train / 33 val)
- **714 bounding boxes**
- Annotated via Roboflow, exported in YOLOv8 format

## Model

- **Architecture**: YOLOv8n (nano — optimized for RTX 3050)
- **Training**: 60 epochs, 640px, batch=8, seed=42

---

Built by **Shashikant Rajput** — [LinkedIn](https://www.linkedin.com/in/shashikant-rajput) · [Portfolio](https://ezzshashi.netlify.app)
