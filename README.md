# CountX — Retail Shelf Product Counter

AI-powered retail shelf product detection and counting system using YOLOv8.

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
