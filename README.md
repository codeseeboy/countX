# CountX

Counts drinks on a store shelf from a photo, a video or a live camera, and turns the count into an inventory table with prices.

Built as the first prototype for a US convenience-store client (CStoreExpert), 2026.

---

## What it does

1. A YOLOv8n model detects each bottle and can on the shelf (12 Pepsi and Red Bull SKUs).
2. Detections are counted per SKU.
3. Each SKU is looked up in a price book (`data/pricebook_v1.json`: UPC, description, price), giving quantity × price per line and a shelf total. The prices in this repo are sample values; the client's price book is not included.
4. Optionally, EasyOCR reads the label text inside each detected box (image mode).

A Gradio app wraps all of this in three tabs: image, video and real-time webcam.

## Results (and why they are not the whole story)

Trained for 60 epochs at 640 px on an RTX 3050. Dataset: 178 images (145 train, 33 validation), 714 boxes, labelled in Roboflow.

| mAP50 | mAP50-95 | Precision | Recall |
| --- | --- | --- | --- |
| 0.995 | 0.819 | 0.984 | 0.967 |

These numbers come from 33 clean, consistent validation images. They show the pipeline works; they do **not** show how the model does on a real, cluttered shelf, which was the next thing to test. Recall is lowest for `pepsi_zero_sugar_20oz` (0.80) and `redbull_juneberry_12oz` (0.87), and `pepsi_20oz` is over-represented in the data (about 4× the average class). Full log: [`experiments/retail_v1_baseline.md`](experiments/retail_v1_baseline.md).

## Run it

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (macOS / Linux: source venv/bin/activate)
pip install -r requirements.txt

python scripts/train.py --smoke-test    # check the setup
python scripts/train.py                 # train the baseline
python scripts/validate.py              # evaluate
python scripts/infer.py shelf.jpg --save-img
python app.py                           # Gradio app
```

The dataset and trained weights are not in the repository.

| File | Purpose |
| --- | --- |
| `app.py` | Gradio app: image, video and webcam modes |
| `scripts/train.py`, `validate.py`, `infer.py` | Training, evaluation and command-line inference |
| `scripts/count_logic.py` | Per-class counting and summary tables |
| `scripts/pricebook.py` | Price-book loading and inventory table |
| `scripts/ocr_engine.py` | Optional EasyOCR pass |

Stack: Python, Ultralytics YOLOv8, OpenCV, EasyOCR, Gradio.
