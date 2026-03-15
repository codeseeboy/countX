"""
CountX — Retail Shelf Product Detection, Counting & Intelligence UI

Launch:
    python app.py

Features:
    Tab 1: Image upload → detection + inventory table + OCR
    Tab 2: Video upload → annotated video + final-frame inventory
    Tab 3: Webcam real-time detection
"""

import sys
import os
import cv2
import tempfile
import numpy as np
from pathlib import Path
from collections import Counter

import gradio as gr
from ultralytics import YOLO

# Add scripts to path
SCRIPTS_DIR = str(Path(__file__).resolve().parent / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from pricebook import load_pricebook, build_inventory_table, format_inventory_markdown
from ocr_engine import extract_all_texts, format_ocr_markdown

# === PATHS ===
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "retail_v1" / "best.pt"

# === LOAD MODEL ONCE (global) ===
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}\n"
        f"Train first: python scripts/train.py"
    )

model = YOLO(str(MODEL_PATH))
model.fuse()
CLASS_NAMES = list(model.names.values())

# === LOAD PRICEBOOK ===
pricebook = load_pricebook()

print(f"✅ Model loaded: {MODEL_PATH}")
print(f"   Classes: {len(CLASS_NAMES)}")
print(f"✅ Pricebook loaded: {len(pricebook)} SKUs")


# ═══════════════════════════════════════════════
#  COUNTING UTILITIES
# ═══════════════════════════════════════════════

def count_from_results(results):
    """Count detections per class from a single YOLO result."""
    counts = Counter()
    if results.boxes is not None and len(results.boxes) > 0:
        for cls_id in results.boxes.cls.int().tolist():
            if 0 <= cls_id < len(CLASS_NAMES):
                counts[CLASS_NAMES[cls_id]] += 1
    return counts


def build_simple_count_table(counts):
    """Build a simple markdown count table (for video/webcam tabs)."""
    if not counts:
        return "### No products detected.\nTry lowering the confidence threshold."

    lines = []
    lines.append("### 🛒 Product Count\n")
    lines.append("| Product | Quantity |")
    lines.append("|:--------|--------:|")

    total = 0
    for name in sorted(counts.keys()):
        qty = counts[name]
        lines.append(f"| {name} | {qty} |")
        total += qty

    lines.append(f"| **TOTAL** | **{total}** |")
    lines.append(f"\n**Detections:** {total} &nbsp;|&nbsp; **Unique Products:** {len(counts)}")
    return "\n".join(lines)


# ═══════════════════════════════════════════════
#  TAB 1 — IMAGE DETECTION (with Pricebook + OCR)
# ═══════════════════════════════════════════════

def detect_image(image, confidence, show_labels, enable_ocr):
    """Run detection on uploaded image with pricebook + optional OCR."""
    if image is None:
        return None, "### ⚠ Please upload an image.", ""

    results = model.predict(
        source=image,
        conf=confidence,
        imgsz=640,
        verbose=False,
    )

    result = results[0]
    counts = count_from_results(result)

    # Draw annotated image
    annotated = result.plot(
        labels=show_labels,
        conf=show_labels,
        line_width=2,
    )

    # Enriched inventory table from pricebook
    rows, grand_total = build_inventory_table(counts, pricebook)
    inventory_md = format_inventory_markdown(rows, grand_total)

    # OCR (optional — can be slow)
    ocr_md = ""
    if enable_ocr and result.boxes is not None and len(result.boxes) > 0:
        class_ids = result.boxes.cls.int().tolist()
        ocr_results = extract_all_texts(image, result.boxes, CLASS_NAMES, class_ids)
        ocr_md = format_ocr_markdown(ocr_results)
    elif not enable_ocr:
        ocr_md = "*OCR disabled. Enable checkbox to extract label text.*"

    return annotated, inventory_md, ocr_md


# ═══════════════════════════════════════════════
#  TAB 2 — VIDEO DETECTION
# ═══════════════════════════════════════════════

def detect_video(video_path, confidence, show_labels):
    """Process video frame-by-frame. Count from FINAL frame only."""
    if video_path is None:
        return None, "### ⚠ Please upload a video."

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "### ❌ Could not open video file."

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Output video
    tmp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out_path = tmp_out.name
    tmp_out.close()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    last_counts = Counter()
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        results = model.predict(
            source=frame,
            conf=confidence,
            imgsz=640,
            verbose=False,
        )

        result = results[0]
        annotated = result.plot(
            labels=show_labels,
            conf=show_labels,
            line_width=2,
        )
        writer.write(annotated)

        # Keep last frame's counts (avoid double-counting)
        last_counts = count_from_results(result)

    cap.release()
    writer.release()

    # Use pricebook for final frame
    rows, grand_total = build_inventory_table(last_counts, pricebook)
    table = format_inventory_markdown(rows, grand_total)
    table += f"\n\n*Processed {frame_count} frames. Count from final frame.*"

    return out_path, table


# ═══════════════════════════════════════════════
#  TAB 3 — WEBCAM (REAL-TIME)
# ═══════════════════════════════════════════════

def detect_webcam_frame(frame, confidence, show_labels):
    """Process a single webcam frame."""
    if frame is None:
        return None, "### Waiting for webcam..."

    results = model.predict(
        source=frame,
        conf=confidence,
        imgsz=640,
        verbose=False,
        stream=True,
    )

    for result in results:
        counts = count_from_results(result)
        annotated = result.plot(
            labels=show_labels,
            conf=show_labels,
            line_width=2,
        )
        table = build_simple_count_table(counts)
        return annotated, table

    return frame, "### No detections."


# ═══════════════════════════════════════════════
#  GRADIO UI
# ═══════════════════════════════════════════════

THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    font=gr.themes.GoogleFont("Inter"),
)

CSS = """
.main-title { text-align: center; margin-bottom: 0; }
.sub-title { text-align: center; color: #666; margin-top: 0; font-size: 14px; }
footer { display: none !important; }
"""

with gr.Blocks(theme=THEME, css=CSS, title="CountX — Shelf Intelligence") as app:

    gr.Markdown("# 🔍 CountX — Retail Shelf Intelligence", elem_classes="main-title")
    gr.Markdown("Detect products, count inventory, extract label text, and generate shelf reports.", elem_classes="sub-title")

    with gr.Tabs():

        # ──── TAB 1: IMAGE + PRICEBOOK + OCR ────
        with gr.Tab("📷 Image Detection"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_input = gr.Image(type="numpy", label="Upload Shelf Image")
                    img_conf = gr.Slider(
                        minimum=0.10, maximum=0.90, value=0.40, step=0.05,
                        label="Confidence Threshold",
                    )
                    img_labels = gr.Checkbox(value=True, label="Show class labels & confidence")
                    img_ocr = gr.Checkbox(value=False, label="🔤 Enable OCR (extracts label text — slower)")
                    img_btn = gr.Button("🔍 Detect & Analyze", variant="primary", size="lg")

                with gr.Column(scale=1):
                    img_output = gr.Image(label="Detection Result")
                    img_inventory = gr.Markdown(label="Inventory Report")
                    img_ocr_output = gr.Markdown(label="OCR Results")

            img_btn.click(
                fn=detect_image,
                inputs=[img_input, img_conf, img_labels, img_ocr],
                outputs=[img_output, img_inventory, img_ocr_output],
            )

        # ──── TAB 2: VIDEO ────
        with gr.Tab("🎬 Video Detection"):
            with gr.Row():
                with gr.Column(scale=1):
                    vid_input = gr.Video(label="Upload Shelf Video")
                    vid_conf = gr.Slider(
                        minimum=0.10, maximum=0.90, value=0.40, step=0.05,
                        label="Confidence Threshold",
                    )
                    vid_labels = gr.Checkbox(value=True, label="Show class labels & confidence")
                    vid_btn = gr.Button("🎬 Process Video", variant="primary", size="lg")

                with gr.Column(scale=1):
                    vid_output = gr.Video(label="Annotated Video")
                    vid_table = gr.Markdown(label="Inventory Report (Final Frame)")

            vid_btn.click(
                fn=detect_video,
                inputs=[vid_input, vid_conf, vid_labels],
                outputs=[vid_output, vid_table],
            )

        # ──── TAB 3: WEBCAM ────
        with gr.Tab("📹 Real-Time Webcam"):
            gr.Markdown("**Point your webcam at a shelf.** Detections update live.")
            with gr.Row():
                with gr.Column(scale=1):
                    cam_input = gr.Image(sources=["webcam"], streaming=True, label="Webcam Feed")
                    cam_conf = gr.Slider(
                        minimum=0.10, maximum=0.90, value=0.40, step=0.05,
                        label="Confidence Threshold",
                    )
                    cam_labels = gr.Checkbox(value=True, label="Show class labels")

                with gr.Column(scale=1):
                    cam_output = gr.Image(label="Live Detection")
                    cam_table = gr.Markdown(label="Live Count")

            cam_input.stream(
                fn=detect_webcam_frame,
                inputs=[cam_input, cam_conf, cam_labels],
                outputs=[cam_output, cam_table],
            )


# ═══════════════════════════════════════════════
#  LAUNCH
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    print("\n🚀 Launching CountX UI...")
    print("   Open http://localhost:7860 in your browser\n")
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        inbrowser=True,
    )
