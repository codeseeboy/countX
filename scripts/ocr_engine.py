"""
ocr_engine.py — OCR text extraction from detected product crops.
Uses EasyOCR to read label text from bounding box regions.
"""

import numpy as np

# Lazy-load EasyOCR to avoid slow import at startup
_reader = None


def _get_reader():
    """Lazy-initialize EasyOCR reader (loads model on first call)."""
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    return _reader


def extract_text(image_crop):
    """
    Run OCR on a single cropped image region.

    Args:
        image_crop: numpy array (RGB) of the cropped detection region.

    Returns:
        str: extracted text joined as single string.
    """
    if image_crop is None or image_crop.size == 0:
        return ""

    reader = _get_reader()
    results = reader.readtext(image_crop, detail=0, paragraph=True)
    return " ".join(results).strip()


def extract_all_texts(image, boxes, class_names, class_ids):
    """
    Run OCR on all detected bounding box crops.

    Args:
        image: full image as numpy array (RGB).
        boxes: YOLO boxes tensor.
        class_names: list of class name strings.
        class_ids: list of integer class IDs per detection.

    Returns:
        list[dict]: per-detection OCR results with class, bbox, text.
    """
    if boxes is None or len(boxes) == 0:
        return []

    h, w = image.shape[:2]
    reader = _get_reader()
    ocr_results = []

    xyxy = boxes.xyxy.cpu().numpy().astype(int)

    for i, (box, cls_id) in enumerate(zip(xyxy, class_ids)):
        x1, y1, x2, y2 = box
        # Clamp to image bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            text = ""
        else:
            texts = reader.readtext(crop, detail=0, paragraph=True)
            text = " ".join(texts).strip()

        class_name = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"class_{cls_id}"
        ocr_results.append({
            "class": class_name,
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
            "ocr_text": text if text else "(no text detected)",
        })

    return ocr_results


def format_ocr_markdown(ocr_results):
    """
    Format OCR results into a readable markdown display.

    Args:
        ocr_results: list of dicts from extract_all_texts.

    Returns:
        str: formatted markdown.
    """
    if not ocr_results:
        return "### No OCR text extracted."

    lines = []
    lines.append("### 🔤 Extracted Label Text\n")
    lines.append("| # | Detected Class | OCR Text |")
    lines.append("|--:|:---------------|:---------|")

    for i, r in enumerate(ocr_results, 1):
        text = r["ocr_text"].replace("|", "\\|")  # escape pipes
        lines.append(f"| {i} | {r['class']} | {text} |")

    return "\n".join(lines)
