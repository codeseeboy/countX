"""
infer.py — Run inference on a shelf image and count products per class.

Usage:
    python scripts/infer.py path/to/shelf_image.jpg
    python scripts/infer.py path/to/shelf_image.jpg --conf 0.40
    python scripts/infer.py path/to/shelf_image.jpg --model models/retail_v1/best.pt
    python scripts/infer.py path/to/shelf_image.jpg --save-img
"""

import argparse
import sys
from pathlib import Path

# Add project root to path for count_logic import
sys.path.insert(0, str(Path(__file__).resolve().parent))
from count_logic import count_per_class, format_count_table, get_summary

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="CountX Shelf Inference — Detect & Count Products")
    parser.add_argument("image", type=str,
                        help="Path to shelf image")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to model weights (default: models/retail_v1/best.pt)")
    parser.add_argument("--conf", type=float, default=0.40,
                        help="Confidence threshold (default: 0.40 for demo, use 0.25 for eval)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Image size (default: 640)")
    parser.add_argument("--save-img", action="store_true",
                        help="Save annotated image to runs/infer/")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    image_path = Path(args.image)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Resolve model
    if args.model:
        model_path = Path(args.model)
    else:
        model_path = project_root / "models" / "retail_v1" / "best.pt"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}\n"
            f"Train first: python scripts/train.py"
        )

    print("=" * 55)
    print("  CountX Shelf Inference")
    print("=" * 55)
    print(f"  Image:  {image_path}")
    print(f"  Model:  {model_path}")
    print(f"  Conf:   {args.conf}")
    print("=" * 55)

    # Load model and run inference
    model = YOLO(str(model_path))
    class_names = list(model.names.values())

    results = model.predict(
        source=str(image_path),
        conf=args.conf,
        imgsz=args.imgsz,
        verbose=False,
    )

    # Count per class
    result = results[0]
    counts = count_per_class(result, class_names)
    summary = get_summary(counts)

    # Display
    print(format_count_table(counts, title=f"Shelf: {image_path.name}"))

    # Detections detail
    if result.boxes is not None and len(result.boxes) > 0:
        print(f"  Total detections: {len(result.boxes)}")
        print(f"  Unique products:  {len(summary) - 1}")  # minus 'total' key
    else:
        print("  No detections found. Try lowering --conf threshold.")

    # Save annotated image
    if args.save_img:
        save_dir = project_root / "runs" / "infer"
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f"result_{image_path.stem}.jpg"
        annotated = result.plot()

        import cv2
        cv2.imwrite(str(save_path), annotated)
        print(f"\n  Annotated image saved: {save_path}")


if __name__ == "__main__":
    main()
