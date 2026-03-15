"""
validate.py — Evaluate trained model on the validation set.

Usage:
    python scripts/validate.py
    python scripts/validate.py --model models/retail_v1/best.pt
    python scripts/validate.py --conf 0.25
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 model on validation set")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to model weights (default: models/retail_v1/best.pt)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold (default: 0.25)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Image size (default: 640)")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    data_yaml = project_root / "data" / "retail_v1" / "data.yaml"

    # Resolve model path
    if args.model:
        model_path = Path(args.model)
    else:
        model_path = project_root / "models" / "retail_v1" / "best.pt"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}\n"
            f"Train first: python scripts/train.py"
        )

    print("=" * 60)
    print("  CountX Validation")
    print("=" * 60)
    print(f"  Model:  {model_path}")
    print(f"  Data:   {data_yaml}")
    print(f"  Conf:   {args.conf}")
    print(f"  ImgSz:  {args.imgsz}")
    print("=" * 60)

    model = YOLO(str(model_path))

    results = model.val(
        data=str(data_yaml),
        imgsz=args.imgsz,
        conf=args.conf,
        batch=8,
        workers=2,
        verbose=True,
    )

    # Print summary
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)

    metrics = results
    print(f"  mAP50:      {metrics.box.map50:.4f}")
    print(f"  mAP50-95:   {metrics.box.map:.4f}")
    print(f"  Precision:  {metrics.box.mp:.4f}")
    print(f"  Recall:     {metrics.box.mr:.4f}")

    # Per-class results
    class_names = model.names
    print(f"\n  {'Class':<40} {'AP50':>8} {'Recall':>8}")
    print(f"  {'-' * 40} {'-' * 8} {'-' * 8}")

    for i, ap50 in enumerate(metrics.box.ap50):
        recall = metrics.box.r[i] if hasattr(metrics.box, 'r') else 0
        name = class_names.get(i, f"class_{i}")
        print(f"  {name:<40} {ap50:>8.4f} {recall:>8.4f}")

    print("=" * 60)
    print(f"\n  Confusion matrix and plots saved by YOLO in the runs/ folder.")


if __name__ == "__main__":
    main()
