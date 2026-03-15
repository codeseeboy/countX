"""
train.py — Baseline YOLOv8n training for CountX retail detection.

Usage:
    python scripts/train.py                  # Full training (60 epochs)
    python scripts/train.py --smoke-test     # Smoke test (1 epoch)
"""

import argparse
import shutil
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8n on retail dataset")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run 1 epoch to verify setup before full training")
    parser.add_argument("--epochs", type=int, default=60,
                        help="Number of training epochs (default: 60)")
    parser.add_argument("--batch", type=int, default=8,
                        help="Batch size (default: 8, safe for RTX 3050)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Image size (default: 640)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from last checkpoint")
    args = parser.parse_args()

    # Paths (relative to project root — run from COUNTX_PROJECT/)
    project_root = Path(__file__).resolve().parent.parent
    data_yaml = project_root / "data" / "retail_v1" / "data.yaml"
    runs_dir = project_root / "runs"
    model_save_dir = project_root / "models" / "retail_v1"

    # Validate data exists
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found at {data_yaml}")

    # Training config
    epochs = 1 if args.smoke_test else args.epochs
    run_name = "smoke_test" if args.smoke_test else "baseline_v1"

    print("=" * 60)
    print(f"  CountX Training — {'SMOKE TEST' if args.smoke_test else 'BASELINE'}")
    print("=" * 60)
    print(f"  Model:    YOLOv8n (pretrained)")
    print(f"  Dataset:  {data_yaml}")
    print(f"  Epochs:   {epochs}")
    print(f"  Batch:    {args.batch}")
    print(f"  ImgSize:  {args.imgsz}")
    print(f"  Seed:     42")
    print(f"  Workers:  2")
    print("=" * 60)

    # Load model
    if args.resume:
        last_pt = runs_dir / "detect" / run_name / "weights" / "last.pt"
        if not last_pt.exists():
            raise FileNotFoundError(f"Cannot resume — {last_pt} not found")
        model = YOLO(str(last_pt))
        print(f"\n  Resuming from {last_pt}")
    else:
        model = YOLO("yolov8n.pt")

    # Train
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=2,
        seed=42,
        project=str(runs_dir / "detect"),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )

    # Save best weights
    if not args.smoke_test:
        best_pt = runs_dir / "detect" / run_name / "weights" / "best.pt"
        if best_pt.exists():
            model_save_dir.mkdir(parents=True, exist_ok=True)
            dest = model_save_dir / "best.pt"
            shutil.copy2(best_pt, dest)
            print(f"\n✅ Best weights saved to: {dest}")
        else:
            print(f"\n⚠ best.pt not found at {best_pt}")

    if args.smoke_test:
        print("\n✅ Smoke test passed! GPU, paths, and labels are working.")
        print("   Run without --smoke-test for full training.")
    else:
        print(f"\n✅ Training complete! Results in: {runs_dir / 'detect' / run_name}")
        print(f"   Best weights: {model_save_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
