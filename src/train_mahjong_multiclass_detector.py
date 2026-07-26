"""Train YOLO to locate and classify all 37 Riichi Mahjong tile types."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.mahjong_detection_data import (
    generate_multiclass_tile_detection_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DIR = PROJECT_ROOT / "data" / "mahjong_reference"
DATASET_DIR = (
    PROJECT_ROOT / "datasets" / "week4_mahjong_multiclass_detection"
)
RUNS_DIR = PROJECT_ROOT / "runs" / "detect"
RUN_NAME = "week4_mahjong_multiclass_detector"
LOCALIZATION_MODEL = (
    RUNS_DIR
    / "week4_mahjong_tile_detector"
    / "weights"
    / "best.pt"
)


def train_multiclass_tile_detector(
    epochs: int = 12,
    train_images: int = 320,
    val_images: int = 80,
    image_size: int = 640,
    batch_size: int = 8,
    device: str = "cpu",
    regenerate: bool = False,
    model_path: str | Path | None = None,
    optimizer: str = "AdamW",
    learning_rate: float = 0.002,
) -> Path:
    """Train one YOLO head that returns both a box and a tile class."""

    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS

    data_yaml = DATASET_DIR / "data.yaml"
    if regenerate or not data_yaml.exists():
        data_yaml = generate_multiclass_tile_detection_dataset(
            reference_dir=REFERENCE_DIR,
            output_dir=DATASET_DIR,
            train_images=train_images,
            val_images=val_images,
        )

    SETTINGS["datasets_dir"] = str(DATASET_DIR.parent)
    if model_path:
        source_model = Path(model_path)
    elif LOCALIZATION_MODEL.exists():
        source_model = LOCALIZATION_MODEL
    else:
        source_model = PROJECT_ROOT / "yolov8n.pt"

    model = YOLO(str(source_model))
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        device=device,
        project=str(RUNS_DIR),
        name=RUN_NAME,
        exist_ok=True,
        workers=0,
        seed=42,
        deterministic=True,
        optimizer=optimizer,
        lr0=learning_rate,
        lrf=0.05,
        plots=True,
        cache=False,
        degrees=4.0,
        translate=0.15,
        scale=0.35,
        perspective=0.0008,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.65,
        mixup=0.05,
    )
    best_model = RUNS_DIR / RUN_NAME / "weights" / "best.pt"
    if not best_model.exists():
        raise FileNotFoundError(best_model)
    print(best_model.resolve())
    return best_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train multiclass YOLO to locate and identify each Mahjong tile."
        )
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--train-images", type=int, default=320)
    parser.add_argument("--val-images", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.002)
    args = parser.parse_args()
    train_multiclass_tile_detector(
        epochs=args.epochs,
        train_images=args.train_images,
        val_images=args.val_images,
        image_size=args.imgsz,
        batch_size=args.batch,
        device=args.device,
        regenerate=args.regenerate,
        model_path=args.model,
        optimizer=args.optimizer,
        learning_rate=args.lr0,
    )


if __name__ == "__main__":
    main()
