"""Train the one-class physical Mahjong tile detector."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.mahjong_detection_data import (
    append_weakly_labeled_kml_frames,
    generate_tile_detection_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DIR = PROJECT_ROOT / "data" / "mahjong_reference"
DATASET_DIR = PROJECT_ROOT / "datasets" / "week4_mahjong_tile_detection"
RUNS_DIR = PROJECT_ROOT / "runs" / "detect"
RUN_NAME = "week4_mahjong_tile_detector"
DEFAULT_REAL_ROW = (
    PROJECT_ROOT / "outputs" / "week4_auto" / "diagnostic_hands_437s.jpg"
)
DEFAULT_CLIP = (
    PROJECT_ROOT
    / "outputs"
    / "week4_auto"
    / "kml_east1_0honba_03m40s-10m00s.mp4"
)
KML_WEAK_HAND_QUADS = {
    0: ((313, 308), (770, 140), (770, 225), (313, 393)),
    1: ((327, 350), (810, 145), (810, 260), (327, 438)),
    2: ((245, 270), (715, 115), (715, 200), (245, 351)),
    3: ((296, 304), (690, 154), (690, 239), (296, 389)),
}
KML_TRAIN_TIMESTAMPS = [
    234_000,
    288_000,
    320_000,
    330_000,
    366_000,
    370_000,
    425_000,
    437_000,
]
KML_VAL_TIMESTAMPS = [409_000, 453_000]


def train_tile_detector(
    epochs: int = 8,
    train_images: int = 96,
    val_images: int = 24,
    image_size: int = 640,
    batch_size: int = 8,
    device: str = "cpu",
    regenerate: bool = False,
    model_path: str | Path | None = None,
) -> Path:
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS

    data_yaml = DATASET_DIR / "data.yaml"
    if regenerate or not data_yaml.exists():
        real_rows = [DEFAULT_REAL_ROW] if DEFAULT_REAL_ROW.exists() else []
        data_yaml = generate_tile_detection_dataset(
            reference_dir=REFERENCE_DIR,
            output_dir=DATASET_DIR,
            train_images=train_images,
            val_images=val_images,
            real_row_images=real_rows,
        )
        if DEFAULT_CLIP.exists():
            append_weakly_labeled_kml_frames(
                video_path=DEFAULT_CLIP,
                output_dir=DATASET_DIR,
                timestamps_ms=KML_TRAIN_TIMESTAMPS,
                timestamp_offset_ms=220_000,
                hand_quads=KML_WEAK_HAND_QUADS,
                split="train",
                variants_per_frame=4,
            )
            append_weakly_labeled_kml_frames(
                video_path=DEFAULT_CLIP,
                output_dir=DATASET_DIR,
                timestamps_ms=KML_VAL_TIMESTAMPS,
                timestamp_offset_ms=220_000,
                hand_quads=KML_WEAK_HAND_QUADS,
                split="val",
                variants_per_frame=1,
            )

    SETTINGS["datasets_dir"] = str(DATASET_DIR.parent)
    source_model = Path(model_path) if model_path else PROJECT_ROOT / "yolov8n.pt"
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
        plots=True,
        cache=False,
        degrees=4.0,
        translate=0.15,
        scale=0.35,
        perspective=0.0008,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.55,
        mixup=0.05,
    )
    best_model = RUNS_DIR / RUN_NAME / "weights" / "best.pt"
    if not best_model.exists():
        raise FileNotFoundError(best_model)
    print(best_model.resolve())
    return best_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train YOLO to detect each physical Mahjong tile separately."
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--train-images", type=int, default=96)
    parser.add_argument("--val-images", type=int, default=24)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--model")
    args = parser.parse_args()
    train_tile_detector(
        epochs=args.epochs,
        train_images=args.train_images,
        val_images=args.val_images,
        image_size=args.imgsz,
        batch_size=args.batch,
        device=args.device,
        regenerate=args.regenerate,
        model_path=args.model,
    )


if __name__ == "__main__":
    main()
