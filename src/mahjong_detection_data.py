"""Synthetic data for one-tile-at-a-time Mahjong detection and recognition."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from src.image_io import read_image, write_image
from src.mahjong_assets import REFERENCE_ASSETS, _composite_reference_tile
from src.mahjong_tiles import TILE_CODES
from src.mahjong_video import split_four_players


def _extract_light_tile_sprite(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract a light physical tile face and its mask from a green background."""

    if image is None or image.size == 0:
        return None
    color = image[:, :, :3] if image.ndim == 3 else cv2.cvtColor(
        image,
        cv2.COLOR_GRAY2BGR,
    )
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array([0, 0, 75], dtype=np.uint8),
        np.array([179, 185, 255], dtype=np.uint8),
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
        iterations=2,
    )
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    x, y, width, height = cv2.boundingRect(contour)
    if width < 8 or height < 12:
        return None
    padding = 2
    left = max(0, x - padding)
    top = max(0, y - padding)
    right = min(color.shape[1], x + width + padding)
    bottom = min(color.shape[0], y + height + padding)
    sprite = color[top:bottom, left:right].copy()
    sprite_mask = mask[top:bottom, left:right].copy()
    return sprite, sprite_mask


def load_detection_sprites(
    reference_dir: str | Path,
    real_row_images: Iterable[str | Path] = (),
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Load public artwork plus optional real, unlabeled hand-row tile crops."""

    rng = np.random.default_rng(seed)
    reference_root = Path(reference_dir)
    sprites: list[tuple[np.ndarray, np.ndarray]] = []
    for tile_code in REFERENCE_ASSETS:
        path = reference_root / f"{tile_code}.png"
        if not path.exists():
            continue
        for _ in range(2):
            extracted = _extract_light_tile_sprite(
                _composite_reference_tile(path, rng)
            )
            if extracted is not None:
                sprites.append(extracted)

    for row_path in real_row_images:
        row = read_image(row_path)
        if row is None:
            continue
        height, width = row.shape[:2]
        if height % 4 == 0 and width / (height / 4) > 4:
            rows = [row[index * height // 4 : (index + 1) * height // 4] for index in range(4)]
        else:
            rows = [row]
        for hand_row in rows:
            edges = np.linspace(0, hand_row.shape[1], 14, dtype=int)
            for index in range(13):
                crop = hand_row[:, edges[index] : edges[index + 1]]
                extracted = _extract_light_tile_sprite(crop)
                if extracted is not None:
                    sprites.append(extracted)
    if not sprites:
        raise ValueError("no tile sprites could be loaded")
    return sprites


def load_labeled_detection_sprites(
    reference_dir: str | Path,
    variants_per_class: int = 4,
    seed: int = 42,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Load synthetic physical-look sprites while preserving tile classes."""

    if variants_per_class < 1:
        raise ValueError("variants_per_class must be positive")
    rng = np.random.default_rng(seed)
    reference_root = Path(reference_dir)
    sprites: list[tuple[str, np.ndarray, np.ndarray]] = []
    for tile_code in TILE_CODES:
        path = reference_root / f"{tile_code}.png"
        if not path.exists():
            raise FileNotFoundError(path)
        for _ in range(variants_per_class):
            extracted = _extract_light_tile_sprite(
                _composite_reference_tile(path, rng)
            )
            if extracted is not None:
                sprite, sprite_mask = extracted
                sprites.append((tile_code, sprite, sprite_mask))
    if not sprites:
        raise ValueError("no labeled tile sprites could be loaded")
    return sprites


def _random_table_background(
    width: int,
    height: int,
    rng: np.random.Generator,
) -> np.ndarray:
    base = np.array(
        [
            rng.integers(28, 65),
            rng.integers(92, 150),
            rng.integers(35, 80),
        ],
        dtype=np.float32,
    )
    canvas = np.empty((height, width, 3), dtype=np.float32)
    canvas[:] = base
    vertical = np.linspace(
        rng.uniform(-18, 8),
        rng.uniform(-8, 20),
        height,
        dtype=np.float32,
    )[:, None, None]
    horizontal = np.linspace(
        rng.uniform(-10, 10),
        rng.uniform(-10, 10),
        width,
        dtype=np.float32,
    )[None, :, None]
    canvas += vertical + horizontal
    noise = rng.normal(0, 3.0, canvas.shape).astype(np.float32)
    return np.clip(canvas + noise, 0, 255).astype(np.uint8)


def _warp_sprite(
    canvas: np.ndarray,
    sprite: np.ndarray,
    sprite_mask: np.ndarray,
    destination: np.ndarray,
) -> None:
    source = np.float32(
        [
            [0, 0],
            [sprite.shape[1] - 1, 0],
            [sprite.shape[1] - 1, sprite.shape[0] - 1],
            [0, sprite.shape[0] - 1],
        ]
    )
    transform = cv2.getPerspectiveTransform(source, destination.astype(np.float32))
    size = (canvas.shape[1], canvas.shape[0])
    warped = cv2.warpPerspective(
        sprite,
        transform,
        size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    warped_mask = cv2.warpPerspective(
        sprite_mask,
        transform,
        size,
        flags=cv2.INTER_LINEAR,
    )
    alpha = (warped_mask.astype(np.float32) / 255.0)[:, :, None]
    canvas[:] = (
        warped.astype(np.float32) * alpha
        + canvas.astype(np.float32) * (1.0 - alpha)
    ).astype(np.uint8)


def render_detection_scene(
    sprites: list[tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
    width: int = 960,
    height: int = 540,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Render a variable-position physical hand row with exact tile boxes."""

    canvas = _random_table_background(width, height, rng)
    tile_count = int(rng.integers(10, 15))
    start = np.array(
        [
            rng.uniform(0.04, 0.18) * width,
            rng.uniform(0.48, 0.72) * height,
        ],
        dtype=np.float32,
    )
    end = np.array(
        [
            rng.uniform(0.82, 0.97) * width,
            rng.uniform(0.20, 0.43) * height,
        ],
        dtype=np.float32,
    )
    direction = end - start
    row_length = float(np.linalg.norm(direction))
    unit = direction / max(row_length, 1.0)
    perpendicular = np.array([-unit[1], unit[0]], dtype=np.float32)
    step = row_length / tile_count
    boxes: list[tuple[int, int, int, int]] = []

    for index in range(tile_count):
        sprite, sprite_mask = sprites[int(rng.integers(0, len(sprites)))]
        top_left = start + unit * (index * step)
        top_left += rng.normal(0, 1.8, 2).astype(np.float32)
        tile_width = step * rng.uniform(0.87, 0.98)
        tile_height = tile_width * rng.uniform(1.55, 2.05)
        top_right = top_left + unit * tile_width
        bottom_left = top_left + perpendicular * tile_height
        bottom_right = top_right + perpendicular * tile_height
        destination = np.float32(
            [top_left, top_right, bottom_right, bottom_left]
        )
        destination += rng.normal(0, 1.5, destination.shape).astype(np.float32)
        _warp_sprite(canvas, sprite, sprite_mask, destination)

        left = max(0, int(np.floor(destination[:, 0].min())))
        top = max(0, int(np.floor(destination[:, 1].min())))
        right = min(width - 1, int(np.ceil(destination[:, 0].max())))
        bottom = min(height - 1, int(np.ceil(destination[:, 1].max())))
        if right - left >= 8 and bottom - top >= 12:
            boxes.append((left, top, right, bottom))

    if rng.random() < 0.38 and boxes:
        first = int(rng.integers(max(0, len(boxes) - 4), len(boxes)))
        left, top, right, bottom = boxes[first]
        hand_color = tuple(int(value) for value in rng.integers(85, 205, 3))
        center = (right + rng.integers(8, 30), bottom - rng.integers(0, 18))
        axes = (
            int(rng.integers(35, 85)),
            int(rng.integers(18, 45)),
        )
        cv2.ellipse(canvas, center, axes, rng.uniform(-25, 25), 0, 360, hand_color, -1)

    if rng.random() < 0.55:
        canvas = cv2.GaussianBlur(canvas, (3, 3), rng.uniform(0.3, 1.1))
    if rng.random() < 0.35:
        kernel_size = int(rng.choice([3, 5, 7]))
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        kernel[kernel_size // 2] = 1.0 / kernel_size
        canvas = cv2.filter2D(canvas, -1, kernel)
    alpha = float(rng.uniform(0.78, 1.24))
    beta = float(rng.uniform(-24, 24))
    canvas = cv2.convertScaleAbs(canvas, alpha=alpha, beta=beta)
    return canvas, boxes


def render_multiclass_detection_scene(
    sprites: list[tuple[str, np.ndarray, np.ndarray]],
    rng: np.random.Generator,
    width: int = 960,
    height: int = 540,
) -> tuple[np.ndarray, list[tuple[int, tuple[int, int, int, int]]]]:
    """Render a hand row whose YOLO boxes retain all 37 tile classes."""

    if not sprites:
        raise ValueError("sprites must not be empty")
    class_ids = {tile_code: index for index, tile_code in enumerate(TILE_CODES)}
    canvas = _random_table_background(width, height, rng)
    tile_count = int(rng.integers(10, 15))
    start = np.array(
        [
            rng.uniform(0.04, 0.18) * width,
            rng.uniform(0.48, 0.72) * height,
        ],
        dtype=np.float32,
    )
    end = np.array(
        [
            rng.uniform(0.82, 0.97) * width,
            rng.uniform(0.20, 0.43) * height,
        ],
        dtype=np.float32,
    )
    direction = end - start
    row_length = float(np.linalg.norm(direction))
    unit = direction / max(row_length, 1.0)
    perpendicular = np.array([-unit[1], unit[0]], dtype=np.float32)
    step = row_length / tile_count
    labels: list[tuple[int, tuple[int, int, int, int]]] = []

    for index in range(tile_count):
        tile_code, sprite, sprite_mask = sprites[
            int(rng.integers(0, len(sprites)))
        ]
        top_left = start + unit * (index * step)
        top_left += rng.normal(0, 1.8, 2).astype(np.float32)
        tile_width = step * rng.uniform(0.87, 0.98)
        tile_height = tile_width * rng.uniform(1.55, 2.05)
        top_right = top_left + unit * tile_width
        bottom_left = top_left + perpendicular * tile_height
        bottom_right = top_right + perpendicular * tile_height
        destination = np.float32(
            [top_left, top_right, bottom_right, bottom_left]
        )
        destination += rng.normal(0, 1.5, destination.shape).astype(np.float32)
        _warp_sprite(canvas, sprite, sprite_mask, destination)

        left = max(0, int(np.floor(destination[:, 0].min())))
        top = max(0, int(np.floor(destination[:, 1].min())))
        right = min(width - 1, int(np.ceil(destination[:, 0].max())))
        bottom = min(height - 1, int(np.ceil(destination[:, 1].max())))
        if right - left >= 8 and bottom - top >= 12:
            labels.append(
                (
                    class_ids[tile_code],
                    (left, top, right, bottom),
                )
            )

    if rng.random() < 0.38 and labels:
        first = int(rng.integers(max(0, len(labels) - 4), len(labels)))
        _, (left, top, right, bottom) = labels[first]
        hand_color = tuple(int(value) for value in rng.integers(85, 205, 3))
        center = (right + rng.integers(8, 30), bottom - rng.integers(0, 18))
        axes = (
            int(rng.integers(35, 85)),
            int(rng.integers(18, 45)),
        )
        cv2.ellipse(
            canvas,
            center,
            axes,
            rng.uniform(-25, 25),
            0,
            360,
            hand_color,
            -1,
        )

    if rng.random() < 0.55:
        canvas = cv2.GaussianBlur(canvas, (3, 3), rng.uniform(0.3, 1.1))
    if rng.random() < 0.35:
        kernel_size = int(rng.choice([3, 5, 7]))
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        kernel[kernel_size // 2] = 1.0 / kernel_size
        canvas = cv2.filter2D(canvas, -1, kernel)
    alpha = float(rng.uniform(0.78, 1.24))
    beta = float(rng.uniform(-24, 24))
    canvas = cv2.convertScaleAbs(canvas, alpha=alpha, beta=beta)
    return canvas, labels


def _write_yolo_label(
    path: Path,
    boxes: Iterable[tuple[int, int, int, int]],
    width: int,
    height: int,
) -> None:
    lines = []
    for left, top, right, bottom in boxes:
        center_x = ((left + right) / 2) / width
        center_y = ((top + bottom) / 2) / height
        box_width = (right - left) / width
        box_height = (bottom - top) / height
        lines.append(
            f"0 {center_x:.6f} {center_y:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_multiclass_yolo_label(
    path: Path,
    labels: Iterable[tuple[int, tuple[int, int, int, int]]],
    width: int,
    height: int,
) -> None:
    lines = []
    for class_id, (left, top, right, bottom) in labels:
        center_x = ((left + right) / 2) / width
        center_y = ((top + bottom) / 2) / height
        box_width = (right - left) / width
        box_height = (bottom - top) / height
        lines.append(
            f"{class_id} {center_x:.6f} {center_y:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _quad_slot_boxes(
    points: tuple[
        tuple[int, int],
        tuple[int, int],
        tuple[int, int],
        tuple[int, int],
    ],
    tile_count: int = 13,
) -> list[tuple[int, int, int, int]]:
    """Convert one manually reviewed hand-row quadrilateral into box labels."""

    top_left, top_right, bottom_right, bottom_left = [
        np.array(point, dtype=np.float32) for point in points
    ]
    boxes = []
    for index in range(tile_count):
        start = index / tile_count
        end = (index + 1) / tile_count
        corners = np.float32(
            [
                top_left * (1 - start) + top_right * start,
                top_left * (1 - end) + top_right * end,
                bottom_left * (1 - end) + bottom_right * end,
                bottom_left * (1 - start) + bottom_right * start,
            ]
        )
        left = int(np.floor(corners[:, 0].min()))
        top = int(np.floor(corners[:, 1].min()))
        right = int(np.ceil(corners[:, 0].max()))
        bottom = int(np.ceil(corners[:, 1].max()))
        boxes.append((left, top, right, bottom))
    return boxes


def append_weakly_labeled_kml_frames(
    video_path: str | Path,
    output_dir: str | Path,
    timestamps_ms: Iterable[int],
    timestamp_offset_ms: int,
    hand_quads: dict[
        int,
        tuple[
            tuple[int, int],
            tuple[int, int],
            tuple[int, int],
            tuple[int, int],
        ],
    ],
    split: str = "train",
    variants_per_frame: int = 1,
) -> int:
    """Add reviewed real frames; runtime detection does not use these quads."""

    if set(hand_quads) != {0, 1, 2, 3}:
        raise ValueError("hand_quads must define views 0, 1, 2 and 3")
    if variants_per_frame < 1:
        raise ValueError("variants_per_frame must be positive")
    destination = Path(output_dir)
    image_dir = destination / "images" / split
    label_dir = destination / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    written = 0
    for source_timestamp in timestamps_ms:
        clip_timestamp = int(source_timestamp) - int(timestamp_offset_ms)
        if clip_timestamp < 0:
            continue
        capture.set(cv2.CAP_PROP_POS_MSEC, clip_timestamp)
        success, frame = capture.read()
        if not success:
            continue
        players = split_four_players(frame)
        for view in range(4):
            image = players[view]
            boxes = _quad_slot_boxes(hand_quads[view])
            variants = [image]
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lightness, channel_a, channel_b = cv2.split(lab)
            contrast = cv2.cvtColor(
                cv2.merge(
                    (
                        cv2.createCLAHE(2.0, (8, 8)).apply(lightness),
                        channel_a,
                        channel_b,
                    )
                ),
                cv2.COLOR_LAB2BGR,
            )
            variants.append(contrast)
            blurred = cv2.GaussianBlur(image, (0, 0), 1.1)
            variants.append(cv2.addWeighted(image, 1.6, blurred, -0.6, 0))
            variants.append(cv2.GaussianBlur(image, (3, 3), 0.7))
            for variant_index, variant in enumerate(
                variants[:variants_per_frame]
            ):
                stem = (
                    f"real_{int(source_timestamp):06d}_v{view}_"
                    f"a{variant_index}"
                )
                if not write_image(image_dir / f"{stem}.jpg", variant):
                    raise OSError(f"failed to write real frame {stem}")
                _write_yolo_label(
                    label_dir / f"{stem}.txt",
                    boxes,
                    width=variant.shape[1],
                    height=variant.shape[0],
                )
                written += 1
    capture.release()
    return written


def generate_tile_detection_dataset(
    reference_dir: str | Path,
    output_dir: str | Path,
    train_images: int = 96,
    val_images: int = 24,
    real_row_images: Iterable[str | Path] = (),
    seed: int = 42,
) -> Path:
    """Generate a one-class YOLO dataset for individual physical tiles."""

    if train_images < 1 or val_images < 1:
        raise ValueError("train_images and val_images must be positive")
    destination = Path(output_dir)
    sprites = load_detection_sprites(
        reference_dir,
        real_row_images=real_row_images,
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    for split, count in (("train", train_images), ("val", val_images)):
        image_dir = destination / "images" / split
        label_dir = destination / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image, boxes = render_detection_scene(sprites, rng)
            image_path = image_dir / f"{index:05d}.jpg"
            label_path = label_dir / f"{index:05d}.txt"
            if not write_image(image_path, image):
                raise OSError(f"failed to write {image_path}")
            _write_yolo_label(
                label_path,
                boxes,
                width=image.shape[1],
                height=image.shape[0],
            )

    data_yaml = destination / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {destination.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: mahjong_tile",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return data_yaml


def generate_multiclass_tile_detection_dataset(
    reference_dir: str | Path,
    output_dir: str | Path,
    train_images: int = 320,
    val_images: int = 80,
    seed: int = 42,
) -> Path:
    """Generate a 37-class YOLO dataset: every box includes its tile code."""

    if train_images < 1 or val_images < 1:
        raise ValueError("train_images and val_images must be positive")
    destination = Path(output_dir)
    sprites = load_labeled_detection_sprites(reference_dir, seed=seed)
    rng = np.random.default_rng(seed)
    for split, count in (("train", train_images), ("val", val_images)):
        image_dir = destination / "images" / split
        label_dir = destination / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image, labels = render_multiclass_detection_scene(sprites, rng)
            image_path = image_dir / f"{index:05d}.jpg"
            label_path = label_dir / f"{index:05d}.txt"
            if not write_image(image_path, image):
                raise OSError(f"failed to write {image_path}")
            _write_multiclass_yolo_label(
                label_path,
                labels,
                width=image.shape[1],
                height=image.shape[0],
            )

    names = [
        f'  {index}: "{tile_code}"'
        for index, tile_code in enumerate(TILE_CODES)
    ]
    data_yaml = destination / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {destination.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                *names,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return data_yaml
