"""YOLO-based tile localization and classification for physical Mahjong hands."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from src.mahjong_tiles import TILE_CODE_SET, TileCandidate


DEFAULT_DETECTOR_MODEL = (
    Path(__file__).resolve().parents[1]
    / "runs"
    / "detect"
    / "week4_mahjong_tile_detector"
    / "weights"
    / "best.pt"
)
DEFAULT_MULTICLASS_DETECTOR_MODEL = (
    Path(__file__).resolve().parents[1]
    / "runs"
    / "detect"
    / "week4_mahjong_multiclass_detector"
    / "weights"
    / "best.pt"
)


@dataclass(frozen=True)
class DetectedTile:
    box: tuple[int, int, int, int]
    confidence: float
    candidate: TileCandidate
    label: str | None = None

    @property
    def center(self) -> tuple[float, float]:
        x, y, width, height = self.box
        return x + width / 2, y + height / 2


def _line_distance(
    point: tuple[float, float],
    first: tuple[float, float],
    second: tuple[float, float],
) -> float:
    direction = np.array(second, dtype=np.float32) - np.array(
        first,
        dtype=np.float32,
    )
    length = float(np.linalg.norm(direction))
    if length < 1e-6:
        return float("inf")
    relative = np.array(point, dtype=np.float32) - np.array(
        first,
        dtype=np.float32,
    )
    cross = direction[0] * relative[1] - direction[1] * relative[0]
    return float(abs(cross) / length)


def select_hand_row_detections(
    detections: Iterable[DetectedTile],
    minimum_tiles: int = 6,
    maximum_tiles: int = 14,
) -> list[DetectedTile]:
    """Select the densest roughly collinear hand row from all tile detections."""

    items = list(detections)
    if not items:
        return []

    best: list[DetectedTile] = []
    best_score = -1.0
    for first_index, first in enumerate(items):
        for second in items[first_index + 1 :]:
            x1, y1 = first.center
            x2, y2 = second.center
            if abs(x2 - x1) < 20:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if not -1.2 <= slope <= 0.35:
                continue
            median_height = float(np.median([item.box[3] for item in items]))
            tolerance = max(16.0, median_height * 0.34)
            row = [
                item
                for item in items
                if _line_distance(item.center, first.center, second.center)
                <= tolerance
            ]
            score = len(row) + 0.25 * sum(item.confidence for item in row)
            if score > best_score:
                best = row
                best_score = score
    if len(best) < minimum_tiles:
        if len(items) <= maximum_tiles:
            best = items
        else:
            best = sorted(
                items,
                key=lambda item: item.confidence,
                reverse=True,
            )[:maximum_tiles]
    if len(best) > maximum_tiles:
        best = sorted(
            best,
            key=lambda item: item.confidence,
            reverse=True,
        )[:maximum_tiles]
    return sorted(best, key=lambda item: item.center[0])


def _box_iou(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def deduplicate_tile_detections(
    detections: Iterable[DetectedTile],
) -> list[DetectedTile]:
    """Remove low-confidence duplicate boxes without merging adjacent tiles."""

    items = list(detections)
    if len(items) < 2:
        return items
    median_width = float(np.median([item.box[2] for item in items]))
    selected: list[DetectedTile] = []
    for item in sorted(items, key=lambda value: value.confidence, reverse=True):
        center_x, center_y = item.center
        duplicate = False
        for kept in selected:
            kept_x, kept_y = kept.center
            center_distance = float(
                np.hypot(center_x - kept_x, center_y - kept_y)
            )
            if (
                _box_iou(item.box, kept.box) >= 0.28
                or center_distance <= max(6.0, median_width * 0.42)
            ):
                duplicate = True
                break
        if not duplicate:
            selected.append(item)
    return selected


def normalize_detected_hand_count(
    detections: Iterable[DetectedTile],
    maximum_tiles: int = 14,
) -> list[DetectedTile]:
    """Drop a duplicate 14th box while retaining a visibly separated draw tile."""

    items = sorted(detections, key=lambda item: item.center[0])
    while len(items) > maximum_tiles:
        gaps = [
            float(
                np.hypot(
                    items[index + 1].center[0] - items[index].center[0],
                    items[index + 1].center[1] - items[index].center[1],
                )
            )
            for index in range(len(items) - 1)
        ]
        pair_index = int(np.argmin(gaps))
        remove_index = (
            pair_index
            if items[pair_index].confidence
            < items[pair_index + 1].confidence
            else pair_index + 1
        )
        items.pop(remove_index)

    if len(items) != 14:
        return items
    gaps = [
        float(
            np.hypot(
                items[index + 1].center[0] - items[index].center[0],
                items[index + 1].center[1] - items[index].center[1],
            )
        )
        for index in range(13)
    ]
    median_gap = float(np.median(gaps))
    if median_gap <= 0:
        return items
    smallest_index = int(np.argmin(gaps))
    if gaps[smallest_index] > 0.80 * median_gap:
        return items
    remove_index = (
        smallest_index
        if items[smallest_index].confidence
        < items[smallest_index + 1].confidence
        else smallest_index + 1
    )
    items.pop(remove_index)
    return items


def _normalized_tile_crop(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    output_size: tuple[int, int] = (48, 96),
) -> np.ndarray:
    x, y, width, height = box
    padding_x = max(2, round(width * 0.08))
    padding_y = max(2, round(height * 0.06))
    left = max(0, x - padding_x)
    top = max(0, y - padding_y)
    right = min(image.shape[1], x + width + padding_x)
    bottom = min(image.shape[0], y + height + padding_y)
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        return np.empty((0, 0, 3), dtype=np.uint8)
    return cv2.resize(crop, output_size, interpolation=cv2.INTER_AREA)


class MahjongTileDetector:
    """Detect physical tiles; multiclass weights also populate ``label``."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_DETECTOR_MODEL,
        confidence_threshold: float = 0.08,
        iou_threshold: float = 0.45,
        image_size: int = 640,
    ) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Mahjong tile detector not found: {path}. "
                "Train the requested YOLO detector first."
            )
        from ultralytics import YOLO

        self.model_path = path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.image_size = image_size
        self.model = YOLO(str(path))

    @staticmethod
    def _result_label(result, box) -> str | None:
        class_id = int(box.cls[0])
        names = result.names
        label = names.get(class_id) if isinstance(names, dict) else names[class_id]
        return str(label) if str(label) in TILE_CODE_SET else None

    def detect(self, player_image: np.ndarray) -> list[DetectedTile]:
        if player_image is None or player_image.size == 0:
            raise ValueError("player_image must be non-empty")
        result = self.model.predict(
            source=player_image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            imgsz=self.image_size,
            verbose=False,
        )[0]
        detections = []
        for box in result.boxes:
            left, top, right, bottom = [
                int(round(value))
                for value in box.xyxy[0].tolist()
            ]
            width = right - left
            height = bottom - top
            if width < 8 or height < 12:
                continue
            aspect = width / height
            if not 0.22 <= aspect <= 1.30:
                continue
            normalized = _normalized_tile_crop(
                player_image,
                (left, top, width, height),
            )
            if normalized.size == 0:
                continue
            detections.append(
                DetectedTile(
                    box=(left, top, width, height),
                    confidence=float(box.conf[0]),
                    candidate=TileCandidate(
                        box=(left, top, width, height),
                        image=normalized,
                    ),
                    label=self._result_label(result, box),
                )
            )
        return normalize_detected_hand_count(
            select_hand_row_detections(
                deduplicate_tile_detections(detections)
            )
        )


class MahjongMulticlassTileDetector(MahjongTileDetector):
    """YOLO detector whose 37 classes directly identify every tile."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MULTICLASS_DETECTOR_MODEL,
        confidence_threshold: float = 0.08,
        iou_threshold: float = 0.45,
        image_size: int = 640,
    ) -> None:
        super().__init__(
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            image_size=image_size,
        )
        names = self.model.names
        class_names = set(names.values() if isinstance(names, dict) else names)
        if class_names != TILE_CODE_SET:
            raise ValueError(
                "The selected YOLO model is not the required 37-class "
                "Mahjong detector."
            )


def detected_row_preview(detections: Iterable[DetectedTile]) -> np.ndarray:
    """Join independently detected tile crops for the existing review UI."""

    crops = [item.candidate.image for item in detections]
    if not crops:
        return np.zeros((96, 48, 3), dtype=np.uint8)
    return cv2.hconcat(crops)
