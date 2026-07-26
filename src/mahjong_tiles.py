"""Mahjong tile candidate detection and replaceable template recognition."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from uuid import uuid4

import cv2
import numpy as np

from src.image_io import read_image, write_image


SUITED_TILES = [
    f"{number}{suit}"
    for suit in ("m", "p", "s")
    for number in range(1, 10)
]
RED_FIVES = ["5mr", "5pr", "5sr"]
HONOR_TILES = ["E", "S", "W", "N", "P", "F", "C"]
TILE_CODES = SUITED_TILES + RED_FIVES + HONOR_TILES
TILE_CODE_SET = frozenset(TILE_CODES)


@dataclass(frozen=True)
class TileCandidate:
    """One light rectangular tile-like region inside a hand crop."""

    box: tuple[int, int, int, int]
    image: np.ndarray


def _intersection_over_union(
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


def _remove_overlapping_boxes(
    boxes: Iterable[tuple[int, int, int, int]],
    threshold: float = 0.35,
) -> list[tuple[int, int, int, int]]:
    selected: list[tuple[int, int, int, int]] = []
    for box in sorted(boxes, key=lambda value: value[2] * value[3], reverse=True):
        if all(_intersection_over_union(box, kept) < threshold for kept in selected):
            selected.append(box)
    return sorted(selected, key=lambda value: value[0])


def find_tile_candidates(hand_image: np.ndarray) -> list[TileCandidate]:
    """Find likely physical tile faces using color and rectangular shape.

    This detector intentionally stays lightweight. Its output is a reviewable set
    of crops, not a claim that every physical tile has been found.
    """

    if hand_image is None or hand_image.size == 0:
        raise ValueError("hand_image must be a non-empty image")

    hsv = cv2.cvtColor(hand_image, cv2.COLOR_BGR2HSV)
    height, width = hand_image.shape[:2]
    image_area = height * width

    light_mask = cv2.inRange(
        hsv,
        np.array([0, 0, 85], dtype=np.uint8),
        np.array([179, 175, 255], dtype=np.uint8),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    light_mask = cv2.morphologyEx(light_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    light_mask = cv2.morphologyEx(light_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(
        light_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, candidate_width, candidate_height = cv2.boundingRect(contour)
        area_ratio = candidate_width * candidate_height / image_area
        aspect_ratio = candidate_width / candidate_height
        if (
            0.0008 <= area_ratio <= 0.12
            and candidate_width >= 8
            and candidate_height >= 12
            and 0.25 <= aspect_ratio <= 1.45
        ):
            boxes.append((x, y, candidate_width, candidate_height))

    candidates = []
    for x, y, candidate_width, candidate_height in _remove_overlapping_boxes(boxes):
        crop = hand_image[y : y + candidate_height, x : x + candidate_width].copy()
        candidates.append(
            TileCandidate(
                box=(x, y, candidate_width, candidate_height),
                image=crop,
            )
        )
    return candidates


def split_tile_grid(
    hand_image: np.ndarray,
    columns: int = 14,
) -> list[TileCandidate]:
    """Split a manually tightened hand-row crop into equal reviewable slots.

    Physical tiles often touch each other, so contour detection cannot separate
    them. This deterministic fallback lets the user tighten the ROI and cut the
    row one slot at a time for template collection.
    """

    if hand_image is None or hand_image.size == 0:
        raise ValueError("hand_image must be a non-empty image")
    if columns < 1:
        raise ValueError("columns must be at least 1")
    height, width = hand_image.shape[:2]
    if columns > width:
        raise ValueError("columns cannot exceed image width")

    edges = np.linspace(0, width, columns + 1, dtype=int)
    candidates = []
    for index in range(columns):
        x0 = int(edges[index])
        x1 = int(edges[index + 1])
        candidates.append(
            TileCandidate(
                box=(x0, 0, x1 - x0, height),
                image=hand_image[:, x0:x1].copy(),
            )
        )
    return candidates


def draw_tile_candidates(
    hand_image: np.ndarray,
    candidates: Iterable[TileCandidate],
) -> np.ndarray:
    """Draw candidate boxes for UI preview."""

    preview = hand_image.copy()
    for index, candidate in enumerate(candidates, start=1):
        x, y, width, height = candidate.box
        cv2.rectangle(preview, (x, y), (x + width, y + height), (0, 255, 0), 2)
        cv2.putText(
            preview,
            str(index),
            (x, max(14, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return preview


class TemplateTileRecognizer:
    """Recognize tile crops from user-supplied examples.

    Templates live at ``root/<tile-code>/*.png``. A later learned model can
    replace this class without changing the video or paifu modules.
    """

    def __init__(
        self,
        template_root: str | Path,
        confidence_threshold: float = 0.72,
        normalized_size: tuple[int, int] = (48, 64),
    ) -> None:
        self.template_root = Path(template_root)
        self.confidence_threshold = confidence_threshold
        self.normalized_size = normalized_size
        self._templates: dict[str, list[np.ndarray]] = {}
        self.reload()

    def _normalize(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("tile image must be non-empty")
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        resized = cv2.resize(gray, self.normalized_size, interpolation=cv2.INTER_AREA)
        return cv2.equalizeHist(resized)

    def reload(self) -> None:
        self._templates = {}
        if not self.template_root.exists():
            return
        for label_dir in self.template_root.iterdir():
            if not label_dir.is_dir() or label_dir.name not in TILE_CODE_SET:
                continue
            templates = []
            for image_path in sorted(label_dir.glob("*")):
                image = read_image(image_path)
                if image is not None:
                    templates.append(self._normalize(image))
            if templates:
                self._templates[label_dir.name] = templates

    def recognize(self, image: np.ndarray) -> tuple[str, float]:
        normalized = self._normalize(image)
        best_label = "?"
        best_score = 0.0
        for label, templates in self._templates.items():
            for template in templates:
                score = float(
                    cv2.matchTemplate(
                        normalized,
                        template,
                        cv2.TM_CCOEFF_NORMED,
                    )[0, 0]
                )
                if score > best_score:
                    best_label = label
                    best_score = score
        if best_score < self.confidence_threshold:
            return "?", max(0.0, best_score)
        return best_label, best_score

    def recognize_many(
        self,
        candidates: Iterable[TileCandidate],
    ) -> tuple[list[str], float]:
        predictions = [self.recognize(candidate.image) for candidate in candidates]
        if not predictions:
            return [], 0.0
        labels = [label for label, _ in predictions]
        confidence = sum(score for _, score in predictions) / len(predictions)
        return labels, confidence

    def save_template(self, label: str, image: np.ndarray) -> Path:
        if label not in TILE_CODE_SET:
            raise ValueError(f"unsupported tile code: {label}")
        label_dir = self.template_root / label
        label_dir.mkdir(parents=True, exist_ok=True)
        image_path = label_dir / f"{uuid4().hex}.png"
        if not write_image(image_path, image):
            raise OSError(f"failed to save template: {image_path}")
        self.reload()
        return image_path
