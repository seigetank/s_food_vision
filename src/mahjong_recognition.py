"""Learned Mahjong-tile classification and discard-change helpers."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from src.mahjong_tiles import TemplateTileRecognizer, TileCandidate
from src.mahjong_video import split_four_players


HF_MODEL_REPOSITORY = "krmin/mahjong_vision"
HF_MODEL_SUBFOLDER = "vision_transformer_local"
DEFAULT_LOCAL_TEMPLATE_ROOT = (
    Path(__file__).resolve().parents[1] / "data" / "mahjong_templates"
)

HF_TO_MJAI = {
    **{f"{number}b": f"{number}s" for number in range(1, 10)},
    **{f"{number}n": f"{number}m" for number in range(1, 10)},
    **{f"{number}p": f"{number}p" for number in range(1, 10)},
    "ew": "E",
    "sw": "S",
    "ww": "W",
    "nw": "N",
    "wd": "P",
    "gd": "F",
    "rd": "C",
}


KML_DISCARD_ROIS = {
    0: (0.00, 0.06, 0.37, 0.43),
    1: (0.00, 0.12, 0.32, 0.54),
    2: (0.00, 0.00, 0.32, 0.41),
    3: (0.00, 0.10, 0.34, 0.50),
}


@dataclass(frozen=True)
class TilePrediction:
    label: str
    confidence: float
    alternatives: tuple[tuple[str, float], ...] = ()


@dataclass
class RecognizedHand:
    view: int
    row_image: np.ndarray
    candidates: list[TileCandidate]
    predictions: list[TilePrediction]
    visibility: float

    @property
    def tiles(self) -> list[str]:
        return [prediction.label for prediction in self.predictions]

    @property
    def confidence(self) -> float:
        if not self.predictions:
            return 0.0
        return sum(prediction.confidence for prediction in self.predictions) / len(
            self.predictions
        )


@dataclass(frozen=True)
class DiscardChange:
    view: int
    score: float
    candidate: TileCandidate | None


def build_tile_inference_variants(image: np.ndarray) -> list[np.ndarray]:
    """Create deterministic physical-tile variants for test-time augmentation.

    The source classifier was trained on clean digital tiles. KML crops vary in
    exposure, local contrast, focus and horizontal alignment, so each crop is
    inferred in several harmless forms and the class probabilities are averaged.
    Flips and large rotations are intentionally excluded because they can change
    the meaning of directional and numbered tile marks.
    """

    if image is None or image.size == 0:
        raise ValueError("tile image must be non-empty")
    if image.ndim == 2:
        source = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        source = image

    lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    contrast = cv2.cvtColor(
        cv2.merge((clahe.apply(lightness), channel_a, channel_b)),
        cv2.COLOR_LAB2BGR,
    )

    blurred = cv2.GaussianBlur(source, (0, 0), 1.0)
    sharpened = cv2.addWeighted(source, 1.55, blurred, -0.55, 0)

    gamma_dark = cv2.LUT(
        source,
        np.array(
            [round(255 * ((value / 255) ** 1.18)) for value in range(256)],
            dtype=np.uint8,
        ),
    )
    gamma_light = cv2.LUT(
        source,
        np.array(
            [round(255 * ((value / 255) ** 0.82)) for value in range(256)],
            dtype=np.uint8,
        ),
    )

    height, width = source.shape[:2]
    shift = max(1, round(width * 0.035))
    shifted_left = cv2.warpAffine(
        source,
        np.float32([[1, 0, -shift], [0, 1, 0]]),
        (width, height),
        borderMode=cv2.BORDER_REPLICATE,
    )
    shifted_right = cv2.warpAffine(
        source,
        np.float32([[1, 0, shift], [0, 1, 0]]),
        (width, height),
        borderMode=cv2.BORDER_REPLICATE,
    )
    return [
        source.copy(),
        contrast,
        sharpened,
        gamma_dark,
        gamma_light,
        shifted_left,
        shifted_right,
    ]


def tile_ink_ratio(image: np.ndarray) -> float:
    """Estimate how much non-background ink exists on the inner tile face.

    This is mainly used to prevent a visibly marked physical tile from being
    classified as the blank white dragon (``P``), a common domain-shift error.
    """

    if image is None or image.size == 0:
        return 0.0
    if image.ndim == 2:
        working = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        working = image
    height, width = working.shape[:2]
    y_margin = max(1, round(height * 0.08))
    x_margin = max(1, round(width * 0.12))
    inner = working[
        y_margin : max(y_margin + 1, height - y_margin),
        x_margin : max(x_margin + 1, width - x_margin),
    ]
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    red = ((hue <= 12) | (hue >= 168)) & (saturation >= 65) & (value <= 245)
    dark = value <= 145
    green_table = (hue >= 32) & (hue <= 95) & (saturation >= 85)
    ink = (red | dark) & ~green_table
    return float(np.mean(ink))


def tile_crop_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Return a lighting-tolerant similarity score for two rectified tile crops."""

    if (
        first is None
        or second is None
        or first.size == 0
        or second.size == 0
    ):
        return 0.0

    def normalized_gray(image: np.ndarray) -> np.ndarray:
        gray = (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.ndim == 3
            else image
        )
        resized = cv2.resize(gray, (32, 64), interpolation=cv2.INTER_AREA)
        return cv2.createCLAHE(2.0, (4, 4)).apply(resized)

    first_gray = normalized_gray(first)
    second_gray = normalized_gray(second)
    absolute_difference = float(
        1.0
        - np.mean(
            np.abs(first_gray.astype(np.float32) - second_gray.astype(np.float32))
        )
        / 255.0
    )
    if float(np.std(first_gray)) < 1.0 or float(np.std(second_gray)) < 1.0:
        intensity = absolute_difference
    else:
        intensity = float(
            cv2.matchTemplate(
                first_gray,
                second_gray,
                cv2.TM_CCOEFF_NORMED,
            )[0, 0]
        )
    first_edges = cv2.Canny(first_gray, 55, 145)
    second_edges = cv2.Canny(second_gray, 55, 145)
    edge_union = np.count_nonzero((first_edges > 0) | (second_edges > 0))
    edge_overlap = np.count_nonzero((first_edges > 0) & (second_edges > 0))
    edge_score = edge_overlap / edge_union if edge_union else 1.0
    return float(
        np.clip(
            0.57 * max(0.0, intensity)
            + 0.18 * absolute_difference
            + 0.25 * edge_score,
            0,
            1,
        )
    )


def temporal_consensus_predictions(
    prediction_frames: Sequence[Sequence[TilePrediction]],
    candidate_frames: Sequence[Sequence[TileCandidate]],
    radius: int = 2,
    similarity_threshold: float = 0.72,
    low_confidence_threshold: float = 0.22,
    minimum_support: int = 2,
) -> list[list[TilePrediction]]:
    """Stabilize low-confidence labels using visually matching nearby frames.

    Votes only cross frames when the crop at the same hand position is visually
    similar. This retains real draw/discard changes while reusing repeated views
    of a tile that was blurred or poorly exposed in one selected frame.
    """

    if len(prediction_frames) != len(candidate_frames):
        raise ValueError("prediction_frames and candidate_frames must align")
    if radius < 0:
        raise ValueError("radius cannot be negative")

    stabilized = [list(frame) for frame in prediction_frames]
    for frame_index, (predictions, candidates) in enumerate(
        zip(prediction_frames, candidate_frames)
    ):
        if len(predictions) != len(candidates):
            raise ValueError("each prediction frame must align with its candidates")
        for tile_index, current in enumerate(predictions):
            weights: defaultdict[str, float] = defaultdict(float)
            support: Counter[str] = Counter()
            for neighbor_index in range(
                max(0, frame_index - radius),
                min(len(prediction_frames), frame_index + radius + 1),
            ):
                neighbor_predictions = prediction_frames[neighbor_index]
                neighbor_candidates = candidate_frames[neighbor_index]
                if (
                    tile_index >= len(neighbor_predictions)
                    or tile_index >= len(neighbor_candidates)
                ):
                    continue
                neighbor = neighbor_predictions[tile_index]
                if neighbor.label == "?":
                    continue
                similarity = (
                    1.0
                    if neighbor_index == frame_index
                    else tile_crop_similarity(
                        candidates[tile_index].image,
                        neighbor_candidates[tile_index].image,
                    )
                )
                if similarity < similarity_threshold:
                    continue
                weight = max(0.01, neighbor.confidence) * similarity
                weights[neighbor.label] += weight
                support[neighbor.label] += 1

            if not weights:
                continue
            ranked = sorted(weights.items(), key=lambda item: item[1], reverse=True)
            consensus_label, consensus_weight = ranked[0]
            total_weight = sum(weights.values())
            dominance = consensus_weight / total_weight if total_weight else 0.0
            can_replace = (
                current.label == consensus_label
                or current.label == "?"
                or current.confidence < low_confidence_threshold
            )
            if (
                support[consensus_label] < minimum_support
                or dominance < 0.60
                or not can_replace
            ):
                continue

            consensus_confidence = min(
                0.98,
                max(
                    current.confidence if current.label == consensus_label else 0.0,
                    consensus_weight / support[consensus_label],
                ),
            )
            alternatives = [
                item
                for item in current.alternatives
                if item[0] != consensus_label
            ]
            if current.label not in {"?", consensus_label}:
                alternatives.insert(0, (current.label, current.confidence))
            stabilized[frame_index][tile_index] = TilePrediction(
                label=consensus_label,
                confidence=consensus_confidence,
                alternatives=tuple(alternatives[:4]),
            )
    return stabilized


def blend_local_template_prediction(
    model_prediction: TilePrediction,
    template_label: str,
    template_confidence: float,
) -> TilePrediction:
    """Blend a reviewed local crop with the generic model conservatively."""

    if template_label == "?" or template_confidence < 0.78:
        return model_prediction
    if template_label == model_prediction.label:
        return TilePrediction(
            label=model_prediction.label,
            confidence=min(
                0.99,
                max(
                    model_prediction.confidence,
                    0.55 * template_confidence
                    + 0.45 * model_prediction.confidence,
                ),
            ),
            alternatives=model_prediction.alternatives,
        )
    if template_confidence < 0.88 or model_prediction.confidence >= 0.45:
        return model_prediction
    alternatives = [
        (model_prediction.label, model_prediction.confidence),
        *model_prediction.alternatives,
    ]
    return TilePrediction(
        label=template_label,
        confidence=min(0.99, template_confidence),
        alternatives=tuple(
            item for item in alternatives if item[0] != template_label
        )[:4],
    )


def _base_tile(label: str) -> str:
    if label in {"5mr", "5pr", "5sr"}:
        return label[:2]
    return label


def enforce_four_copy_limit(
    predictions: Iterable[TilePrediction],
) -> list[TilePrediction]:
    """Use model alternatives to avoid impossible five-copy hand predictions."""

    output = list(predictions)
    while True:
        counts = Counter(_base_tile(item.label) for item in output if item.label != "?")
        overfull = {label for label, count in counts.items() if count > 4}
        if not overfull:
            return output

        changed = False
        for over_label in overfull:
            indices = [
                index
                for index, item in enumerate(output)
                if _base_tile(item.label) == over_label
            ]
            indices.sort(key=lambda index: output[index].confidence)
            for index in indices[: counts[over_label] - 4]:
                current = output[index]
                replacement = next(
                    (
                        (label, score)
                        for label, score in current.alternatives
                        if counts[_base_tile(label)] < 4
                    ),
                    None,
                )
                if replacement is None:
                    output[index] = TilePrediction(
                        label="?",
                        confidence=0.0,
                        alternatives=current.alternatives,
                    )
                else:
                    label, score = replacement
                    counts[over_label] -= 1
                    counts[_base_tile(label)] += 1
                    output[index] = TilePrediction(
                        label=label,
                        confidence=score,
                        alternatives=current.alternatives,
                    )
                changed = True
        if not changed:
            return output


class HuggingFaceTileRecognizer:
    """Apache-2.0 ViT classifier adapted to MJAI tile notation."""

    def __init__(
        self,
        model_root: str | Path | None = None,
        confidence_threshold: float = 0.06,
        top_k: int = 5,
        enable_tta: bool = True,
        local_template_root: str | Path | None = DEFAULT_LOCAL_TEMPLATE_ROOT,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.top_k = top_k
        self.enable_tta = enable_tta
        self.local_template_recognizer = (
            TemplateTileRecognizer(
                local_template_root,
                confidence_threshold=0.78,
            )
            if local_template_root is not None
            else None
        )
        self.model_root = Path(model_root) if model_root else self._download_model()
        self._load_model()

    @staticmethod
    def _download_model() -> Path:
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(
            HF_MODEL_REPOSITORY,
            allow_patterns=[f"{HF_MODEL_SUBFOLDER}/*"],
        )
        return Path(snapshot) / HF_MODEL_SUBFOLDER

    def _load_model(self) -> None:
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.processor = AutoImageProcessor.from_pretrained(
            self.model_root,
            use_fast=True,
        )
        self.model = AutoModelForImageClassification.from_pretrained(self.model_root)
        self.model.eval()

    @staticmethod
    def _red_five(label: str, image: np.ndarray) -> str:
        if label not in {"5m", "5p", "5s"}:
            return label
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        red = (
            ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170))
            & (hsv[:, :, 1] >= 90)
            & (hsv[:, :, 2] >= 80)
        )
        if float(np.mean(red)) >= 0.055:
            return f"{label}r"
        return label

    def recognize_many(
        self,
        candidates: Iterable[TileCandidate],
        batch_size: int = 64,
    ) -> list[TilePrediction]:
        import torch
        from PIL import Image

        candidate_list = list(candidates)
        predictions = []
        variant_count = 7 if self.enable_tta else 1
        candidates_per_batch = max(1, batch_size // variant_count)
        for start in range(0, len(candidate_list), candidates_per_batch):
            batch = candidate_list[start : start + candidates_per_batch]
            variant_groups = [
                build_tile_inference_variants(item.image)
                if self.enable_tta
                else [item.image]
                for item in batch
            ]
            images = [
                Image.fromarray(cv2.cvtColor(variant, cv2.COLOR_BGR2RGB))
                for variants in variant_groups
                for variant in variants
            ]
            inputs = self.processor(images=images, return_tensors="pt")
            with torch.inference_mode():
                variant_probabilities = self.model(**inputs).logits.softmax(dim=-1)
            probabilities = variant_probabilities.reshape(
                len(batch),
                variant_count,
                -1,
            ).mean(dim=1)

            white_dragon_indices = [
                index
                for index in range(probabilities.shape[-1])
                if HF_TO_MJAI.get(self.model.config.id2label[index], "?") == "P"
            ]
            for row_index, candidate in enumerate(batch):
                if tile_ink_ratio(candidate.image) >= 0.055:
                    probabilities[row_index, white_dragon_indices] = (
                        probabilities[row_index, white_dragon_indices] * 0.08
                    )
            probabilities = probabilities / probabilities.sum(
                dim=-1,
                keepdim=True,
            ).clamp_min(1e-9)
            values, indices = torch.topk(
                probabilities,
                k=min(self.top_k, probabilities.shape[-1]),
                dim=-1,
            )
            for candidate, scores, labels in zip(batch, values, indices):
                alternatives = []
                for score, label_index in zip(scores.tolist(), labels.tolist()):
                    source_label = self.model.config.id2label[int(label_index)]
                    mapped = HF_TO_MJAI.get(source_label, "?")
                    mapped = self._red_five(mapped, candidate.image)
                    alternatives.append((mapped, float(score)))
                label, confidence = alternatives[0]
                if confidence < self.confidence_threshold:
                    label = "?"
                predictions.append(
                    TilePrediction(
                        label=label,
                        confidence=float(confidence),
                        alternatives=tuple(alternatives[1:]),
                    )
                )
        if self.local_template_recognizer is not None:
            predictions = [
                blend_local_template_prediction(
                    prediction,
                    *self.local_template_recognizer.recognize(candidate.image),
                )
                for candidate, prediction in zip(candidate_list, predictions)
            ]
        return predictions


def _crop_fractional(
    image: np.ndarray,
    box: tuple[float, float, float, float],
) -> tuple[np.ndarray, tuple[int, int]]:
    height, width = image.shape[:2]
    x0, y0, x1, y1 = box
    left = round(x0 * width)
    top = round(y0 * height)
    right = round(x1 * width)
    bottom = round(y1 * height)
    return image[top:bottom, left:right].copy(), (left, top)


def _order_quad(points: np.ndarray) -> np.ndarray:
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).ravel()
    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]
    return ordered


def _extract_tile_from_change_region(region: np.ndarray) -> np.ndarray | None:
    if region.size == 0:
        return None
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    light = cv2.inRange(
        hsv,
        np.array([0, 0, 90], dtype=np.uint8),
        np.array([179, 135, 255], dtype=np.uint8),
    )
    light = cv2.morphologyEx(
        light,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
        iterations=2,
    )
    contours, _ = cv2.findContours(
        light,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    region_area = region.shape[0] * region.shape[1]
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 0.04 * region_area <= area <= 0.95 * region_area:
            continue
        rectangle = cv2.minAreaRect(contour)
        width, height = rectangle[1]
        if min(width, height) < 8:
            continue
        aspect = max(width, height) / min(width, height)
        if 1.05 <= aspect <= 2.8:
            candidates.append((area, rectangle))
    if not candidates:
        return None

    _, rectangle = max(candidates, key=lambda item: item[0])
    source = _order_quad(cv2.boxPoints(rectangle).astype(np.float32))
    destination = np.float32([[0, 0], [47, 0], [47, 95], [0, 95]])
    transform = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(region, transform, (48, 96))


def detect_discard_change(
    previous_frame: np.ndarray,
    current_frame: np.ndarray,
    view: int,
) -> DiscardChange:
    """Find the most likely newly placed discard between stable frames."""

    if view not in KML_DISCARD_ROIS:
        raise ValueError("view must be between 0 and 3")
    previous_player = split_four_players(previous_frame)[view]
    current_player = split_four_players(current_frame)[view]
    previous_roi, _ = _crop_fractional(
        previous_player,
        KML_DISCARD_ROIS[view],
    )
    current_roi, _ = _crop_fractional(
        current_player,
        KML_DISCARD_ROIS[view],
    )
    difference = cv2.absdiff(previous_roi, current_roi)
    gray = cv2.cvtColor(difference, cv2.COLOR_BGR2GRAY)
    score = float(np.mean(gray) / 255.0)
    _, mask = cv2.threshold(gray, 28, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)),
        iterations=2,
    )
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    roi_area = current_roi.shape[0] * current_roi.shape[1]
    boxes = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        area = width * height
        if 150 <= area <= 0.65 * roi_area:
            boxes.append((area, x, y, width, height))
    if not boxes:
        return DiscardChange(view=view, score=score, candidate=None)

    _, x, y, width, height = max(boxes)
    padding = 12
    left = max(0, x - padding)
    top = max(0, y - padding)
    right = min(current_roi.shape[1], x + width + padding)
    bottom = min(current_roi.shape[0], y + height + padding)
    region = current_roi[top:bottom, left:right]
    tile = _extract_tile_from_change_region(region)
    candidate = (
        TileCandidate(
            box=(left, top, right - left, bottom - top),
            image=tile,
        )
        if tile is not None
        else None
    )
    return DiscardChange(view=view, score=score, candidate=candidate)
