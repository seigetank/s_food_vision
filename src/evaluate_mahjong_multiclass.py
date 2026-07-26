"""Evaluate 37-class YOLO on one manually labeled KML broadcast frame."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from src.image_io import write_image
from src.mahjong_tile_detector import (
    DEFAULT_MULTICLASS_DETECTOR_MODEL,
    MahjongMulticlassTileDetector,
)
from src.mahjong_video import split_four_players


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = (
    PROJECT_ROOT
    / "outputs"
    / "week4_auto"
    / "kml_east1_0honba_03m40s-10m00s.mp4"
)
DEFAULT_OUTPUT_JSON = (
    PROJECT_ROOT
    / "outputs"
    / "week4_auto"
    / "single_frame_multiclass_yolo_502s.json"
)
DEFAULT_OUTPUT_IMAGE = (
    PROJECT_ROOT
    / "outputs"
    / "week4_auto"
    / "single_frame_multiclass_yolo_502s.jpg"
)
GROUND_TRUTH_502S = {
    0: ["3s", "4s", "5s", "5s", "5s", "6s", "7s", "2m", "4m", "7m", "8m", "W", "W"],
    1: ["E", "E", "7m", "8m", "9m", "2s", "3s", "7s", "8s", "9s", "1p", "3p", "4p"],
    2: ["2p", "3p", "3p", "4p", "4p", "5p", "6p", "8p", "7s", "8s", "4m", "5m", "6m"],
    3: ["2s", "3s", "4s", "1m", "2m", "3m", "5m", "6m", "5p", "6p", "6p", "8p", "9s"],
}


def _align_sequences(
    expected: list[str],
    predicted: list[str],
) -> list[tuple[int | None, int | None]]:
    """Return a minimum-edit alignment of expected and predicted tile rows."""

    rows = len(expected) + 1
    columns = len(predicted) + 1
    costs = np.zeros((rows, columns), dtype=np.int32)
    steps = np.empty((rows, columns), dtype=object)
    for row in range(1, rows):
        costs[row, 0] = row
        steps[row, 0] = "delete"
    for column in range(1, columns):
        costs[0, column] = column
        steps[0, column] = "insert"
    for row in range(1, rows):
        for column in range(1, columns):
            options = [
                (
                    costs[row - 1, column - 1]
                    + (expected[row - 1] != predicted[column - 1]),
                    "match",
                ),
                (costs[row - 1, column] + 1, "delete"),
                (costs[row, column - 1] + 1, "insert"),
            ]
            costs[row, column], steps[row, column] = min(
                options,
                key=lambda item: item[0],
            )

    alignment: list[tuple[int | None, int | None]] = []
    row = len(expected)
    column = len(predicted)
    while row or column:
        step = steps[row, column]
        if step == "match":
            alignment.append((row - 1, column - 1))
            row -= 1
            column -= 1
        elif step == "delete":
            alignment.append((row - 1, None))
            row -= 1
        else:
            alignment.append((None, column - 1))
            column -= 1
    return list(reversed(alignment))


def _annotate_view(image, detections, alignment, expected):
    preview = image.copy()
    expected_by_prediction = {
        predicted_index: (
            expected[expected_index] if expected_index is not None else None
        )
        for expected_index, predicted_index in alignment
        if predicted_index is not None
    }
    for index, detection in enumerate(detections):
        x, y, width, height = detection.box
        target = expected_by_prediction.get(index)
        correct = detection.label == target
        color = (40, 210, 40) if correct else (30, 30, 230)
        cv2.rectangle(preview, (x, y), (x + width, y + height), color, 2)
        text = (
            f"{detection.label} {detection.confidence:.2f}"
            if correct or target is None
            else f"{detection.label}>{target}"
        )
        cv2.putText(
            preview,
            text,
            (x, max(18, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )
    return preview


def evaluate_single_frame(
    video_path: str | Path = DEFAULT_VIDEO,
    model_path: str | Path = DEFAULT_MULTICLASS_DETECTOR_MODEL,
    source_timestamp_ms: int = 502_000,
    timestamp_offset_ms: int = 220_000,
    output_json: str | Path = DEFAULT_OUTPUT_JSON,
    output_image: str | Path = DEFAULT_OUTPUT_IMAGE,
) -> dict:
    capture = cv2.VideoCapture(str(video_path))
    capture.set(
        cv2.CAP_PROP_POS_MSEC,
        source_timestamp_ms - timestamp_offset_ms,
    )
    success, frame = capture.read()
    capture.release()
    if not success:
        raise ValueError(f"cannot read {video_path} at {source_timestamp_ms} ms")

    detector = MahjongMulticlassTileDetector(model_path=model_path)
    views = split_four_players(frame)
    results = []
    previews = []
    total_correct = 0
    total_wrong = 0
    total_missed = 0
    total_false_positive = 0
    confidences = []
    for view, image in enumerate(views):
        detections = detector.detect(image)
        expected = GROUND_TRUTH_502S[view]
        predicted = [item.label or "?" for item in detections]
        alignment = _align_sequences(expected, predicted)
        correct = sum(
            expected[expected_index] == predicted[predicted_index]
            for expected_index, predicted_index in alignment
            if expected_index is not None and predicted_index is not None
        )
        wrong = sum(
            expected[expected_index] != predicted[predicted_index]
            for expected_index, predicted_index in alignment
            if expected_index is not None and predicted_index is not None
        )
        missed = sum(
            predicted_index is None
            for _, predicted_index in alignment
        )
        false_positive = sum(
            expected_index is None
            for expected_index, _ in alignment
        )
        total_correct += correct
        total_wrong += wrong
        total_missed += missed
        total_false_positive += false_positive
        confidences.extend(item.confidence for item in detections)
        results.append(
            {
                "view": view,
                "expected": expected,
                "predicted": predicted,
                "detected_count": len(detections),
                "correct": correct,
                "wrong_class": wrong,
                "missed": missed,
                "false_positive": false_positive,
                "classification_accuracy_detected": round(
                    correct / (correct + wrong),
                    4,
                )
                if correct + wrong
                else 0.0,
            }
        )
        previews.append(
            _annotate_view(image, detections, alignment, expected)
        )

    target_width = min(image.shape[1] for image in previews)
    normalized = [
        cv2.resize(
            image,
            (
                target_width,
                round(image.shape[0] * target_width / image.shape[1]),
            ),
        )
        for image in previews
    ]
    row_height = min(image.shape[0] for image in normalized)
    normalized = [
        cv2.resize(image, (target_width, row_height))
        for image in normalized
    ]
    contact_sheet = cv2.vconcat(
        [
            cv2.hconcat(normalized[:2]),
            cv2.hconcat(normalized[2:]),
        ]
    )
    output_image_path = Path(output_image)
    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    if not write_image(output_image_path, contact_sheet):
        raise OSError(f"failed to write {output_image_path}")

    expected_total = sum(len(labels) for labels in GROUND_TRUTH_502S.values())
    payload = {
        "model": str(Path(model_path).resolve()),
        "source_timestamp_ms": source_timestamp_ms,
        "expected_tile_count": expected_total,
        "detected_tile_count": sum(item["detected_count"] for item in results),
        "correct": total_correct,
        "wrong_class": total_wrong,
        "missed": total_missed,
        "false_positive": total_false_positive,
        "classification_accuracy_detected": round(
            total_correct / (total_correct + total_wrong),
            4,
        )
        if total_correct + total_wrong
        else 0.0,
        "end_to_end_accuracy": round(total_correct / expected_total, 4),
        "mean_confidence": round(mean(confidences), 4)
        if confidences
        else 0.0,
        "views": results,
        "annotated_image": str(output_image_path.resolve()),
    }
    output_json_path = Path(output_json)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=str(DEFAULT_VIDEO))
    parser.add_argument("--model", default=str(DEFAULT_MULTICLASS_DETECTOR_MODEL))
    parser.add_argument("--source-timestamp-ms", type=int, default=502_000)
    parser.add_argument("--timestamp-offset-ms", type=int, default=220_000)
    parser.add_argument("--output-json", default=str(DEFAULT_OUTPUT_JSON))
    parser.add_argument("--output-image", default=str(DEFAULT_OUTPUT_IMAGE))
    args = parser.parse_args()
    payload = evaluate_single_frame(
        video_path=args.video,
        model_path=args.model,
        source_timestamp_ms=args.source_timestamp_ms,
        timestamp_offset_ms=args.timestamp_offset_ms,
        output_json=args.output_json,
        output_image=args.output_image,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
