"""Repeatable recognition diagnostics for the fixed KML physical-tile layout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import cv2

from src.auto_paifu import KML_MOTION_CROP, recognize_kml_snapshots
from src.mahjong_recognition import HuggingFaceTileRecognizer
from src.mahjong_tile_detector import MahjongTileDetector
from src.mahjong_video import (
    AnalyzedSnapshot,
    VideoAnalysis,
    analyze_video,
    read_video_metadata,
    split_four_players,
)


class _NoopRecognizer:
    def recognize_many(self, candidates):
        return [], 0.0


def summarize_observations(
    observations: Iterable[dict[str, Any]],
) -> dict[str, int | float]:
    """Summarize coverage proxies without pretending they are ground truth."""

    items = list(observations)
    tiles = [tile for item in items for tile in item.get("tiles", [])]
    confidences = [float(item.get("confidence", 0.0)) for item in items]
    detected_counts = [
        int(item["detected_tile_count"])
        for item in items
        if "detected_tile_count" in item
    ]
    return {
        "observation_count": len(items),
        "tile_count": len(tiles),
        "unknown_tile_count": tiles.count("?"),
        "white_dragon_prediction_count": tiles.count("P"),
        "observations_with_unknown": sum(
            "?" in item.get("tiles", []) for item in items
        ),
        "review_required_count": sum(
            bool(item.get("review_required", False)) for item in items
        ),
        "mean_hand_confidence": round(mean(confidences), 4)
        if confidences
        else 0.0,
        "mean_detected_tile_count": round(mean(detected_counts), 3)
        if detected_counts
        else 0.0,
        "observations_with_13_or_14_detections": sum(
            value in {13, 14} for value in detected_counts
        ),
    }


def _analysis_from_timestamps(
    video_path: Path,
    timestamps_ms: Iterable[int],
) -> VideoAnalysis:
    """Read only known baseline frames so comparisons use identical images."""

    metadata = read_video_metadata(video_path)
    capture = cv2.VideoCapture(str(video_path))
    snapshots = []
    for timestamp_ms in sorted(set(int(value) for value in timestamps_ms)):
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp_ms)
        success, frame = capture.read()
        if not success:
            continue
        snapshots.append(
            AnalyzedSnapshot(
                timestamp_ms=timestamp_ms,
                frame_index=int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1,
                frame=frame,
                motion=0.0,
            )
        )
    capture.release()
    if not snapshots:
        raise ValueError("no benchmark frames could be read")
    return VideoAnalysis(
        fps=float(metadata["fps"]),
        frame_count=int(metadata["frame_count"]),
        duration_ms=int(metadata["duration_ms"]),
        sampled_count=len(snapshots),
        snapshots=snapshots,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the improved physical-tile recognizer and report coverage proxies."
        )
    )
    parser.add_argument("video_path", type=Path)
    parser.add_argument("--start-ms", type=int, default=0)
    parser.add_argument("--end-ms", type=int)
    parser.add_argument("--timestamp-offset-ms", type=int, default=0)
    parser.add_argument("--baseline-json", type=Path)
    parser.add_argument(
        "--detection-only",
        action="store_true",
        help="Benchmark individual YOLO tile boxes without running the ViT.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/week4_auto/recognition_benchmark.json"),
    )
    args = parser.parse_args()

    baseline = None
    if args.baseline_json:
        baseline = json.loads(args.baseline_json.read_text(encoding="utf-8"))

    baseline_timestamps = (
        [
            int(item["timestamp_ms"]) - args.timestamp_offset_ms
            for item in baseline.get("observations", [])
        ]
        if baseline
        else []
    )
    if baseline_timestamps:
        analysis = _analysis_from_timestamps(args.video_path, baseline_timestamps)
    else:
        end_ms = args.end_ms
        if end_ms is None:
            end_ms = int(read_video_metadata(args.video_path)["duration_ms"])
        analysis = analyze_video(
            video_path=args.video_path,
            start_ms=args.start_ms,
            end_ms=end_ms,
            recognizer=_NoopRecognizer(),
            sample_interval_ms=1_000,
            motion_threshold=0.12,
            stable_threshold=0.04,
            hand_crop=KML_MOTION_CROP,
    )
    detector = MahjongTileDetector()
    if args.detection_only:
        detection_observations = []
        for snapshot in analysis.snapshots:
            players = split_four_players(snapshot.frame)
            for view in range(4):
                detections = detector.detect(players[view])
                detection_observations.append(
                    {
                        "timestamp_ms": (
                            snapshot.timestamp_ms
                            + args.timestamp_offset_ms
                        ),
                        "view": view,
                        "detected_tile_count": len(detections),
                        "detection_confidence": round(
                            mean(item.confidence for item in detections),
                            4,
                        )
                        if detections
                        else 0.0,
                        "tiles": [],
                        "confidence": 0.0,
                        "review_required": len(detections) not in {13, 14},
                    }
                )
        result = {
            "video": str(args.video_path),
            "strategy": "YOLO individual-tile detection from full player views",
            "improved": summarize_observations(detection_observations),
            "observations": detection_observations,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            json.dumps(result["improved"], ensure_ascii=False, indent=2)
        )
        print(args.output.resolve())
        return

    recognizer = HuggingFaceTileRecognizer(enable_tta=True)
    observations, _ = recognize_kml_snapshots(
        analysis,
        recognizer,
        detector,
        progress_callback=lambda progress, message: print(
            f"[{progress:>5.1%}] {message}",
            flush=True,
        ),
    )
    if args.timestamp_offset_ms:
        for observation in observations:
            observation["timestamp_ms"] = (
                int(observation["timestamp_ms"]) + args.timestamp_offset_ms
            )

    result: dict[str, Any] = {
        "video": str(args.video_path),
        "strategy": (
            "YOLO individual-tile detection + 7-pattern TTA + "
            "local template memory + temporal consensus"
        ),
        "improved": summarize_observations(observations),
        "observations": observations,
    }
    if baseline is not None:
        result["baseline"] = summarize_observations(
            baseline.get("observations", [])
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        key: value
        for key, value in result.items()
        if key != "observations"
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
