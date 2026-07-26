"""End-to-end automatic paifu draft generation for the fixed KML broadcast."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Callable

import cv2

from src.mahjong_recognition import (
    HuggingFaceTileRecognizer,
    RecognizedHand,
    TilePrediction,
    detect_discard_change,
    enforce_four_copy_limit,
    temporal_consensus_predictions,
)
from src.mahjong_tile_detector import (
    MahjongMulticlassTileDetector,
    MahjongTileDetector,
    detected_row_preview,
)
from src.mahjong_video import (
    CropBox,
    PlayerObservation,
    VideoAnalysis,
    analyze_video,
    split_four_players,
)
from src.paifu_draft import RoundMetadata, build_draft, infer_events


KML_START_MS = 220_000
KML_END_MS = 600_000
KML_SEAT_MAP = {0: 0, 1: 3, 2: 1, 3: 2}
KML_NAME_TO_SEAT = {
    "유재원": 0,
    "이창건": 1,
    "민경환": 2,
    "조성원": 3,
}
KML_METADATA = RoundMetadata(
    bakaze="E",
    kyoku=1,
    honba=0,
    kyotaku=0,
    oya=0,
    scores=[25_000, 25_000, 25_000, 25_000],
)
# Used only to score motion and select stable frames. Tile detection receives
# each full player quadrant and does not use this crop.
KML_MOTION_CROP = CropBox(0.25, 0.20, 0.98, 0.76)


@dataclass
class AutoPaifuResult:
    analysis: VideoAnalysis
    observations: list[dict[str, Any]]
    events: list[dict[str, Any]]
    draft: dict[str, Any]
    subtitle_observations: list[dict[str, Any]]


class _NullRecognizer:
    def recognize_many(self, candidates):
        return [], 0.0


def _notify(
    callback: Callable[[float, str], None] | None,
    progress: float,
    message: str,
) -> None:
    if callback:
        callback(progress, message)


def _read_frame(video_path: str | Path, timestamp_ms: int):
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_MSEC, timestamp_ms)
    success, frame = capture.read()
    capture.release()
    if not success:
        raise ValueError(f"cannot read video at {timestamp_ms} ms")
    return frame


def recognize_kml_snapshots(
    analysis: VideoAnalysis,
    recognizer: HuggingFaceTileRecognizer,
    detector: MahjongTileDetector,
    minimum_visibility: float = 0.20,
    enable_temporal_consensus: bool = True,
    progress_callback: Callable[[float, str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], RecognizedHand]]:
    """Read hands from YOLO; legacy box-only weights fall back to ViT."""

    prepared = []
    all_candidates = []
    for snapshot in analysis.snapshots:
        players = split_four_players(snapshot.frame)
        for view in range(4):
            detections = detector.detect(players[view])
            candidates = [item.candidate for item in detections]
            row_image = detected_row_preview(detections)
            detection_confidence = (
                sum(item.confidence for item in detections) / len(detections)
                if detections
                else 0.0
            )
            count_score = min(1.0, len(candidates) / 13)
            visibility = count_score * detection_confidence
            start = len(all_candidates)
            direct_predictions = (
                [
                    TilePrediction(item.label, item.confidence)
                    for item in detections
                ]
                if detections
                and all(item.label is not None for item in detections)
                and visibility >= minimum_visibility
                else None
            )
            if (
                candidates
                and visibility >= minimum_visibility
                and direct_predictions is None
            ):
                all_candidates.extend(candidates)
            prepared.append(
                {
                    "snapshot": snapshot,
                    "view": view,
                    "player_image": players[view],
                    "row_image": row_image,
                    "candidates": candidates,
                    "detected_tile_count": len(candidates),
                    "detection_confidence": detection_confidence,
                    "visibility": visibility,
                    "prediction_start": start,
                    "prediction_end": len(all_candidates),
                    "predictions": direct_predictions,
                    "classification_source": (
                        "yolo_multiclass"
                        if direct_predictions is not None
                        else "vit_fallback"
                    ),
                }
            )

    _notify(
        progress_callback,
        0.35,
        f"YOLO가 개별 검출한 타일 {len(all_candidates)}개를 분류합니다.",
    )
    classified = (
        recognizer.recognize_many(all_candidates) if all_candidates else []
    )
    for item in prepared:
        if item["predictions"] is not None:
            continue
        start = item["prediction_start"]
        end = item["prediction_end"]
        item["predictions"] = list(classified[start:end]) if end > start else []

    if enable_temporal_consensus:
        for view in range(4):
            view_items = sorted(
                (item for item in prepared if item["view"] == view),
                key=lambda item: item["snapshot"].timestamp_ms,
            )
            eligible = [item for item in view_items if item["predictions"]]
            if len(eligible) < 2:
                continue
            stabilized = temporal_consensus_predictions(
                [item["predictions"] for item in eligible],
                [item["candidates"] for item in eligible],
            )
            for item, predictions in zip(eligible, stabilized):
                item["predictions"] = predictions

    observations = []
    recognized_hands = {}
    for index, item in enumerate(prepared):
        predictions = (
            enforce_four_copy_limit(item["predictions"])
            if item["predictions"]
            else []
        )
        hand = RecognizedHand(
            view=item["view"],
            row_image=item["row_image"],
            candidates=item["candidates"],
            predictions=predictions,
            visibility=item["visibility"],
        )
        snapshot = item["snapshot"]
        recognized_hands[(snapshot.timestamp_ms, item["view"])] = hand
        seat = KML_SEAT_MAP[item["view"]]
        tiles = list(hand.tiles)
        if len(tiles) < 13:
            tiles.extend(["?"] * (13 - len(tiles)))
        snapshot.players[item["view"]] = PlayerObservation(
            player=item["view"],
            hand_image=item["player_image"],
            candidates=item["candidates"],
            tiles=tiles,
            confidence=hand.confidence,
        )
        observations.append(
            {
                "timestamp_ms": snapshot.timestamp_ms,
                "view": item["view"],
                "player": seat,
                "tiles": tiles if predictions else ["?"] * 13,
                "confidence": round(hand.confidence, 4),
                "detected_tile_count": item["detected_tile_count"],
                "detection_boxes": [
                    list(candidate.box) for candidate in item["candidates"]
                ],
                "detection_confidence": round(
                    item["detection_confidence"],
                    4,
                ),
                "classification_source": item["classification_source"],
                "visibility": round(hand.visibility, 4),
                "source_frame": snapshot.frame_index,
                "review_required": (
                    not predictions
                    or item["detected_tile_count"] not in {13, 14}
                    or hand.confidence < 0.35
                    or "?" in tiles
                ),
            }
        )
        _notify(
            progress_callback,
            0.35 + 0.35 * ((index + 1) / len(prepared)),
            "분류 결과를 시간순 관측값으로 정리합니다.",
        )
    return observations, recognized_hands


def recognize_discard_events(
    analysis: VideoAnalysis,
    recognizer: HuggingFaceTileRecognizer,
    minimum_change_score: float = 0.018,
) -> list[dict[str, Any]]:
    """Classify the strongest discard-pool change between stable frames."""

    pending = []
    candidates = []
    for previous, current in zip(analysis.snapshots, analysis.snapshots[1:]):
        changes = [
            detect_discard_change(previous.frame, current.frame, view)
            for view in range(4)
        ]
        strongest = max(changes, key=lambda change: change.score)
        if strongest.score < minimum_change_score:
            continue
        candidate_index = None
        if strongest.candidate is not None:
            candidate_index = len(candidates)
            candidates.append(strongest.candidate)
        pending.append(
            {
                "timestamp_ms": current.timestamp_ms,
                "source_frame": current.frame_index,
                "view": strongest.view,
                "score": strongest.score,
                "candidate_index": candidate_index,
            }
        )

    predictions = recognizer.recognize_many(candidates) if candidates else []
    events = []
    for item in pending:
        candidate_index = item["candidate_index"]
        prediction = (
            predictions[candidate_index]
            if candidate_index is not None
            else None
        )
        events.append(
            {
                "type": "dahai",
                "timestamp_ms": item["timestamp_ms"],
                "actor": KML_SEAT_MAP[item["view"]],
                "pai": prediction.label if prediction else "?",
                "tsumogiri": False,
                "confidence": round(prediction.confidence, 4)
                if prediction
                else 0.0,
                "source_frame": item["source_frame"],
                "review_required": True,
                "note": (
                    f"버림패 영역 변화량={item['score']:.3f}, "
                    f"화면={item['view']}"
                ),
            }
        )
    return events


class KoreanSubtitleRecognizer:
    """Lazy EasyOCR wrapper used only for likely result frames."""

    def __init__(self) -> None:
        import easyocr

        self.reader = easyocr.Reader(["ko", "en"], gpu=False, verbose=False)

    def recognize(self, frame) -> tuple[str, float]:
        height = frame.shape[0]
        subtitle_crop = frame[round(height * 0.78) :]
        results = self.reader.readtext(
            subtitle_crop,
            detail=1,
            paragraph=False,
        )
        useful = [
            (str(text), float(confidence))
            for _, text, confidence in results
            if len(str(text).strip()) >= 2
        ]
        if not useful:
            return "", 0.0
        text = " ".join(value for value, _ in useful)
        confidence = max(score for _, score in useful)
        return text, confidence


def _find_actor_from_subtitle(text: str) -> int | None:
    compact = re.sub(r"\s+", "", text)
    for name, seat in KML_NAME_TO_SEAT.items():
        if name in compact:
            return seat
    return None


def parse_korean_result_subtitle(
    text: str,
    timestamp_ms: int,
    confidence: float,
) -> list[dict[str, Any]]:
    """Convert a Korean result subtitle into conservative review events."""

    compact = re.sub(r"\s+", "", text)
    actor = _find_actor_from_subtitle(compact)
    events = []
    has_tsumo = (
        any(token in compact for token in ("쯔모", "츠모", "질모", "답모"))
        or ("리치" in compact and "올" in compact)
    )
    if actor is not None and has_tsumo:
        event = {
            "type": "hora",
            "timestamp_ms": timestamp_ms,
            "actor": actor,
            "target": actor,
            "confidence": round(confidence, 4),
            "source_frame": 0,
            "review_required": True,
            "note": f"OCR 결과 자막: {text}",
            "method": "tsumo",
        }
        payments = re.findall(r"(\d{3,4})\s*올", compact)
        if payments:
            amount = int(payments[-1])
            deltas = [-amount] * 4
            deltas[actor] = amount * 3
            event["delta"] = deltas
        events.append(event)
    return events


def _ocr_result_frames(
    video_path: str | Path,
    progress_callback: Callable[[float, str], None] | None,
) -> list[dict[str, Any]]:
    _notify(progress_callback, 0.72, "종료 자막에서 화료 정보를 읽습니다.")
    reader = KoreanSubtitleRecognizer()
    observations = []
    for timestamp_ms in (598_000, 599_000, 600_000):
        frame = _read_frame(video_path, timestamp_ms)
        text, confidence = reader.recognize(frame)
        if text:
            observations.append(
                {
                    "timestamp_ms": timestamp_ms,
                    "text": text,
                    "confidence": round(confidence, 4),
                }
            )
    return observations


def generate_kml_paifu_draft(
    video_path: str | Path,
    include_ocr: bool = True,
    recognizer: HuggingFaceTileRecognizer | None = None,
    detector: MahjongTileDetector | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> AutoPaifuResult:
    """Generate an end-to-end editable draft for the first KML hand."""

    _notify(progress_callback, 0.02, "동1국 구간에서 안정 프레임을 찾습니다.")
    analysis = analyze_video(
        video_path=video_path,
        start_ms=KML_START_MS,
        end_ms=KML_END_MS,
        recognizer=_NullRecognizer(),
        sample_interval_ms=1_000,
        motion_threshold=0.12,
        stable_threshold=0.04,
        hand_crop=KML_MOTION_CROP,
    )
    _notify(
        progress_callback,
        0.25,
        f"안정 프레임 {len(analysis.snapshots)}개에서 개별 패를 검출합니다.",
    )
    tile_recognizer = recognizer or HuggingFaceTileRecognizer()
    tile_detector = detector or MahjongMulticlassTileDetector()
    observations, _ = recognize_kml_snapshots(
        analysis,
        tile_recognizer,
        tile_detector,
        progress_callback=progress_callback,
    )

    _notify(progress_callback, 0.70, "손패 변화에서 이벤트 초안을 만듭니다.")
    hand_events = infer_events(observations)
    _notify(progress_callback, 0.71, "버림패 영역 변화에서 타패를 찾습니다.")
    discard_events = recognize_discard_events(analysis, tile_recognizer)
    discard_timestamps = {
        int(event["timestamp_ms"]) for event in discard_events
    }
    events = [
        event
        for event in hand_events
        if not (
            event.get("type") == "dahai"
            and int(event.get("timestamp_ms", -1)) in discard_timestamps
        )
    ]
    events.extend(discard_events)
    subtitle_observations = []
    if include_ocr:
        subtitle_observations = _ocr_result_frames(
            video_path,
            progress_callback,
        )
        parsed_result_events = []
        for subtitle in subtitle_observations:
            parsed_result_events.extend(
                parse_korean_result_subtitle(
                    subtitle["text"],
                    subtitle["timestamp_ms"],
                    subtitle["confidence"],
                )
            )
        if parsed_result_events:
            best_result = max(
                parsed_result_events,
                key=lambda event: event["confidence"],
            )
            events.append(best_result)
            events.append(
                {
                    "type": "end_kyoku",
                    "timestamp_ms": best_result["timestamp_ms"],
                    "confidence": best_result["confidence"],
                    "source_frame": 0,
                    "review_required": True,
                }
            )

    events.sort(key=lambda event: int(event.get("timestamp_ms", 0)))
    for index, event in enumerate(events, start=1):
        event["id"] = f"event-{index:04d}"

    draft = build_draft(
        metadata=KML_METADATA,
        source_video=Path(video_path).name,
        start_ms=KML_START_MS,
        end_ms=KML_END_MS,
        events=events,
        observations=observations,
    )
    draft["automation"] = {
        "layout": "2022-kml-final-2x2",
        "seat_map": KML_SEAT_MAP,
        "hand_recognizer": "YOLOv8n 37-class physical tile detector",
        "hand_recognizer_license": "CC0 synthetic reference assets",
        "tile_detector": "YOLOv8n 37-class box + tile label detector",
        "tile_detector_input": "full_player_quadrant",
        "legacy_hand_recognizer_fallback": "krmin/mahjong_vision",
        "discard_recognizer": "krmin/mahjong_vision",
        "discard_recognizer_license": "Apache-2.0",
        "hand_recognizer_strategy": {
            "test_time_augmentation": [
                "original",
                "local_contrast",
                "sharpen",
                "gamma_dark",
                "gamma_light",
                "shift_left",
                "shift_right",
            ],
            "marked_tile_white_dragon_guard": True,
            "temporal_visual_consensus": True,
            "reviewed_local_template_memory": "data/mahjong_templates",
        },
        "subtitle_recognizer": "EasyOCR" if include_ocr else None,
        "all_events_require_review": True,
    }
    draft["subtitle_observations"] = subtitle_observations
    _notify(progress_callback, 1.0, "자동 패보 초안 생성이 끝났습니다.")
    return AutoPaifuResult(
        analysis=analysis,
        observations=observations,
        events=events,
        draft=draft,
        subtitle_observations=subtitle_observations,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate an editable automatic paifu draft from the KML video."
    )
    parser.add_argument("video_path", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/week4_auto/paifu_draft.json"),
    )
    parser.add_argument("--no-ocr", action="store_true")
    args = parser.parse_args()

    result = generate_kml_paifu_draft(
        args.video_path,
        include_ocr=not args.no_ocr,
        progress_callback=lambda progress, message: print(
            f"[{progress:>5.1%}] {message}"
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result.draft, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
