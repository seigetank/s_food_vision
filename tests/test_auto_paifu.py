import cv2
import numpy as np

from src.auto_paifu import (
    parse_korean_result_subtitle,
    recognize_kml_snapshots,
)
from src.mahjong_assets import ASSET_LICENSE, REFERENCE_ASSETS
from src.mahjong_detection_data import (
    render_detection_scene,
    render_multiclass_detection_scene,
)
from src.mahjong_recognition import (
    HF_TO_MJAI,
    HuggingFaceTileRecognizer,
    TilePrediction,
    blend_local_template_prediction,
    build_tile_inference_variants,
    detect_discard_change,
    enforce_four_copy_limit,
    temporal_consensus_predictions,
    tile_crop_similarity,
    tile_ink_ratio,
)
from src.mahjong_tiles import TILE_CODES, TileCandidate
from src.mahjong_tile_detector import (
    DetectedTile,
    deduplicate_tile_detections,
    detected_row_preview,
    normalize_detected_hand_count,
    select_hand_row_detections,
)
from src.mahjong_video import AnalyzedSnapshot, VideoAnalysis
from src.recognition_benchmark import summarize_observations


def test_reference_asset_manifest_contains_all_riichi_tiles():
    assert len(REFERENCE_ASSETS) == 37
    assert set(("5mr", "5pr", "5sr", "E", "P", "C")) <= set(REFERENCE_ASSETS)
    assert ASSET_LICENSE.startswith("CC0")


def test_huggingface_labels_map_to_mjai_notation():
    assert HF_TO_MJAI["1b"] == "1s"
    assert HF_TO_MJAI["9n"] == "9m"
    assert HF_TO_MJAI["ew"] == "E"
    assert HF_TO_MJAI["wd"] == "P"


def test_detected_row_preview_joins_individual_yolo_crops():
    detections = [
        DetectedTile(
            box=(index * 12, 3, 10, 20),
            confidence=0.8,
            candidate=TileCandidate(
                box=(index * 12, 3, 10, 20),
                image=np.full((96, 48, 3), index, dtype=np.uint8),
            ),
        )
        for index in range(13)
    ]

    row = detected_row_preview(detections)

    assert row.shape == (96, 624, 3)
    assert np.all(row[:, 6 * 48 : 7 * 48] == 6)


def test_four_copy_limit_uses_next_available_alternative():
    predictions = [
        TilePrediction("1m", 0.9 - index * 0.1, (("2m", 0.2),))
        for index in range(5)
    ]

    corrected = enforce_four_copy_limit(predictions)

    assert [item.label for item in corrected].count("1m") == 4
    assert [item.label for item in corrected].count("2m") == 1


def test_red_five_detection_uses_red_pixel_ratio():
    image = np.full((80, 48, 3), 255, dtype=np.uint8)
    image[10:70, 10:38] = (0, 0, 180)

    assert HuggingFaceTileRecognizer._red_five("5m", image) == "5mr"
    assert HuggingFaceTileRecognizer._red_five("4m", image) == "4m"


def test_physical_tile_tta_covers_contrast_focus_exposure_and_alignment():
    image = np.full((96, 48, 3), 225, dtype=np.uint8)
    cv2.putText(
        image,
        "3",
        (12, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.7,
        (10, 10, 10),
        3,
        cv2.LINE_AA,
    )

    variants = build_tile_inference_variants(image)

    assert len(variants) == 7
    assert all(variant.shape == image.shape for variant in variants)
    assert any(not np.array_equal(image, variant) for variant in variants[1:])


def test_tile_ink_ratio_distinguishes_blank_face_from_marked_face():
    blank = np.full((96, 48, 3), 230, dtype=np.uint8)
    marked = blank.copy()
    cv2.line(marked, (12, 15), (36, 80), (20, 20, 20), 5)

    assert tile_ink_ratio(blank) < 0.01
    assert tile_ink_ratio(marked) > 0.055


def test_temporal_consensus_fills_unknown_only_for_matching_tile_crops():
    matching = np.full((96, 48, 3), 230, dtype=np.uint8)
    cv2.circle(matching, (24, 48), 13, (20, 20, 20), 4)
    different = np.full((96, 48, 3), 70, dtype=np.uint8)
    candidate_frames = [
        [TileCandidate((0, 0, 48, 96), matching.copy())],
        [TileCandidate((0, 0, 48, 96), matching.copy())],
        [TileCandidate((0, 0, 48, 96), matching.copy())],
    ]
    predictions = [
        [TilePrediction("3p", 0.72)],
        [TilePrediction("?", 0.0)],
        [TilePrediction("3p", 0.78)],
    ]

    stabilized = temporal_consensus_predictions(predictions, candidate_frames)

    assert tile_crop_similarity(matching, matching) > 0.95
    assert tile_crop_similarity(matching, different) < 0.72
    assert stabilized[1][0].label == "3p"
    assert stabilized[1][0].confidence > 0.70


def test_recognition_benchmark_reports_coverage_without_accuracy_claim():
    summary = summarize_observations(
        [
            {
                "tiles": ["1m", "?", "P"],
                "confidence": 0.4,
                "review_required": True,
            },
            {
                "tiles": ["2m", "3m", "4m"],
                "confidence": 0.8,
                "review_required": False,
            },
        ]
    )

    assert summary["tile_count"] == 6
    assert summary["unknown_tile_count"] == 1
    assert summary["observations_with_unknown"] == 1
    assert summary["white_dragon_prediction_count"] == 1
    assert summary["mean_hand_confidence"] == 0.6


def test_reviewed_local_template_overrides_only_weak_generic_prediction():
    weak_model = TilePrediction("P", 0.11, (("3m", 0.09),))
    strong_model = TilePrediction("P", 0.62, (("3m", 0.09),))

    learned = blend_local_template_prediction(weak_model, "3m", 0.93)
    preserved = blend_local_template_prediction(strong_model, "3m", 0.93)

    assert learned.label == "3m"
    assert learned.confidence == 0.93
    assert learned.alternatives[0] == ("P", 0.11)
    assert preserved == strong_model


def test_detection_training_scene_labels_individual_variable_position_tiles():
    sprite = np.full((96, 48, 3), 238, dtype=np.uint8)
    cv2.circle(sprite, (24, 48), 13, (15, 15, 15), 4)
    mask = np.full((96, 48), 255, dtype=np.uint8)

    image, boxes = render_detection_scene(
        [(sprite, mask)],
        np.random.default_rng(7),
    )

    assert image.shape == (540, 960, 3)
    assert 10 <= len(boxes) <= 14
    assert all(
        0 <= left < right < image.shape[1]
        and 0 <= top < bottom < image.shape[0]
        for left, top, right, bottom in boxes
    )


def test_multiclass_detection_scene_preserves_tile_class_ids():
    sprite = np.full((96, 48, 3), 235, dtype=np.uint8)
    mask = np.full((96, 48), 255, dtype=np.uint8)

    image, labels = render_multiclass_detection_scene(
        [("1m", sprite, mask), ("C", sprite, mask)],
        np.random.default_rng(19),
    )

    assert image.shape == (540, 960, 3)
    assert 10 <= len(labels) <= 14
    assert {class_id for class_id, _ in labels} <= {
        TILE_CODES.index("1m"),
        TILE_CODES.index("C"),
    }


def test_yolo_detections_select_dense_hand_row_not_fixed_slots():
    image = np.full((96, 48, 3), 230, dtype=np.uint8)

    def detection(x, y, confidence=0.8):
        candidate = TileCandidate((x, y, 36, 72), image.copy())
        return DetectedTile((x, y, 36, 72), confidence, candidate)

    row = [detection(25 + index * 42, 260 - index * 8) for index in range(13)]
    outliers = [
        detection(100, 40, 0.95),
        detection(350, 420, 0.95),
        detection(700, 80, 0.95),
    ]

    selected = select_hand_row_detections([*row, *outliers])

    assert len(selected) == 13
    assert [item.box for item in selected] == [item.box for item in row]


def test_yolo_detection_deduplication_keeps_adjacent_physical_tiles():
    image = np.full((96, 48, 3), 230, dtype=np.uint8)

    def detection(x, confidence):
        candidate = TileCandidate((x, 20, 40, 76), image.copy())
        return DetectedTile((x, 20, 40, 76), confidence, candidate)

    detections = [
        detection(10, 0.82),
        detection(14, 0.31),
        detection(54, 0.76),
    ]

    selected = deduplicate_tile_detections(detections)

    assert [item.box[0] for item in selected] == [10, 54]


def test_detected_hand_count_removes_close_duplicate_but_keeps_draw_gap():
    image = np.full((96, 48, 3), 230, dtype=np.uint8)

    def detection(x, confidence=0.8):
        candidate = TileCandidate((x, 20, 30, 70), image.copy())
        return DetectedTile((x, 20, 30, 70), confidence, candidate)

    duplicated = [detection(index * 36) for index in range(13)]
    duplicated.insert(6, detection(6 * 36 - 10, confidence=0.2))
    drawn = [detection(index * 36) for index in range(13)]
    drawn.append(detection(13 * 36 + 28))

    assert len(normalize_detected_hand_count(duplicated)) == 13
    assert len(normalize_detected_hand_count(drawn)) == 14


def test_auto_pipeline_classifies_yolo_crops_instead_of_fixed_slots():
    frame = np.full((400, 400, 3), 80, dtype=np.uint8)
    tile = np.full((96, 48, 3), 230, dtype=np.uint8)
    detections = [
        DetectedTile(
            box=(10 + index * 5, 40, 4, 8),
            confidence=0.9,
            candidate=TileCandidate((10 + index * 5, 40, 4, 8), tile.copy()),
        )
        for index in range(13)
    ]

    class FakeDetector:
        def detect(self, player_image):
            return detections

    class FakeRecognizer:
        def recognize_many(self, candidates):
            return [
                TilePrediction(TILE_CODES[index % 13], 0.9)
                for index, _ in enumerate(candidates)
            ]

    analysis = VideoAnalysis(
        fps=30.0,
        frame_count=1,
        duration_ms=1_000,
        sampled_count=1,
        snapshots=[
            AnalyzedSnapshot(
                timestamp_ms=0,
                frame_index=0,
                frame=frame,
                motion=0.0,
            )
        ],
    )

    observations, _ = recognize_kml_snapshots(
        analysis,
        FakeRecognizer(),
        FakeDetector(),
        enable_temporal_consensus=False,
    )

    assert len(observations) == 4
    assert all(item["detected_tile_count"] == 13 for item in observations)
    assert all(item["tiles"] == TILE_CODES[:13] for item in observations)
    assert all(len(item["detection_boxes"]) == 13 for item in observations)
    assert observations[0]["detection_boxes"][0] == [10, 40, 4, 8]


def test_auto_pipeline_uses_multiclass_yolo_labels_without_vit():
    frame = np.full((400, 400, 3), 80, dtype=np.uint8)
    tile = np.full((96, 48, 3), 230, dtype=np.uint8)
    detections = [
        DetectedTile(
            box=(10 + index * 5, 40, 4, 8),
            confidence=0.9,
            candidate=TileCandidate((10 + index * 5, 40, 4, 8), tile.copy()),
            label=TILE_CODES[index],
        )
        for index in range(13)
    ]

    class FakeDetector:
        def detect(self, player_image):
            return detections

    class FailingRecognizer:
        def recognize_many(self, candidates):
            raise AssertionError("ViT must not run for multiclass YOLO hands")

    analysis = VideoAnalysis(
        fps=30.0,
        frame_count=1,
        duration_ms=1_000,
        sampled_count=1,
        snapshots=[
            AnalyzedSnapshot(
                timestamp_ms=0,
                frame_index=0,
                frame=frame,
                motion=0.0,
            )
        ],
    )

    observations, _ = recognize_kml_snapshots(
        analysis,
        FailingRecognizer(),
        FakeDetector(),
        enable_temporal_consensus=False,
    )

    assert all(item["tiles"] == TILE_CODES[:13] for item in observations)
    assert all(
        item["classification_source"] == "yolo_multiclass"
        for item in observations
    )


def test_korean_result_subtitle_creates_tsumo_hora_event():
    events = parse_korean_result_subtitle(
        "유재원 리치 질모 도라1 2000올",
        timestamp_ms=600_000,
        confidence=0.27,
    )

    assert len(events) == 1
    assert events[0]["type"] == "hora"
    assert events[0]["actor"] == 0
    assert events[0]["target"] == 0
    assert events[0]["delta"] == [6000, -2000, -2000, -2000]


def test_detect_discard_change_returns_new_light_tile():
    previous = np.full((400, 400, 3), (40, 120, 40), dtype=np.uint8)
    current = previous.copy()
    current[20:70, 20:55] = (235, 235, 225)
    current[35:55, 30:45] = (20, 20, 20)

    change = detect_discard_change(previous, current, view=0)

    assert change.score > 0.01
    assert change.candidate is not None
    assert change.candidate.image.shape == (96, 48, 3)
