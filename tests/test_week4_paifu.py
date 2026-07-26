import json

import cv2
import numpy as np

from src.mahjong_tiles import TemplateTileRecognizer, split_tile_grid
from src.mahjong_video import (
    CropBox,
    analyze_video,
    motion_score,
    select_stable_change_indices,
    split_four_players,
)
from src.paifu_draft import (
    RoundMetadata,
    build_draft,
    infer_events,
    parse_tile_string,
    to_mjai_jsonl,
)
from src.paifu_review import (
    draw_hand_previews,
    draw_scene_overlay,
    format_timestamp_ms,
    nearest_observations_by_view,
    resolve_video_timestamp_ms,
)


def test_split_four_players_returns_quadrants_in_seat_order():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[:50, :100] = (10, 0, 0)
    frame[:50, 100:] = (20, 0, 0)
    frame[50:, :100] = (30, 0, 0)
    frame[50:, 100:] = (40, 0, 0)

    players = split_four_players(frame)

    assert list(players) == [0, 1, 2, 3]
    assert all(image.shape == (50, 100, 3) for image in players.values())
    assert [int(players[seat][0, 0, 0]) for seat in range(4)] == [10, 20, 30, 40]


def test_crop_box_rejects_invalid_coordinates():
    try:
        CropBox(0.8, 0.2, 0.4, 0.9)
    except ValueError as error:
        assert "x0" in str(error)
    else:
        raise AssertionError("invalid CropBox must raise ValueError")


def test_motion_score_is_normalized():
    black = np.zeros((16, 16, 3), dtype=np.uint8)
    white = np.full((16, 16, 3), 255, dtype=np.uint8)

    assert motion_score(black, black) == 0.0
    assert motion_score(black, white) == 1.0


def test_selects_first_frame_and_stable_frame_after_motion():
    scores = [0.0, 0.02, 0.31, 0.24, 0.03, 0.02, 0.28, 0.01]

    indices = select_stable_change_indices(
        scores,
        motion_threshold=0.20,
        stable_threshold=0.05,
    )

    assert indices == [0, 4, 7]


def test_template_recognizer_matches_saved_template(tmp_path):
    tile = np.full((64, 48, 3), 240, dtype=np.uint8)
    cv2.circle(tile, (24, 32), 12, (20, 20, 20), thickness=4)

    recognizer = TemplateTileRecognizer(tmp_path, confidence_threshold=0.5)
    saved_path = recognizer.save_template("1p", tile)
    label, confidence = recognizer.recognize(tile)

    assert saved_path.exists()
    assert label == "1p"
    assert confidence >= 0.99


def test_split_tile_grid_returns_requested_review_crops():
    hand = np.zeros((60, 140, 3), dtype=np.uint8)

    candidates = split_tile_grid(hand, columns=14)

    assert len(candidates) == 14
    assert all(candidate.image.shape == (60, 10, 3) for candidate in candidates)
    assert candidates[0].box == (0, 0, 10, 60)
    assert candidates[-1].box == (130, 0, 10, 60)


def test_analyze_recorded_video_returns_all_four_players(tmp_path):
    video_path = tmp_path / "one_hand.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (160, 120),
    )
    assert writer.isOpened()
    frames = [
        np.zeros((120, 160, 3), dtype=np.uint8),
        np.zeros((120, 160, 3), dtype=np.uint8),
        np.full((120, 160, 3), 255, dtype=np.uint8),
        np.full((120, 160, 3), 255, dtype=np.uint8),
        np.full((120, 160, 3), 255, dtype=np.uint8),
    ]
    for frame in frames:
        writer.write(frame)
    writer.release()

    recognizer = TemplateTileRecognizer(tmp_path / "templates")
    analysis = analyze_video(
        video_path=video_path,
        start_ms=0,
        end_ms=400,
        recognizer=recognizer,
        sample_interval_ms=100,
        motion_threshold=0.2,
        stable_threshold=0.05,
    )

    assert analysis.sampled_count == 5
    assert len(analysis.snapshots) >= 2
    assert all(set(snapshot.players) == {0, 1, 2, 3} for snapshot in analysis.snapshots)


def test_parse_tile_string_supports_manual_unknown_values():
    assert parse_tile_string("1m, 2m 5pr ?") == ["1m", "2m", "5pr", "?"]


def test_infer_events_from_draw_and_discard_transition():
    observations = [
        {
            "timestamp_ms": 1_000,
            "player": 0,
            "tiles": ["1m", "2m", "3m"],
            "source_frame": 30,
            "confidence": 0.9,
        },
        {
            "timestamp_ms": 2_000,
            "player": 0,
            "tiles": ["1m", "3m", "4p"],
            "source_frame": 60,
            "confidence": 0.8,
        },
    ]

    events = infer_events(observations)

    assert [event["type"] for event in events] == ["tsumo", "dahai"]
    assert events[0]["pai"] == "4p"
    assert events[1]["pai"] == "2m"
    assert all(event["review_required"] for event in events)


def test_build_draft_and_export_mjai_jsonl():
    metadata = RoundMetadata(
        bakaze="E",
        kyoku=1,
        honba=1,
        kyotaku=0,
        oya=0,
        scores=[25_000, 25_000, 25_000, 25_000],
    )
    events = [
        {
            "id": "event-0001",
            "type": "dahai",
            "timestamp_ms": 3_000,
            "actor": 0,
            "pai": "9s",
            "tsumogiri": False,
            "confidence": 0.7,
            "source_frame": 90,
            "review_required": True,
        }
    ]

    draft = build_draft(
        metadata=metadata,
        source_video="round.mp4",
        start_ms=0,
        end_ms=60_000,
        events=events,
    )
    lines = to_mjai_jsonl(draft).splitlines()
    start_event = json.loads(lines[0])
    discard_event = json.loads(lines[1])

    assert draft["schema_version"] == "1.0"
    assert draft["round"]["honba"] == 1
    assert start_event["type"] == "start_kyoku"
    assert start_event["honba"] == 1
    assert discard_event == {
        "type": "dahai",
        "actor": 0,
        "pai": "9s",
        "tsumogiri": False,
    }


def test_review_timestamp_maps_original_time_to_interval_clip():
    assert format_timestamp_ms(234_567) == "03:54.567"
    assert (
        resolve_video_timestamp_ms(
            234_000,
            source_start_ms=220_000,
            source_end_ms=600_000,
            video_duration_ms=380_000,
        )
        == 14_000
    )
    assert (
        resolve_video_timestamp_ms(
            234_000,
            source_start_ms=220_000,
            source_end_ms=600_000,
            video_duration_ms=900_000,
        )
        == 234_000
    )


def test_review_selects_nearest_observation_for_each_view():
    observations = [
        {"timestamp_ms": 1_000, "view": 0, "tiles": ["1m"]},
        {"timestamp_ms": 3_000, "view": 0, "tiles": ["2m"]},
        {"timestamp_ms": 2_500, "view": 1, "tiles": ["3m"]},
    ]

    nearest = nearest_observations_by_view(observations, 2_200)

    assert nearest[0]["tiles"] == ["2m"]
    assert nearest[1]["tiles"] == ["3m"]


def test_review_overlay_and_hand_previews_keep_displayable_shapes():
    frame = np.full((1080, 1920, 3), 96, dtype=np.uint8)
    seat_map = {0: 0, 1: 3, 2: 1, 3: 2}
    event = {
        "timestamp_ms": 234_000,
        "type": "dahai",
        "actor": 0,
        "pai": "1s",
        "confidence": 0.72,
    }
    observations = {
        view: {
            "timestamp_ms": 234_000,
            "view": view,
            "player": seat_map[view],
            "tiles": ["1m"] * 13,
            "confidence": 0.72,
            "detection_boxes": [
                [80 + index * 42, 210 - index * 5, 34, 70]
                for index in range(13)
            ],
        }
        for view in range(4)
    }

    scene = draw_scene_overlay(
        frame,
        event,
        seat_map,
        observations=observations,
    )
    hands = draw_hand_previews(frame, observations, seat_map, active_actor=0)

    assert scene.shape == frame.shape
    assert set(hands) == {0, 1, 2, 3}
    assert all(image.shape == (130, 624, 3) for image in hands.values())
