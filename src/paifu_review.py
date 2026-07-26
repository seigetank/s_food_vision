"""Visual review helpers for synchronizing paifu events with recorded video."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.mahjong_video import split_four_players


SEAT_LABELS = {0: "EAST", 1: "SOUTH", 2: "WEST", 3: "NORTH"}
EVENT_LABELS = {
    "tsumo": "DRAW",
    "dahai": "DISCARD",
    "chi": "CHI",
    "pon": "PON",
    "daiminkan": "OPEN KAN",
    "ankan": "CLOSED KAN",
    "kakan": "ADDED KAN",
    "reach": "RIICHI",
    "reach_accepted": "RIICHI ACCEPTED",
    "hora": "WIN",
    "ryukyoku": "DRAW GAME",
    "end_kyoku": "ROUND END",
    "note": "REVIEW NOTE",
}


def format_timestamp_ms(timestamp_ms: int) -> str:
    """Format a millisecond timestamp as HH:MM:SS.mmm or MM:SS.mmm."""

    timestamp_ms = max(0, int(timestamp_ms))
    total_seconds, milliseconds = divmod(timestamp_ms, 1000)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
    return f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def resolve_video_timestamp_ms(
    event_timestamp_ms: int,
    *,
    source_start_ms: int,
    source_end_ms: int,
    video_duration_ms: int,
) -> int:
    """Map an original-video event timestamp onto the currently loaded video.

    Saved week-four results use timestamps from the original video. A review clip
    may contain only the selected interval, so its media timeline starts at zero.
    """

    event_timestamp_ms = int(event_timestamp_ms)
    source_start_ms = max(0, int(source_start_ms))
    source_end_ms = max(source_start_ms, int(source_end_ms))
    video_duration_ms = max(0, int(video_duration_ms))
    interval_ms = source_end_ms - source_start_ms
    tolerance_ms = max(3_000, round(interval_ms * 0.03))
    is_interval_clip = (
        interval_ms > 0
        and abs(video_duration_ms - interval_ms) <= tolerance_ms
    )
    mapped = (
        event_timestamp_ms - source_start_ms
        if is_interval_clip
        else event_timestamp_ms
    )
    return max(0, min(mapped, video_duration_ms))


def nearest_observations_by_view(
    observations: Iterable[Mapping[str, Any]],
    timestamp_ms: int,
) -> dict[int, dict[str, Any]]:
    """Return the closest hand observation for each of the four video views."""

    nearest: dict[int, tuple[int, dict[str, Any]]] = {}
    for raw_observation in observations:
        if "view" not in raw_observation or "timestamp_ms" not in raw_observation:
            continue
        observation = dict(raw_observation)
        view = int(observation["view"])
        distance = abs(int(observation["timestamp_ms"]) - int(timestamp_ms))
        if view not in nearest or distance < nearest[view][0]:
            nearest[view] = (distance, observation)
    return {view: item[1] for view, item in nearest.items()}


def read_video_frame(
    video_path: str | Path,
    timestamp_ms: int,
) -> tuple[np.ndarray, int]:
    """Read one frame at a media-timeline timestamp."""

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open video: {video_path}")
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0, int(timestamp_ms)))
        ok, frame = capture.read()
        if not ok or frame is None:
            raise ValueError(
                f"cannot read video at {format_timestamp_ms(timestamp_ms)}"
            )
        frame_index = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        return frame, max(0, frame_index)
    finally:
        capture.release()


def _seat_to_view(seat_map: Mapping[int, int]) -> dict[int, int]:
    return {int(seat): int(view) for view, seat in seat_map.items()}


def _view_bounds(
    frame: np.ndarray,
    view: int,
) -> tuple[int, int, int, int]:
    height, width = frame.shape[:2]
    half_width = width // 2
    half_height = height // 2
    x0 = half_width if view in (1, 3) else 0
    y0 = half_height if view in (2, 3) else 0
    x1 = width if view in (1, 3) else half_width
    y1 = height if view in (2, 3) else half_height
    return x0, y0, x1, y1


def _confidence_color(confidence: float, unknown: bool = False) -> tuple[int, int, int]:
    if unknown:
        return (60, 70, 235)
    if confidence >= 0.65:
        return (80, 210, 90)
    if confidence >= 0.35:
        return (40, 190, 245)
    return (55, 120, 245)


def draw_scene_overlay(
    frame: np.ndarray,
    event: Mapping[str, Any],
    seat_map: Mapping[int, int],
    observations: Mapping[int, Mapping[str, Any]] | None = None,
) -> np.ndarray:
    """Draw player quadrants, YOLO tile boxes, and the selected event."""

    preview = frame.copy()
    overlay = preview.copy()
    height, width = preview.shape[:2]
    banner_height = max(48, round(height * 0.075))
    cv2.rectangle(overlay, (0, 0), (width, banner_height), (12, 17, 28), -1)
    preview = cv2.addWeighted(overlay, 0.78, preview, 0.22, 0)

    seat_to_view = _seat_to_view(seat_map)
    actor = event.get("actor")
    active_view = seat_to_view.get(int(actor)) if actor is not None else None
    for view in range(4):
        x0, y0, x1, y1 = _view_bounds(preview, view)
        seat = int(seat_map.get(view, view))
        is_active = view == active_view
        color = (40, 210, 250) if is_active else (135, 145, 160)
        thickness = max(2, round(width / 420)) if is_active else 1
        cv2.rectangle(preview, (x0, y0), (x1 - 1, y1 - 1), color, thickness)

        observation = dict((observations or {}).get(view, {}))
        for raw_box in observation.get("detection_boxes", []):
            if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
                continue
            box_x, box_y, box_width, box_height = [
                max(0, int(round(value))) for value in raw_box
            ]
            if box_width == 0 or box_height == 0:
                continue
            cv2.rectangle(
                preview,
                (x0 + box_x, y0 + box_y),
                (
                    min(x1 - 1, x0 + box_x + box_width),
                    min(y1 - 1, y0 + box_y + box_height),
                ),
                color,
                max(2, thickness),
                cv2.LINE_AA,
            )
        label_y = min(y1 - 8, y0 + 25)
        cv2.putText(
            preview,
            f"{SEAT_LABELS.get(seat, f'SEAT {seat}')} / VIEW {view}",
            (x0 + 10, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    event_type = str(event.get("type", "note"))
    event_label = EVENT_LABELS.get(event_type, event_type.upper())
    timestamp = format_timestamp_ms(int(event.get("timestamp_ms", 0)))
    seat_text = (
        SEAT_LABELS.get(int(actor), f"SEAT {actor}")
        if actor is not None
        else "SYSTEM"
    )
    tile = str(event.get("pai") or "-")
    confidence = float(event.get("confidence", 0.0))
    title = f"{timestamp}  |  {event_label}  |  {seat_text}  |  TILE {tile}"
    cv2.putText(
        preview,
        title,
        (18, round(banner_height * 0.66)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.55, width / 1800),
        (245, 248, 252),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        preview,
        f"confidence {confidence:.3f}",
        (max(18, width - 230), round(banner_height * 0.66)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        _confidence_color(confidence, tile == "?"),
        2,
        cv2.LINE_AA,
    )
    return preview


def draw_hand_previews(
    frame: np.ndarray,
    observations: Mapping[int, Mapping[str, Any]],
    seat_map: Mapping[int, int],
    active_actor: int | None = None,
) -> dict[int, np.ndarray]:
    """Show only YOLO-detected tile crops; never split a fixed hand region."""

    players = split_four_players(frame)
    previews: dict[int, np.ndarray] = {}
    for view in range(4):
        player_image = players[view]
        observation = dict(observations.get(view, {}))
        raw_boxes = observation.get("detection_boxes", [])
        boxes = []
        for raw_box in raw_boxes:
            if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
                continue
            x, y, width, height = [int(round(value)) for value in raw_box]
            left = max(0, x)
            top = max(0, y)
            right = min(player_image.shape[1], x + max(0, width))
            bottom = min(player_image.shape[0], y + max(0, height))
            if right > left and bottom > top:
                boxes.append((left, top, right, bottom))

        strip_height = 96
        strip_width = 624
        footer_height = 34
        canvas = np.full(
            (strip_height + footer_height, strip_width, 3),
            (17, 23, 35),
            dtype=np.uint8,
        )
        raw_tiles = observation.get("tiles", [])
        tiles = (
            str(raw_tiles).split()
            if isinstance(raw_tiles, str)
            else [str(tile) for tile in raw_tiles]
        )
        confidence = float(observation.get("confidence", 0.0))
        seat = int(seat_map.get(view, view))
        is_active = active_actor is not None and seat == int(active_actor)

        if boxes:
            slot_width = max(1, strip_width // len(boxes))
            for index, (left, top, right, bottom) in enumerate(boxes):
                crop = player_image[top:bottom, left:right]
                target_left = index * slot_width
                target_right = (
                    strip_width
                    if index == len(boxes) - 1
                    else min(strip_width, (index + 1) * slot_width)
                )
                available_width = max(1, target_right - target_left - 4)
                scale = min(
                    available_width / crop.shape[1],
                    (strip_height - 6) / crop.shape[0],
                )
                resized_width = max(1, round(crop.shape[1] * scale))
                resized_height = max(1, round(crop.shape[0] * scale))
                resized = cv2.resize(
                    crop,
                    (resized_width, resized_height),
                    interpolation=cv2.INTER_AREA,
                )
                paste_x = target_left + max(
                    2,
                    (target_right - target_left - resized_width) // 2,
                )
                paste_y = max(3, strip_height - resized_height)
                canvas[
                    paste_y : paste_y + resized_height,
                    paste_x : paste_x + resized_width,
                ] = resized
        else:
            canvas[:strip_height] = cv2.resize(
                player_image,
                (strip_width, strip_height),
                interpolation=cv2.INTER_AREA,
            )

        display_count = len(boxes) if boxes else min(len(tiles), 14)
        slot_width = strip_width / max(1, display_count)
        for index in range(display_count):
            x0 = round(index * slot_width)
            x1 = round((index + 1) * slot_width)
            tile = tiles[index] if index < len(tiles) else "?"
            color = _confidence_color(confidence, tile == "?")
            border_width = 3 if is_active else 2
            cv2.rectangle(
                canvas,
                (x0 + 1, 1),
                (max(x0 + 2, x1 - 2), strip_height - 2),
                color,
                border_width,
            )
            text_size = cv2.getTextSize(
                tile,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                1,
            )[0]
            text_x = x0 + max(2, (x1 - x0 - text_size[0]) // 2)
            cv2.putText(
                canvas,
                tile,
                (text_x, strip_height + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )

        label = (
            f"{SEAT_LABELS.get(seat, f'SEAT {seat}')}  "
            f"confidence {confidence:.3f}"
        )
        cv2.putText(
            canvas,
            label,
            (6, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (40, 210, 250) if is_active else (235, 240, 248),
            1,
            cv2.LINE_AA,
        )
        previews[view] = canvas
    return previews
