"""Recorded-video analysis for a fixed four-player riichi broadcast layout."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.mahjong_tiles import (
    TemplateTileRecognizer,
    TileCandidate,
    find_tile_candidates,
    split_tile_grid,
)


@dataclass(frozen=True)
class CropBox:
    """Normalized crop coordinates in the range 0..1."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if not (
            0.0 <= self.x0 < self.x1 <= 1.0
            and 0.0 <= self.y0 < self.y1 <= 1.0
        ):
            raise ValueError("CropBox requires 0 <= x0 < x1 <= 1 and y0 < y1")


DEFAULT_QUADRANTS = {
    0: CropBox(0.0, 0.0, 0.5, 0.5),
    1: CropBox(0.5, 0.0, 1.0, 0.5),
    2: CropBox(0.0, 0.5, 0.5, 1.0),
    3: CropBox(0.5, 0.5, 1.0, 1.0),
}
DEFAULT_HAND_CROP = CropBox(0.05, 0.38, 0.95, 0.94)


@dataclass
class PlayerObservation:
    player: int
    hand_image: np.ndarray
    candidates: list[TileCandidate]
    tiles: list[str]
    confidence: float


@dataclass
class AnalyzedSnapshot:
    timestamp_ms: int
    frame_index: int
    frame: np.ndarray
    motion: float
    players: dict[int, PlayerObservation] = field(default_factory=dict)


@dataclass
class VideoAnalysis:
    fps: float
    frame_count: int
    duration_ms: int
    sampled_count: int
    snapshots: list[AnalyzedSnapshot]


def crop_normalized(image: np.ndarray, box: CropBox) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("image must be a non-empty image")
    height, width = image.shape[:2]
    x0 = round(box.x0 * width)
    y0 = round(box.y0 * height)
    x1 = round(box.x1 * width)
    y1 = round(box.y1 * height)
    return image[y0:y1, x0:x1].copy()


def split_four_players(
    frame: np.ndarray,
    quadrants: dict[int, CropBox] | None = None,
) -> dict[int, np.ndarray]:
    layout = quadrants or DEFAULT_QUADRANTS
    if set(layout) != {0, 1, 2, 3}:
        raise ValueError("quadrants must define players 0, 1, 2 and 3")
    return {player: crop_normalized(frame, layout[player]) for player in range(4)}


def motion_score(previous: np.ndarray, current: np.ndarray) -> float:
    if previous is None or current is None:
        raise ValueError("previous and current images are required")
    if previous.shape != current.shape:
        current = cv2.resize(
            current,
            (previous.shape[1], previous.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    difference = cv2.absdiff(previous_gray, current_gray)
    return float(np.mean(difference) / 255.0)


def select_stable_change_indices(
    scores: list[float],
    motion_threshold: float = 0.12,
    stable_threshold: float = 0.04,
) -> list[int]:
    """Return the first sample and stable samples following visible motion."""

    if not scores:
        return []
    if stable_threshold >= motion_threshold:
        raise ValueError("stable_threshold must be lower than motion_threshold")

    selected = [0]
    motion_pending = False
    for index, score in enumerate(scores[1:], start=1):
        if score >= motion_threshold:
            motion_pending = True
        elif motion_pending and score <= stable_threshold:
            selected.append(index)
            motion_pending = False
    if len(scores) > 1 and selected[-1] != len(scores) - 1:
        selected.append(len(scores) - 1)
    return selected


def read_video_metadata(video_path: str | Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"cannot open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    duration_ms = round(frame_count / fps * 1000) if fps > 0 else 0
    return {
        "fps": fps,
        "frame_count": frame_count,
        "duration_ms": duration_ms,
    }


def _sample_video(
    video_path: str | Path,
    start_ms: int,
    end_ms: int,
    sample_interval_ms: int,
    max_samples: int,
) -> tuple[dict[str, int | float], list[tuple[int, int, np.ndarray]]]:
    metadata = read_video_metadata(video_path)
    duration_ms = int(metadata["duration_ms"])
    if start_ms < 0 or end_ms <= start_ms:
        raise ValueError("end_ms must be greater than start_ms")
    if duration_ms and end_ms > duration_ms:
        raise ValueError("end_ms exceeds video duration")
    if sample_interval_ms < 100:
        raise ValueError("sample_interval_ms must be at least 100")
    requested_samples = (end_ms - start_ms) // sample_interval_ms + 1
    if requested_samples > max_samples:
        raise ValueError(
            f"selected interval requires {requested_samples} samples; "
            f"increase the sample interval to stay within {max_samples}"
        )

    capture = cv2.VideoCapture(str(video_path))
    samples = []
    timestamp_ms = start_ms
    while timestamp_ms <= end_ms and len(samples) < max_samples:
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp_ms)
        success, frame = capture.read()
        if not success:
            break
        frame_index = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        samples.append((timestamp_ms, frame_index, frame))
        timestamp_ms += sample_interval_ms
    capture.release()
    return metadata, samples


def analyze_video(
    video_path: str | Path,
    start_ms: int,
    end_ms: int,
    recognizer: TemplateTileRecognizer,
    sample_interval_ms: int = 500,
    motion_threshold: float = 0.12,
    stable_threshold: float = 0.04,
    hand_crop: CropBox = DEFAULT_HAND_CROP,
    quadrants: dict[int, CropBox] | None = None,
    max_samples: int = 720,
    max_snapshots: int = 60,
    candidate_mode: str = "contours",
    grid_columns: int = 14,
) -> VideoAnalysis:
    """Analyze one selected hand/honba interval from a local recording."""

    if candidate_mode not in {"contours", "fixed_grid"}:
        raise ValueError("candidate_mode must be contours or fixed_grid")

    metadata, samples = _sample_video(
        video_path,
        start_ms,
        end_ms,
        sample_interval_ms,
        max_samples,
    )
    if not samples:
        raise ValueError("no frames could be read from the selected interval")

    hand_samples: list[dict[int, np.ndarray]] = []
    scores = [0.0]
    previous_hands: dict[int, np.ndarray] | None = None
    for _, _, frame in samples:
        players = split_four_players(frame, quadrants)
        hands = {
            player: crop_normalized(player_image, hand_crop)
            for player, player_image in players.items()
        }
        hand_samples.append(hands)
        if previous_hands is not None:
            scores.append(
                max(
                    motion_score(previous_hands[player], hands[player])
                    for player in range(4)
                )
            )
        previous_hands = hands

    selected_indices = select_stable_change_indices(
        scores,
        motion_threshold=motion_threshold,
        stable_threshold=stable_threshold,
    )
    if len(selected_indices) > max_snapshots:
        positions = np.linspace(
            0,
            len(selected_indices) - 1,
            max_snapshots,
            dtype=int,
        )
        selected_indices = [selected_indices[position] for position in positions]

    snapshots = []
    for sample_index in selected_indices:
        timestamp_ms, frame_index, frame = samples[sample_index]
        player_observations = {}
        for player in range(4):
            hand_image = hand_samples[sample_index][player]
            if candidate_mode == "fixed_grid":
                candidates = split_tile_grid(hand_image, columns=grid_columns)
            else:
                candidates = find_tile_candidates(hand_image)
            tiles, confidence = recognizer.recognize_many(candidates)
            player_observations[player] = PlayerObservation(
                player=player,
                hand_image=hand_image,
                candidates=candidates,
                tiles=tiles,
                confidence=confidence,
            )
        snapshots.append(
            AnalyzedSnapshot(
                timestamp_ms=timestamp_ms,
                frame_index=frame_index,
                frame=frame,
                motion=scores[sample_index],
                players=player_observations,
            )
        )

    return VideoAnalysis(
        fps=float(metadata["fps"]),
        frame_count=int(metadata["frame_count"]),
        duration_ms=int(metadata["duration_ms"]),
        sampled_count=len(samples),
        snapshots=snapshots,
    )
