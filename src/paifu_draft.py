"""Editable normalized paifu draft and MJAI-compatible JSONL export."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from typing import Any, Iterable

from src.mahjong_tiles import TILE_CODE_SET


EDITORIAL_FIELDS = {
    "id",
    "timestamp_ms",
    "confidence",
    "source_frame",
    "review_required",
    "note",
}


@dataclass(frozen=True)
class RoundMetadata:
    bakaze: str
    kyoku: int
    honba: int
    kyotaku: int
    oya: int
    scores: list[int]

    def __post_init__(self) -> None:
        if self.bakaze not in {"E", "S", "W", "N"}:
            raise ValueError("bakaze must be E, S, W or N")
        if not 1 <= self.kyoku <= 4:
            raise ValueError("kyoku must be between 1 and 4")
        if self.honba < 0 or self.kyotaku < 0:
            raise ValueError("honba and kyotaku cannot be negative")
        if self.oya not in range(4):
            raise ValueError("oya must be between 0 and 3")
        if len(self.scores) != 4:
            raise ValueError("scores must contain four values")


def parse_tile_string(value: str | Iterable[str]) -> list[str]:
    """Parse whitespace/comma-separated MJAI tile codes.

    ``?`` is kept as an explicit unknown value so incomplete recognition remains
    editable instead of being silently discarded.
    """

    if isinstance(value, str):
        values = value.replace(",", " ").split()
    else:
        values = [str(item).strip() for item in value]
    invalid = [tile for tile in values if tile not in TILE_CODE_SET and tile != "?"]
    if invalid:
        raise ValueError(f"unsupported tile code(s): {', '.join(invalid)}")
    return values


def _multiset_delta(
    previous: list[str],
    current: list[str],
) -> tuple[list[str], list[str]]:
    previous_counts = Counter(tile for tile in previous if tile != "?")
    current_counts = Counter(tile for tile in current if tile != "?")
    added = list((current_counts - previous_counts).elements())
    removed = list((previous_counts - current_counts).elements())
    return added, removed


def infer_events(observations: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Infer conservative draw/discard events from edited stable hand snapshots."""

    by_player: dict[int, list[dict[str, Any]]] = {player: [] for player in range(4)}
    for observation in observations:
        player = int(observation["player"])
        if player not in by_player:
            raise ValueError("player must be between 0 and 3")
        item = dict(observation)
        item["tiles"] = parse_tile_string(item.get("tiles", []))
        by_player[player].append(item)

    inferred: list[dict[str, Any]] = []
    for player, player_observations in by_player.items():
        ordered = sorted(
            player_observations,
            key=lambda item: int(item["timestamp_ms"]),
        )
        for previous, current in zip(ordered, ordered[1:]):
            added, removed = _multiset_delta(previous["tiles"], current["tiles"])
            timestamp_ms = int(current["timestamp_ms"])
            frame = int(current.get("source_frame", 0))
            confidence = round(
                min(
                    float(previous.get("confidence", 0.0)),
                    float(current.get("confidence", 0.0)),
                ),
                4,
            )
            base = {
                "timestamp_ms": timestamp_ms,
                "actor": player,
                "confidence": confidence,
                "source_frame": frame,
                "review_required": True,
            }
            if len(added) == 1:
                inferred.append({"type": "tsumo", "pai": added[0], **base})
            if len(removed) == 1:
                tsumogiri = len(added) == 1 and added[0] == removed[0]
                inferred.append(
                    {
                        "type": "dahai",
                        "pai": removed[0],
                        "tsumogiri": tsumogiri,
                        **base,
                    }
                )
            if len(added) > 1 or len(removed) > 1:
                inferred.append(
                    {
                        "type": "note",
                        **base,
                        "note": (
                            "여러 패가 동시에 변했습니다. 치/퐁/깡 또는 오인식을 "
                            f"확인하세요. added={added}, removed={removed}"
                        ),
                    }
                )

    inferred.sort(
        key=lambda event: (
            int(event["timestamp_ms"]),
            0 if event["type"] == "tsumo" else 1,
            int(event["actor"]),
        )
    )
    for index, event in enumerate(inferred, start=1):
        event["id"] = f"event-{index:04d}"
    return inferred


def _start_kyoku_event(metadata: RoundMetadata) -> dict[str, Any]:
    return {
        "type": "start_kyoku",
        "bakaze": metadata.bakaze,
        "kyoku": metadata.kyoku,
        "honba": metadata.honba,
        "kyotaku": metadata.kyotaku,
        "oya": metadata.oya,
        "scores": metadata.scores,
    }


def build_draft(
    metadata: RoundMetadata,
    source_video: str,
    start_ms: int,
    end_ms: int,
    events: Iterable[dict[str, Any]],
    observations: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if end_ms <= start_ms:
        raise ValueError("end_ms must be greater than start_ms")
    normalized_events = [dict(event) for event in events]
    for index, event in enumerate(normalized_events, start=1):
        event.setdefault("id", f"event-{index:04d}")
        event.setdefault("review_required", True)
    return {
        "schema_version": "1.0",
        "format": "editable-riichi-paifu-draft",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "kind": "recorded_video",
            "file_name": source_video,
            "start_ms": int(start_ms),
            "end_ms": int(end_ms),
        },
        "players": [
            {"id": player, "name": f"player_{player}"}
            for player in range(4)
        ],
        "round": asdict(metadata),
        "observations": list(observations or []),
        "events": normalized_events,
    }


def to_mjai_events(draft: dict[str, Any]) -> list[dict[str, Any]]:
    metadata = RoundMetadata(**draft["round"])
    result = [_start_kyoku_event(metadata)]
    for event in draft.get("events", []):
        if event.get("type") == "note":
            continue
        clean = {
            key: value
            for key, value in event.items()
            if key not in EDITORIAL_FIELDS and value not in ("", None)
        }
        result.append(clean)
    return result


def to_mjai_jsonl(draft: dict[str, Any]) -> str:
    return "\n".join(
        json.dumps(event, ensure_ascii=False)
        for event in to_mjai_events(draft)
    )
