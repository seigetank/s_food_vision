"""Streamlit UI for creating an editable paifu draft from a recorded video."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.auto_paifu import generate_kml_paifu_draft
from src.mahjong_assets import download_reference_assets
from src.mahjong_tiles import (
    TILE_CODES,
    TemplateTileRecognizer,
    draw_tile_candidates,
)
from src.mahjong_video import (
    CropBox,
    analyze_video,
    read_video_metadata,
)
from src.paifu_draft import (
    RoundMetadata,
    build_draft,
    infer_events,
    parse_tile_string,
    to_mjai_jsonl,
)
from src.paifu_review import (
    EVENT_LABELS,
    SEAT_LABELS,
    draw_hand_previews,
    draw_scene_overlay,
    format_timestamp_ms,
    nearest_observations_by_view,
    read_video_frame,
    resolve_video_timestamp_ms,
)


PROJECT_ROOT = Path(__file__).resolve().parent
TEMPLATE_ROOT = PROJECT_ROOT / "data" / "mahjong_templates"
REFERENCE_ROOT = PROJECT_ROOT / "data" / "mahjong_reference"
CACHE_ROOT = PROJECT_ROOT / "outputs" / "week4_cache"
EVENT_TYPES = [
    "tsumo",
    "dahai",
    "chi",
    "pon",
    "daiminkan",
    "ankan",
    "kakan",
    "reach",
    "reach_accepted",
    "hora",
    "ryukyoku",
    "end_kyoku",
    "note",
]
EVENT_COLUMNS = [
    "id",
    "type",
    "timestamp_ms",
    "actor",
    "pai",
    "tsumogiri",
    "confidence",
    "source_frame",
    "review_required",
    "note",
    "extra_json",
]
VIDEO_PRESETS = {
    "2022 KML Final 1차전.mp4": {
        "start_seconds": 220.0,
        "end_seconds": 600.0,
        "sample_interval": 1.0,
        "hand_crop": (0.25, 0.20, 0.98, 0.76),
        "bakaze": "E",
        "kyoku": 1,
        "honba": 0,
        "kyotaku": 0,
        "oya": 0,
        "scores": [25_000, 25_000, 25_000, 25_000],
        "seat_map": {0: 0, 1: 3, 2: 1, 3: 2},
        "description": "동1국 0본장 검수 구간 03:40~10:00",
    }
}


def _save_uploaded_video(uploaded_file: Any) -> Path:
    content = uploaded_file.getvalue()
    digest = hashlib.sha256(content).hexdigest()[:16]
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    video_path = CACHE_ROOT / f"{digest}{suffix}"
    if not video_path.exists():
        video_path.write_bytes(content)
    return video_path


def _bgr_to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _find_companion_draft(video_path: Path) -> Path | None:
    for file_name in (
        "paifu_draft_with_discards.json",
        "paifu_draft.json",
        f"{video_path.stem}.json",
    ):
        candidate = video_path.parent / file_name
        if candidate.is_file():
            return candidate
    return None


def _load_draft_into_session(draft: dict[str, Any]) -> None:
    events = draft.get("events")
    observations = draft.get("observations")
    source = draft.get("source")
    if not isinstance(events, list) or not isinstance(observations, list):
        raise ValueError("패보 JSON에 events와 observations 배열이 필요합니다.")
    if not isinstance(source, dict):
        raise ValueError("패보 JSON에 source 객체가 필요합니다.")

    observation_rows = []
    for observation in observations:
        if not isinstance(observation, dict):
            continue
        tiles = observation.get("tiles", [])
        observation_rows.append(
            {
                **observation,
                "tiles": (
                    " ".join(str(tile) for tile in tiles)
                    if isinstance(tiles, list)
                    else str(tiles)
                ),
            }
        )
    if not observation_rows:
        raise ValueError("검수할 손패 관측값이 없습니다.")

    automation = draft.get("automation", {})
    raw_seat_map = (
        automation.get("seat_map", {})
        if isinstance(automation, dict)
        else {}
    )
    seat_map = {int(view): int(seat) for view, seat in raw_seat_map.items()}
    if set(seat_map) != {0, 1, 2, 3}:
        seat_map = {}
        for observation in observation_rows:
            if "view" in observation and "player" in observation:
                seat_map[int(observation["view"])] = int(observation["player"])
    if set(seat_map) != {0, 1, 2, 3}:
        seat_map = {view: view for view in range(4)}

    st.session_state.pop("week4_analysis", None)
    st.session_state["week4_imported_draft"] = draft
    st.session_state["week4_source_name"] = str(
        source.get("file_name", "recorded_video")
    )
    st.session_state["week4_interval"] = (
        int(source.get("start_ms", 0)),
        int(source.get("end_ms", 0)),
    )
    st.session_state["week4_seat_map"] = seat_map
    st.session_state["week4_pending_seat_map"] = seat_map
    st.session_state["week4_observation_rows"] = observation_rows
    st.session_state["week4_event_rows"] = _event_rows(
        [event for event in events if isinstance(event, dict)]
    )
    st.session_state["week4_auto_context"] = {
        key: draft[key]
        for key in ("automation", "subtitle_observations")
        if key in draft
    }
    for key in (
        "observation_editor",
        "event_editor",
        "week4_review_event",
    ):
        st.session_state.pop(key, None)


@st.cache_data(max_entries=48, show_spinner=False)
def _cached_review_frame(
    video_path: str,
    video_mtime_ns: int,
    timestamp_ms: int,
) -> tuple[np.ndarray, int]:
    del video_mtime_ns
    return read_video_frame(video_path, timestamp_ms)


def _event_option_label(index: int, event: dict[str, Any]) -> str:
    event_type = str(event.get("type", "note"))
    actor = event.get("actor")
    seat_label = (
        SEAT_LABELS.get(int(actor), f"seat {actor}")
        if actor is not None
        else "SYSTEM"
    )
    tile = str(event.get("pai") or "-")
    review_mark = "검수 필요" if event.get("review_required", True) else "확정"
    return (
        f"{index + 1:03d} · "
        f"{format_timestamp_ms(int(event.get('timestamp_ms', 0)))} · "
        f"{EVENT_LABELS.get(event_type, event_type.upper())} · "
        f"{seat_label} · {tile} · {review_mark}"
    )


def _render_video_review_studio(
    *,
    video_path: Path,
    video_metadata: dict[str, Any],
    event_rows: list[dict[str, Any]],
    observation_rows: list[dict[str, Any]],
    seat_map: dict[int, int],
    source_start_ms: int,
    source_end_ms: int,
) -> None:
    events = _edited_events(pd.DataFrame(event_rows, columns=EVENT_COLUMNS))
    observations = _edited_observations(pd.DataFrame(observation_rows))
    if not events:
        return

    st.markdown(
        """
        <style>
        div[data-testid="stMetric"] {
            background: linear-gradient(145deg, #111827, #1f2937);
            border: 1px solid #374151;
            border-radius: 12px;
            padding: 12px 14px;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] div {
            color: #f8fafc;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("영상·패보 동기화 검수 스튜디오")
    st.caption(
        "이벤트를 고르면 영상 재생 위치와 분석 프레임이 같은 시각으로 이동합니다. "
        "노란색은 현재 행동자, 빨간색은 미확인 패입니다."
    )

    controls = st.columns([1, 3])
    significant_only = controls[0].toggle(
        "주요 이벤트만",
        value=True,
        help="note 이벤트를 숨기고 쯔모·버림·화료·국 종료만 표시합니다.",
    )
    option_indices = [
        index
        for index, event in enumerate(events)
        if not significant_only or event.get("type") != "note"
    ]
    if not option_indices:
        st.info("선택 조건에 맞는 이벤트가 없습니다.")
        return
    selected_index = controls[1].selectbox(
        "패보 이벤트",
        option_indices,
        format_func=lambda index: _event_option_label(index, events[index]),
        key="week4_review_event",
        label_visibility="collapsed",
    )
    event = events[selected_index]
    event_timestamp_ms = int(event.get("timestamp_ms", 0))
    video_timestamp_ms = resolve_video_timestamp_ms(
        event_timestamp_ms,
        source_start_ms=source_start_ms,
        source_end_ms=source_end_ms,
        video_duration_ms=int(video_metadata["duration_ms"]),
    )
    file_stat = video_path.stat()
    frame, decoded_frame_index = _cached_review_frame(
        str(video_path),
        file_stat.st_mtime_ns,
        video_timestamp_ms,
    )
    nearby_observations = nearest_observations_by_view(
        observations,
        event_timestamp_ms,
    )
    actor = int(event["actor"]) if "actor" in event else None
    annotated_scene = draw_scene_overlay(
        frame,
        event,
        seat_map,
        observations=nearby_observations,
    )
    hand_previews = draw_hand_previews(
        frame,
        nearby_observations,
        seat_map,
        active_actor=actor,
    )

    metric_columns = st.columns(3)
    metric_columns[0].metric(
        "원본 시각",
        format_timestamp_ms(event_timestamp_ms),
    )
    metric_columns[1].metric(
        "재생 시각",
        format_timestamp_ms(video_timestamp_ms),
    )
    metric_columns[2].metric(
        "행동",
        EVENT_LABELS.get(
            str(event.get("type", "note")),
            str(event.get("type", "note")).upper(),
        ),
    )
    detail_metric_columns = st.columns(3)
    detail_metric_columns[0].metric(
        "플레이어",
        SEAT_LABELS.get(actor, "SYSTEM") if actor is not None else "SYSTEM",
    )
    detail_metric_columns[1].metric(
        "패",
        str(event.get("pai", "-")),
    )
    detail_metric_columns[2].metric(
        "신뢰도",
        f"{float(event.get('confidence', 0.0)):.3f}",
    )

    media_columns = st.columns(2)
    with media_columns[0]:
        st.markdown("##### 동기화 영상")
        st.video(
            str(video_path),
            start_time=max(0, video_timestamp_ms // 1000),
        )
    with media_columns[1]:
        st.markdown("##### 선택 이벤트 분석 프레임")
        st.image(
            _bgr_to_rgb(annotated_scene),
            caption=(
                f"media frame {decoded_frame_index:,} · "
                f"paifu source_frame {int(event.get('source_frame', 0)):,}"
            ),
            width="stretch",
        )

    st.markdown("##### 4인 손패 판정")
    st.caption(
        "각 칸 아래의 MJAI 코드가 인식 결과입니다. "
        "현재 결과에는 패별 신뢰도가 없어 관측 손패의 평균 신뢰도를 색상에 적용합니다."
    )
    for first_view in (0, 2):
        hand_columns = st.columns(2)
        for offset, column in enumerate(hand_columns):
            view = first_view + offset
            seat = int(seat_map.get(view, view))
            observation = nearby_observations.get(view, {})
            observation_time = int(observation.get("timestamp_ms", 0))
            with column:
                st.image(
                    _bgr_to_rgb(hand_previews[view]),
                    caption=(
                        f"{SEAT_LABELS.get(seat, f'seat {seat}')} · "
                        f"관측 {format_timestamp_ms(observation_time)}"
                    ),
                    width="stretch",
                )

    timeline_rows = []
    for index in option_indices:
        item = events[index]
        item_actor = item.get("actor")
        timeline_rows.append(
            {
                "현재": "▶" if index == selected_index else "",
                "시각": format_timestamp_ms(int(item.get("timestamp_ms", 0))),
                "행동": EVENT_LABELS.get(
                    str(item.get("type", "note")),
                    str(item.get("type", "note")).upper(),
                ),
                "플레이어": (
                    SEAT_LABELS.get(int(item_actor), str(item_actor))
                    if item_actor is not None
                    else "SYSTEM"
                ),
                "패": item.get("pai", ""),
                "신뢰도": round(float(item.get("confidence", 0.0)), 3),
                "검수": bool(item.get("review_required", True)),
            }
        )
    with st.expander("패보 타임라인 전체 보기", expanded=False):
        st.dataframe(
            pd.DataFrame(timeline_rows),
            hide_index=True,
            width="stretch",
            height=320,
        )


def _observation_rows(
    analysis,
    seat_map: dict[int, int],
) -> list[dict[str, Any]]:
    rows = []
    for snapshot in analysis.snapshots:
        for view, observation in snapshot.players.items():
            rows.append(
                {
                    "timestamp_ms": snapshot.timestamp_ms,
                    "view": view,
                    "player": seat_map[view],
                    "tiles": " ".join(observation.tiles),
                    "confidence": round(observation.confidence, 4),
                    "source_frame": snapshot.frame_index,
                    "review_required": (
                        not observation.tiles or "?" in observation.tiles
                    ),
                }
            )
    return rows


def _dataframe_records(table: pd.DataFrame) -> list[dict[str, Any]]:
    records = []
    for raw_record in table.to_dict("records"):
        record = {}
        for key, value in raw_record.items():
            if value is None or (not isinstance(value, list) and pd.isna(value)):
                continue
            if hasattr(value, "item"):
                value = value.item()
            record[key] = value
        records.append(record)
    return records


def _edited_observations(table: pd.DataFrame) -> list[dict[str, Any]]:
    observations = []
    for record in _dataframe_records(table):
        observation = {
            "timestamp_ms": int(record["timestamp_ms"]),
            "player": int(record["player"]),
            "view": int(record.get("view", record["player"])),
            "tiles": parse_tile_string(str(record.get("tiles", ""))),
            "confidence": float(record.get("confidence", 0.0)),
            "source_frame": int(record.get("source_frame", 0)),
            "review_required": bool(record.get("review_required", True)),
        }
        if "visibility" in record:
            observation["visibility"] = float(record["visibility"])
        observations.append(observation)
    return observations


def _event_rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    standard_keys = {
        "id",
        "type",
        "timestamp_ms",
        "actor",
        "pai",
        "tsumogiri",
        "confidence",
        "source_frame",
        "review_required",
        "note",
    }
    for event in events:
        extras = {
            key: value for key, value in event.items() if key not in standard_keys
        }
        rows.append(
            {
                "id": event.get("id", ""),
                "type": event.get("type", "note"),
                "timestamp_ms": event.get("timestamp_ms", 0),
                "actor": event.get("actor", 0),
                "pai": event.get("pai", ""),
                "tsumogiri": event.get("tsumogiri", False),
                "confidence": event.get("confidence", 0.0),
                "source_frame": event.get("source_frame", 0),
                "review_required": event.get("review_required", True),
                "note": event.get("note", ""),
                "extra_json": (
                    json.dumps(extras, ensure_ascii=False) if extras else ""
                ),
            }
        )
    return rows


def _edited_events(table: pd.DataFrame) -> list[dict[str, Any]]:
    events = []
    for index, record in enumerate(_dataframe_records(table), start=1):
        event_type = str(record.get("type", "")).strip()
        if not event_type:
            continue
        event: dict[str, Any] = {
            "id": str(record.get("id") or f"event-{index:04d}"),
            "type": event_type,
            "timestamp_ms": int(record.get("timestamp_ms", 0)),
            "review_required": bool(record.get("review_required", True)),
        }
        for integer_key in ("actor", "source_frame"):
            if integer_key in record and str(record[integer_key]) != "":
                event[integer_key] = int(record[integer_key])
        if record.get("pai"):
            event["pai"] = str(record["pai"]).strip()
        if "tsumogiri" in record:
            event["tsumogiri"] = bool(record["tsumogiri"])
        if "confidence" in record:
            event["confidence"] = float(record["confidence"])
        if record.get("note"):
            event["note"] = str(record["note"])
        if record.get("extra_json"):
            extras = json.loads(str(record["extra_json"]))
            if not isinstance(extras, dict):
                raise ValueError("extra_json must contain a JSON object")
            event.update(extras)
        events.append(event)
    return events


def _render_snapshot_preview(
    analysis,
    seat_map: dict[int, int],
) -> None:
    st.subheader("프레임·손패 후보 확인")
    selected = st.selectbox(
        "후보 시각",
        range(len(analysis.snapshots)),
        format_func=lambda index: (
            f"{analysis.snapshots[index].timestamp_ms / 1000:.1f}초 "
            f"(frame {analysis.snapshots[index].frame_index})"
        ),
    )
    snapshot = analysis.snapshots[selected]
    st.image(
        _bgr_to_rgb(snapshot.frame),
        caption=f"전체 화면 · motion={snapshot.motion:.3f}",
        width="stretch",
    )
    columns = st.columns(4)
    for view, column in enumerate(columns):
        observation = snapshot.players[view]
        preview = draw_tile_candidates(
            observation.hand_image,
            observation.candidates,
        )
        column.image(
            _bgr_to_rgb(preview),
            caption=(
                f"화면 {view} → seat {seat_map[view]} · "
                f"후보 {len(observation.candidates)}개"
            ),
            width="stretch",
        )

    st.markdown("##### 선택한 후보를 타일 템플릿으로 저장")
    template_player = st.selectbox(
        "플레이어",
        range(4),
        format_func=lambda value: f"화면 {value} → seat {seat_map[value]}",
        key="template_player",
    )
    candidates = snapshot.players[template_player].candidates
    if not candidates:
        st.info("이 손패 영역에서는 저장할 타일 후보를 찾지 못했습니다.")
    else:
        candidate_index = st.selectbox(
            "후보 번호",
            range(len(candidates)),
            format_func=lambda value: str(value + 1),
        )
        label = st.selectbox("정답 타일", TILE_CODES)
        st.image(
            _bgr_to_rgb(candidates[candidate_index].image),
            width=100,
            caption=(
                f"화면 {template_player} / seat {seat_map[template_player]} "
                f"후보 {candidate_index + 1}"
            ),
        )
        if st.button("이 이미지를 템플릿으로 저장"):
            recognizer = TemplateTileRecognizer(TEMPLATE_ROOT)
            saved = recognizer.save_template(label, candidates[candidate_index].image)
            st.success(
                f"{label} 템플릿을 저장했습니다: "
                f"{saved.relative_to(PROJECT_ROOT)}. 재분석하면 적용됩니다."
            )

    with st.expander("별도로 잘라 둔 타일 이미지 추가"):
        uploaded_tiles = st.file_uploader(
            "PNG/JPG 타일 이미지",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key="cropped_tile_upload",
        )
        uploaded_label = st.selectbox(
            "업로드 이미지의 정답 타일",
            TILE_CODES,
            key="uploaded_template_label",
        )
        if st.button("업로드 이미지를 템플릿으로 저장"):
            if not uploaded_tiles:
                st.warning("먼저 잘라 둔 타일 이미지를 선택하세요.")
            else:
                recognizer = TemplateTileRecognizer(TEMPLATE_ROOT)
                saved_count = 0
                for uploaded_tile in uploaded_tiles:
                    encoded = np.frombuffer(uploaded_tile.getvalue(), dtype=np.uint8)
                    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                    if image is not None:
                        recognizer.save_template(uploaded_label, image)
                        saved_count += 1
                st.success(
                    f"{uploaded_label} 템플릿 {saved_count}개를 저장했습니다. "
                    "재분석하면 적용됩니다."
                )


def main() -> None:
    st.set_page_config(
        page_title="4주차 리치마작 패보 초안 생성기",
        layout="wide",
    )
    st.title("리치마작 영상 → 수정 가능한 패보 초안")
    st.caption(
        "한 국·한 본장 구간의 4인 화면을 함께 분석합니다. "
        "자동 결과는 초안이며, 손패와 이벤트를 직접 수정한 뒤 저장합니다."
    )

    source_mode = st.radio(
        "영상 입력 방식",
        ["로컬 파일 경로", "파일 업로드"],
        horizontal=True,
        help="수백 MB 이상의 영상은 복사하지 않고 직접 읽는 로컬 경로가 적합합니다.",
    )
    uploaded_file = None
    if source_mode == "로컬 파일 경로":
        local_path_text = st.text_input(
            "녹화 영상 경로",
            placeholder=r"C:\Videos\mahjong_round.mp4",
        )
        if not local_path_text.strip():
            st.info("컴퓨터에 저장된 녹화 영상의 전체 경로를 입력해 주세요.")
            return
        video_path = Path(local_path_text.strip().strip('"')).expanduser()
        if not video_path.is_file():
            st.error(f"영상 파일을 찾을 수 없습니다: {video_path}")
            return
        video_path = video_path.resolve()
        source_name = video_path.name
    else:
        uploaded_file = st.file_uploader(
            "녹화 영상 업로드",
            type=["mp4", "mov", "mkv", "avi", "webm"],
        )
        if uploaded_file is None:
            st.info("먼저 직접 보유한 녹화 영상을 올려 주세요.")
            return
        try:
            video_path = _save_uploaded_video(uploaded_file)
        except OSError as error:
            st.error(str(error))
            return
        source_name = uploaded_file.name

    try:
        video_metadata = read_video_metadata(video_path)
    except ValueError as error:
        st.error(str(error))
        return

    file_stat = video_path.stat()
    current_video_key = (
        f"{video_path.resolve()}:{file_stat.st_size}:{file_stat.st_mtime_ns}"
    )
    if st.session_state.get("week4_video_key") != current_video_key:
        for key in (
            "week4_analysis",
            "week4_source_name",
            "week4_interval",
            "week4_seat_map",
            "week4_observation_rows",
            "week4_event_rows",
            "week4_auto_context",
            "week4_imported_draft",
            "week4_review_event",
            "observation_editor",
            "event_editor",
            "seat_map_0",
            "seat_map_1",
            "seat_map_2",
            "seat_map_3",
        ):
            st.session_state.pop(key, None)
        st.session_state["week4_video_key"] = current_video_key

    pending_seat_map = st.session_state.pop("week4_pending_seat_map", None)
    if pending_seat_map is not None:
        for view, seat in pending_seat_map.items():
            st.session_state[f"seat_map_{int(view)}"] = int(seat)

    duration_seconds = video_metadata["duration_ms"] / 1000
    preset = VIDEO_PRESETS.get(source_name, {})
    if preset:
        st.info(f"영상 프리셋 적용: {preset['description']}")
    st.write(
        f"영상 길이 **{duration_seconds:.1f}초**, "
        f"FPS **{video_metadata['fps']:.2f}**, "
        f"프레임 **{video_metadata['frame_count']:,}개**"
    )

    with st.sidebar:
        st.header("국 정보")
        bakaze_options = ["E", "S", "W", "N"]
        bakaze = st.selectbox(
            "장풍",
            bakaze_options,
            index=bakaze_options.index(preset.get("bakaze", "E")),
        )
        kyoku = st.number_input(
            "국",
            min_value=1,
            max_value=4,
            value=int(preset.get("kyoku", 1)),
        )
        honba = st.number_input(
            "본장",
            min_value=0,
            value=int(preset.get("honba", 0)),
        )
        kyotaku = st.number_input(
            "공탁",
            min_value=0,
            value=int(preset.get("kyotaku", 0)),
        )
        oya = st.selectbox(
            "친",
            range(4),
            index=int(preset.get("oya", 0)),
            format_func=lambda value: f"player_{value}",
        )
        default_scores = preset.get(
            "scores",
            [25_000, 25_000, 25_000, 25_000],
        )
        score_text = st.text_input(
            "시작 점수(쉼표 구분)",
            ",".join(str(score) for score in default_scores),
        )

        st.header("화면 위치 → 좌석")
        st.caption("좌석 번호는 동=0, 남=1, 서=2, 북=3입니다.")
        default_seat_map = preset.get(
            "seat_map",
            {view: view for view in range(4)},
        )
        seat_labels = [
            "동 / seat 0",
            "남 / seat 1",
            "서 / seat 2",
            "북 / seat 3",
        ]
        seat_map = {}
        for view in range(4):
            seat_map[view] = st.selectbox(
                f"화면 {view}",
                range(4),
                index=int(default_seat_map[view]),
                format_func=lambda seat: seat_labels[seat],
                key=f"seat_map_{view}",
            )

        st.header("영상 구간")
        default_start = min(
            float(preset.get("start_seconds", 0.0)),
            max(0.0, duration_seconds - 0.1),
        )
        start_seconds = st.number_input(
            "시작(초)",
            min_value=0.0,
            max_value=max(0.0, duration_seconds - 0.1),
            value=default_start,
            step=0.5,
        )
        default_end = min(
            duration_seconds,
            float(preset.get("end_seconds", max(0.1, start_seconds + 180.0))),
        )
        end_seconds = st.number_input(
            "종료(초)",
            min_value=0.1,
            max_value=max(0.1, duration_seconds),
            value=default_end,
            step=0.5,
        )
        sample_interval = st.number_input(
            "프레임 샘플 간격(초)",
            min_value=0.1,
            max_value=5.0,
            value=float(preset.get("sample_interval", 0.5)),
            step=0.1,
        )

        st.header("변화 검출")
        motion_threshold = st.slider(
            "움직임 시작 임계값",
            min_value=0.01,
            max_value=0.50,
            value=0.12,
            step=0.01,
        )
        stable_threshold = st.slider(
            "안정 임계값",
            min_value=0.0,
            max_value=0.20,
            value=0.04,
            step=0.01,
        )

        st.header("각 화면의 손패 영역")
        default_hand_crop = preset.get(
            "hand_crop",
            (0.05, 0.38, 0.95, 0.94),
        )
        hand_x0, hand_x1 = st.slider(
            "가로 범위",
            min_value=0.0,
            max_value=1.0,
            value=(default_hand_crop[0], default_hand_crop[2]),
            step=0.01,
        )
        hand_y0, hand_y1 = st.slider(
            "세로 범위",
            min_value=0.0,
            max_value=1.0,
            value=(default_hand_crop[1], default_hand_crop[3]),
            step=0.01,
        )
        candidate_mode_label = st.selectbox(
            "타일 후보 방식",
            ["윤곽 자동 검출", "손패 영역 고정 칸 분할"],
            help=(
                "물리 패가 붙어 윤곽이 나뉘지 않으면 손패 영역을 타이트하게 "
                "조정한 뒤 고정 칸 분할을 사용합니다."
            ),
        )
        grid_columns = st.number_input(
            "고정 분할 칸 수",
            min_value=1,
            max_value=18,
            value=14,
            disabled=candidate_mode_label != "손패 영역 고정 칸 분할",
        )
        candidate_mode = (
            "fixed_grid"
            if candidate_mode_label == "손패 영역 고정 칸 분할"
            else "contours"
        )
        include_auto_ocr = st.checkbox(
            "자동 패보에서 종료 자막 OCR",
            value=True,
            help="EasyOCR로 리치·쯔모·점수 자막을 읽습니다.",
        )

    action_columns = st.columns(2)
    manual_analysis_requested = action_columns[0].button(
        "4인 화면 분석",
        type="primary",
        width="stretch",
    )
    auto_analysis_requested = action_columns[1].button(
        "KML 자동 패보 초안 생성",
        disabled=source_name not in VIDEO_PRESETS,
        help="최초 실행 시 약 350MB 타일 모델을 내려받으며 CPU에서 수 분 걸립니다.",
        width="stretch",
    )

    companion_draft = _find_companion_draft(video_path)
    with st.container(border=True):
        st.markdown("##### 저장된 분석 결과로 바로 검수")
        st.caption(
            "이미 생성한 패보 JSON을 불러오면 모델 재실행 없이 "
            "영상 동기화 검수 화면을 열 수 있습니다."
        )
        draft_upload = st.file_uploader(
            "패보 JSON",
            type=["json"],
            key="week4_draft_upload",
            label_visibility="collapsed",
        )
        if companion_draft is not None:
            st.info(f"같은 폴더에서 발견: {companion_draft.name}")
        load_draft_requested = st.button(
            "저장된 패보로 검수 화면 열기",
            disabled=draft_upload is None and companion_draft is None,
            width="stretch",
        )
        if load_draft_requested:
            try:
                if draft_upload is not None:
                    draft_data = json.loads(
                        draft_upload.getvalue().decode("utf-8-sig")
                    )
                else:
                    draft_data = json.loads(
                        companion_draft.read_text(encoding="utf-8-sig")
                    )
                if not isinstance(draft_data, dict):
                    raise ValueError("패보 JSON의 최상위 값은 객체여야 합니다.")
                _load_draft_into_session(draft_data)
                st.rerun()
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
                st.error(f"패보 불러오기 실패: {error}")

    if auto_analysis_requested:
        progress_bar = st.progress(0.0, text="자동 분석을 준비합니다.")
        try:
            download_reference_assets(REFERENCE_ROOT)
            result = generate_kml_paifu_draft(
                video_path,
                include_ocr=include_auto_ocr,
                progress_callback=lambda progress, message: progress_bar.progress(
                    min(1.0, max(0.0, progress)),
                    text=message,
                ),
            )
            st.session_state["week4_analysis"] = result.analysis
            st.session_state["week4_source_name"] = source_name
            st.session_state["week4_interval"] = (
                result.draft["source"]["start_ms"],
                result.draft["source"]["end_ms"],
            )
            st.session_state["week4_seat_map"] = dict(
                result.draft["automation"]["seat_map"]
            )
            st.session_state["week4_observation_rows"] = [
                {
                    **observation,
                    "tiles": " ".join(observation["tiles"]),
                }
                for observation in result.observations
            ]
            st.session_state["week4_event_rows"] = _event_rows(result.events)
            st.session_state["week4_auto_context"] = {
                "automation": result.draft["automation"],
                "subtitle_observations": result.subtitle_observations,
            }
            st.session_state.pop("week4_imported_draft", None)
            st.session_state.pop("observation_editor", None)
            st.session_state.pop("event_editor", None)
            progress_bar.progress(1.0, text="자동 패보 초안을 생성했습니다.")
        except (OSError, RuntimeError, ValueError) as error:
            st.error(f"자동 분석 실패: {error}")

    if manual_analysis_requested:
        try:
            if stable_threshold >= motion_threshold:
                raise ValueError("안정 임계값은 움직임 시작 임계값보다 낮아야 합니다.")
            if set(seat_map.values()) != {0, 1, 2, 3}:
                raise ValueError("네 화면에는 동·남·서·북 좌석을 하나씩 지정해야 합니다.")
            scores = [int(value.strip()) for value in score_text.split(",")]
            RoundMetadata(
                bakaze=bakaze,
                kyoku=int(kyoku),
                honba=int(honba),
                kyotaku=int(kyotaku),
                oya=int(oya),
                scores=scores,
            )
            hand_crop = CropBox(hand_x0, hand_y0, hand_x1, hand_y1)
            recognizer = TemplateTileRecognizer(TEMPLATE_ROOT)
            with st.spinner("지정 구간에서 변화 후 안정 프레임을 찾고 있습니다..."):
                analysis = analyze_video(
                    video_path=video_path,
                    start_ms=round(start_seconds * 1000),
                    end_ms=round(end_seconds * 1000),
                    recognizer=recognizer,
                    sample_interval_ms=round(sample_interval * 1000),
                    motion_threshold=motion_threshold,
                    stable_threshold=stable_threshold,
                    hand_crop=hand_crop,
                    candidate_mode=candidate_mode,
                    grid_columns=int(grid_columns),
                )
            st.session_state["week4_analysis"] = analysis
            st.session_state["week4_source_name"] = source_name
            st.session_state["week4_interval"] = (
                round(start_seconds * 1000),
                round(end_seconds * 1000),
            )
            st.session_state["week4_seat_map"] = dict(seat_map)
            st.session_state["week4_observation_rows"] = _observation_rows(
                analysis,
                seat_map,
            )
            st.session_state.pop("week4_event_rows", None)
            st.session_state.pop("week4_auto_context", None)
            st.session_state.pop("week4_imported_draft", None)
            st.session_state.pop("observation_editor", None)
            st.session_state.pop("event_editor", None)
        except (OSError, ValueError) as error:
            st.error(str(error))

    analysis = st.session_state.get("week4_analysis")
    imported_draft = st.session_state.get("week4_imported_draft")
    if analysis is None and imported_draft is None:
        return
    analysis_seat_map = st.session_state["week4_seat_map"]

    if analysis is not None:
        st.success(
            f"{analysis.sampled_count}개 프레임을 샘플링해 "
            f"{len(analysis.snapshots)}개 검수 후보를 만들었습니다."
        )
        _render_snapshot_preview(analysis, analysis_seat_map)
    else:
        st.success(
            "저장된 자동 분석 결과를 불러왔습니다. "
            "이벤트와 실제 영상 장면을 함께 검수할 수 있습니다."
        )

    if "week4_event_rows" in st.session_state:
        start_ms, end_ms = st.session_state["week4_interval"]
        try:
            _render_video_review_studio(
                video_path=video_path,
                video_metadata=video_metadata,
                event_rows=st.session_state["week4_event_rows"],
                observation_rows=st.session_state["week4_observation_rows"],
                seat_map=analysis_seat_map,
                source_start_ms=start_ms,
                source_end_ms=end_ms,
            )
        except (OSError, ValueError) as error:
            st.error(f"동기화 검수 화면을 만들 수 없습니다: {error}")

    st.subheader("손패 관측값 편집")
    st.caption(
        "타일은 MJAI 표기(예: 1m 5pr E)로 입력합니다. "
        "모르는 패는 ?로 두고 review_required를 유지하세요."
    )
    observation_table = st.data_editor(
        pd.DataFrame(st.session_state["week4_observation_rows"]),
        hide_index=True,
        width="stretch",
        disabled=["timestamp_ms", "view", "player", "source_frame"],
        column_config={
            "confidence": st.column_config.NumberColumn(
                min_value=0.0,
                max_value=1.0,
                format="%.3f",
            ),
            "review_required": st.column_config.CheckboxColumn(),
        },
        key="observation_editor",
    )

    if st.button("편집한 손패로 이벤트 초안 만들기"):
        try:
            observations = _edited_observations(observation_table)
            st.session_state["week4_event_rows"] = _event_rows(
                infer_events(observations)
            )
            st.session_state.pop("event_editor", None)
        except ValueError as error:
            st.error(str(error))

    if "week4_event_rows" not in st.session_state:
        return

    st.subheader("이벤트 편집")
    st.caption(
        "행을 추가해 치·퐁·깡·리치·화료를 기록할 수 있습니다. "
        "target, consumed 등 추가 필드는 extra_json에 JSON 객체로 넣습니다."
    )
    event_table = st.data_editor(
        pd.DataFrame(
            st.session_state["week4_event_rows"],
            columns=EVENT_COLUMNS,
        ),
        hide_index=True,
        width="stretch",
        num_rows="dynamic",
        column_config={
            "type": st.column_config.SelectboxColumn(options=EVENT_TYPES),
            "confidence": st.column_config.NumberColumn(
                min_value=0.0,
                max_value=1.0,
                format="%.3f",
            ),
            "review_required": st.column_config.CheckboxColumn(),
        },
        key="event_editor",
    )

    try:
        scores = [int(value.strip()) for value in score_text.split(",")]
        metadata = RoundMetadata(
            bakaze=bakaze,
            kyoku=int(kyoku),
            honba=int(honba),
            kyotaku=int(kyotaku),
            oya=int(oya),
            scores=scores,
        )
        observations = _edited_observations(observation_table)
        events = _edited_events(event_table)
        start_ms, end_ms = st.session_state["week4_interval"]
        draft = build_draft(
            metadata=metadata,
            source_video=st.session_state["week4_source_name"],
            start_ms=start_ms,
            end_ms=end_ms,
            events=events,
            observations=observations,
        )
        if "week4_auto_context" in st.session_state:
            draft.update(st.session_state["week4_auto_context"])
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        st.error(f"내보내기 전에 수정이 필요합니다: {error}")
        return

    json_text = json.dumps(draft, ensure_ascii=False, indent=2)
    mjai_text = to_mjai_jsonl(draft)
    first_column, second_column = st.columns(2)
    first_column.download_button(
        "수정 가능한 JSON 다운로드",
        data=json_text,
        file_name="paifu_draft.json",
        mime="application/json",
        width="stretch",
    )
    second_column.download_button(
        "MJAI 기반 JSONL 다운로드",
        data=mjai_text,
        file_name="paifu_mjai_draft.jsonl",
        mime="application/x-ndjson",
        width="stretch",
    )

    with st.expander("JSON 미리보기"):
        st.json(draft)


if __name__ == "__main__":
    main()
