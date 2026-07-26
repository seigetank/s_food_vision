"""Generate compact, reproducible images for the Week 4 pull request."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.image_io import read_image, write_image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = PROJECT_ROOT / "docs" / "pr_assets"
RUN_DIR = (
    PROJECT_ROOT / "runs" / "detect" / "week4_mahjong_multiclass_detector"
)
SOURCE_DIR = PROJECT_ROOT / "outputs" / "week4_auto"
KOREAN_FONT = Path("C:/Windows/Fonts/malgun.ttf")


def _font(size: int):
    if KOREAN_FONT.exists():
        return font_manager.FontProperties(fname=str(KOREAN_FONT), size=size)
    return font_manager.FontProperties(size=size)


def _box(axis, xy, width, height, text, facecolor, edgecolor):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=2,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    axis.add_patch(patch)
    axis.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontproperties=_font(15),
        color="#172033",
    )


def _arrow(axis, start, end, color="#546173"):
    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=2,
            color=color,
        )
    )


def generate_architecture_image() -> Path:
    fig, axis = plt.subplots(figsize=(16, 7), dpi=120)
    fig.patch.set_facecolor("#f7f9fc")
    axis.set_facecolor("#f7f9fc")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    axis.text(
        0.04,
        0.92,
        "손패 인식 구조 변경",
        fontproperties=_font(25),
        color="#172033",
        va="center",
    )
    axis.text(
        0.04,
        0.84,
        "고정 슬롯이 아니라 패 한 장을 독립 객체로 검출",
        fontproperties=_font(14),
        color="#596579",
        va="center",
    )

    axis.text(
        0.04,
        0.71,
        "기존 2단계",
        fontproperties=_font(17),
        color="#9d2933",
        va="center",
    )
    _box(axis, (0.04, 0.49), 0.17, 0.15, "플레이어\n전체 화면", "#ffffff", "#aab4c2")
    _box(axis, (0.29, 0.49), 0.18, 0.15, "YOLO 1-class\n위치만 검출", "#fff1f1", "#cf5963")
    _box(axis, (0.55, 0.49), 0.16, 0.15, "패 crop", "#ffffff", "#aab4c2")
    _box(axis, (0.79, 0.49), 0.17, 0.15, "ViT\n패 종류 분류", "#fff1f1", "#cf5963")
    _arrow(axis, (0.21, 0.565), (0.29, 0.565))
    _arrow(axis, (0.47, 0.565), (0.55, 0.565))
    _arrow(axis, (0.71, 0.565), (0.79, 0.565))
    axis.text(
        0.79,
        0.43,
        "실영상 52패 Top-1 55.8%",
        fontproperties=_font(13),
        color="#9d2933",
    )

    axis.text(
        0.04,
        0.33,
        "변경 1단계",
        fontproperties=_font(17),
        color="#156b50",
        va="center",
    )
    _box(axis, (0.04, 0.10), 0.17, 0.15, "플레이어\n전체 화면", "#ffffff", "#aab4c2")
    _box(axis, (0.34, 0.10), 0.30, 0.15, "YOLO 37-class\nbox + 패 종류 동시 출력", "#e9f8f1", "#2d9673")
    _box(axis, (0.79, 0.10), 0.17, 0.15, "패보 관측값\n+ 검수 화면", "#ffffff", "#aab4c2")
    _arrow(axis, (0.21, 0.175), (0.34, 0.175), "#2d9673")
    _arrow(axis, (0.64, 0.175), (0.79, 0.175), "#2d9673")
    axis.text(
        0.34,
        0.045,
        "crop은 분류 입력이 아니라 검수·증거 이미지로만 사용",
        fontproperties=_font(13),
        color="#156b50",
    )

    output = ASSET_DIR / "architecture-multiclass-yolo.png"
    fig.savefig(output, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return output


def generate_baseline_metrics_image() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.8), dpi=120)
    fig.patch.set_facecolor("#f7f9fc")
    for axis in axes:
        axis.set_facecolor("#f7f9fc")

    axes[0].bar(["13/14패 검출", "검출 실패"], [91.3, 8.7], color=["#2d9673", "#d6dce5"])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("비율 (%)", fontproperties=_font(12))
    axes[0].set_title(
        "실영상 손패 수 검출\n20시점 · 80손패",
        fontproperties=_font(17),
    )
    axes[0].text(0, 93.3, "91.3% (73/80)", ha="center", fontproperties=_font(13))
    axes[0].grid(axis="y", alpha=0.2)

    labels = ["view 0", "view 1", "view 2", "view 3", "전체"]
    scores = [76.9, 76.9, 30.8, 38.5, 55.8]
    colors = ["#7796c9", "#7796c9", "#7796c9", "#7796c9", "#cf5963"]
    bars = axes[1].bar(labels, scores, color=colors)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Top-1 분류 정확도 (%)", fontproperties=_font(12))
    axes[1].set_title(
        "기존 YOLO 1-class + ViT\n502초 장면 · 52패 수동 정답",
        fontproperties=_font(17),
    )
    axes[1].grid(axis="y", alpha=0.2)
    for bar, score in zip(bars, scores):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            score + 2,
            f"{score:.1f}%",
            ha="center",
            fontproperties=_font(11),
        )
    for axis in axes:
        for label in axis.get_xticklabels() + axis.get_yticklabels():
            label.set_fontproperties(_font(10))
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "멀티클래스 YOLO 학습 전 기준선",
        fontproperties=_font(23),
        color="#172033",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    output = ASSET_DIR / "baseline-metrics.png"
    fig.savefig(output, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return output


def generate_training_progress_image() -> Path | None:
    results_path = RUN_DIR / "results.csv"
    if not results_path.exists():
        return None
    rows = []
    with results_path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            rows.append({key.strip(): value for key, value in row.items()})
    if not rows:
        return None
    epochs = [int(float(row["epoch"])) for row in rows]
    map50 = [float(row["metrics/mAP50(B)"]) * 100 for row in rows]
    map5095 = [float(row["metrics/mAP50-95(B)"]) * 100 for row in rows]

    fig, axis = plt.subplots(figsize=(12, 6), dpi=120)
    fig.patch.set_facecolor("#f7f9fc")
    axis.set_facecolor("#f7f9fc")
    axis.plot(epochs, map50, marker="o", linewidth=2.5, label="mAP50", color="#2d9673")
    axis.plot(
        epochs,
        map5095,
        marker="s",
        linewidth=2.5,
        label="mAP50-95",
        color="#7796c9",
    )
    axis.set_xlabel("Epoch", fontproperties=_font(12))
    axis.set_ylabel("검증 지표 (%)", fontproperties=_font(12))
    axis.set_title(
        f"37종 YOLO 학습 진행 중 · {epochs[-1]}/12 epoch",
        fontproperties=_font(21),
        color="#172033",
    )
    axis.text(
        0.01,
        0.95,
        "합성 검증셋 기준 · 최종 수치 아님",
        transform=axis.transAxes,
        fontproperties=_font(12),
        color="#9d2933",
        va="top",
    )
    axis.grid(alpha=0.2)
    axis.legend(prop=_font(11), loc="upper left", bbox_to_anchor=(0, 0.86))
    axis.set_xticks(epochs)
    for label in axis.get_xticklabels() + axis.get_yticklabels():
        label.set_fontproperties(_font(10))
    axis.spines[["top", "right"]].set_visible(False)
    output = ASSET_DIR / "training-progress.png"
    fig.savefig(output, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return output


def _copy_review_image(source_name: str, output_name: str) -> Path | None:
    source = SOURCE_DIR / source_name
    if not source.exists():
        return None
    image = read_image(source)
    if image is None:
        raise ValueError(f"cannot read {source}")
    if image.shape[1] > 1600:
        height = round(image.shape[0] * 1600 / image.shape[1])
        image = cv2.resize(image, (1600, height), interpolation=cv2.INTER_AREA)
    output = ASSET_DIR / output_name
    if not write_image(output, image, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise OSError(f"failed to write {output}")
    return output


def generate_pr_assets() -> list[Path]:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        generate_architecture_image(),
        generate_baseline_metrics_image(),
    ]
    progress = generate_training_progress_image()
    if progress:
        outputs.append(progress)
    for source, output in (
        ("yolo_tile_detection_502s_latest.jpg", "yolo-detection-502s.jpg"),
        ("single_frame_classification_502s.jpg", "baseline-classification-502s.jpg"),
    ):
        copied = _copy_review_image(source, output)
        if copied:
            outputs.append(copied)
    return outputs


def main() -> None:
    for path in generate_pr_assets():
        print(path.resolve())


if __name__ == "__main__":
    main()
