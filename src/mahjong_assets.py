"""Download permissively licensed Mahjong tile reference artwork."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np

from src.image_io import read_image, write_image


ASSET_REPOSITORY = "https://github.com/FluffyStuff/riichi-mahjong-tiles"
ASSET_BASE_URL = (
    "https://raw.githubusercontent.com/FluffyStuff/"
    "riichi-mahjong-tiles/master/Export/Regular"
)
ASSET_LICENSE_URL = (
    "https://raw.githubusercontent.com/FluffyStuff/"
    "riichi-mahjong-tiles/master/LICENSE.md"
)
ASSET_LICENSE = "CC0-1.0 / public domain"

REFERENCE_ASSETS = {
    **{f"{number}m": f"Man{number}.png" for number in range(1, 10)},
    **{f"{number}p": f"Pin{number}.png" for number in range(1, 10)},
    **{f"{number}s": f"Sou{number}.png" for number in range(1, 10)},
    "5mr": "Man5-Dora.png",
    "5pr": "Pin5-Dora.png",
    "5sr": "Sou5-Dora.png",
    "E": "Ton.png",
    "S": "Nan.png",
    "W": "Shaa.png",
    "N": "Pei.png",
    "P": "Haku.png",
    "F": "Hatsu.png",
    "C": "Chun.png",
}


def download_reference_assets(
    target_dir: str | Path,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Download the public-domain PNG references and a provenance manifest."""

    destination = Path(target_dir)
    destination.mkdir(parents=True, exist_ok=True)
    downloaded: dict[str, Path] = {}
    for tile_code, file_name in REFERENCE_ASSETS.items():
        output_path = destination / f"{tile_code}.png"
        if overwrite or not output_path.exists():
            urlretrieve(f"{ASSET_BASE_URL}/{file_name}", output_path)
        downloaded[tile_code] = output_path

    license_path = destination / "LICENSE-FluffyStuff.md"
    if overwrite or not license_path.exists():
        urlretrieve(ASSET_LICENSE_URL, license_path)

    manifest = {
        "source": ASSET_REPOSITORY,
        "license": ASSET_LICENSE,
        "license_url": ASSET_LICENSE_URL,
        "assets": {
            tile_code: {
                "source_file": REFERENCE_ASSETS[tile_code],
                "local_file": path.name,
            }
            for tile_code, path in downloaded.items()
        },
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return downloaded


def _composite_reference_tile(
    reference_path: Path,
    rng: np.random.Generator,
) -> np.ndarray:
    source = read_image(reference_path, cv2.IMREAD_UNCHANGED)
    if source is None:
        raise ValueError(f"cannot read reference tile: {reference_path}")
    canvas = np.full((160, 112, 3), (230, 238, 226), dtype=np.uint8)
    cv2.rectangle(canvas, (4, 4), (107, 155), (185, 205, 190), 3)
    cv2.rectangle(canvas, (7, 7), (104, 152), (246, 247, 236), -1)

    if source.shape[2] == 4:
        color = source[:, :, :3]
        alpha = source[:, :, 3]
    else:
        color = source
        alpha = np.full(source.shape[:2], 255, dtype=np.uint8)
    points = cv2.findNonZero(alpha)
    if points is not None:
        x, y, width, height = cv2.boundingRect(points)
        color = color[y : y + height, x : x + width]
        alpha = alpha[y : y + height, x : x + width]
        scale = min(82 / width, 128 / height)
        output_size = (
            max(1, round(width * scale)),
            max(1, round(height * scale)),
        )
        color = cv2.resize(color, output_size, interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(alpha, output_size, interpolation=cv2.INTER_AREA)
        offset_x = (112 - output_size[0]) // 2
        offset_y = (160 - output_size[1]) // 2
        region = canvas[
            offset_y : offset_y + output_size[1],
            offset_x : offset_x + output_size[0],
        ]
        weight = alpha[:, :, None].astype(np.float32) / 255.0
        canvas[
            offset_y : offset_y + output_size[1],
            offset_x : offset_x + output_size[0],
        ] = (color * weight + region * (1.0 - weight)).astype(np.uint8)

    source_points = np.float32([[0, 0], [111, 0], [111, 159], [0, 159]])
    jitter = rng.uniform(-10, 10, size=(4, 2)).astype(np.float32)
    destination_points = source_points + jitter
    transform = cv2.getPerspectiveTransform(source_points, destination_points)
    background = np.full((180, 132, 3), (45, 125, 55), dtype=np.uint8)
    warped = cv2.warpPerspective(
        canvas,
        transform,
        (132, 180),
        borderValue=(45, 125, 55),
    )
    mask = cv2.warpPerspective(
        np.full((160, 112), 255, dtype=np.uint8),
        transform,
        (132, 180),
    )
    background[mask > 0] = warped[mask > 0]

    alpha_gain = float(rng.uniform(0.75, 1.2))
    beta = float(rng.uniform(-20, 20))
    augmented = cv2.convertScaleAbs(background, alpha=alpha_gain, beta=beta)
    if rng.random() < 0.45:
        augmented = cv2.GaussianBlur(augmented, (3, 3), 0)
    noise = rng.normal(0, 4, augmented.shape).astype(np.int16)
    return np.clip(augmented.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def generate_synthetic_tile_dataset(
    reference_dir: str | Path,
    output_dir: str | Path,
    samples_per_class: int = 100,
    seed: int = 42,
) -> int:
    """Generate labeled physical-look tile crops for optional fine-tuning."""

    if samples_per_class < 1:
        raise ValueError("samples_per_class must be positive")
    reference_root = Path(reference_dir)
    destination = Path(output_dir)
    rng = np.random.default_rng(seed)
    written = 0
    for tile_code in REFERENCE_ASSETS:
        reference_path = reference_root / f"{tile_code}.png"
        if not reference_path.exists():
            raise FileNotFoundError(reference_path)
        class_dir = destination / tile_code
        class_dir.mkdir(parents=True, exist_ok=True)
        for index in range(samples_per_class):
            image = _composite_reference_tile(reference_path, rng)
            output_path = class_dir / f"{index:04d}.jpg"
            if not write_image(output_path, image):
                raise OSError(f"failed to write {output_path}")
            written += 1
    return written
