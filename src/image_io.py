"""Unicode-safe OpenCV image file I/O helpers.

OpenCV's ``imread`` and ``imwrite`` can fail on Windows when a path contains
non-ASCII characters.  Encoding and decoding in memory lets Python handle the
filesystem path while OpenCV still handles the image codec.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


def read_image(
    path: str | Path,
    flags: int = cv2.IMREAD_COLOR,
) -> np.ndarray | None:
    """Read an image without passing the filesystem path to OpenCV."""

    image_path = Path(path)
    try:
        encoded = np.frombuffer(image_path.read_bytes(), dtype=np.uint8)
    except OSError:
        return None
    if encoded.size == 0:
        return None
    return cv2.imdecode(encoded, flags)


def write_image(
    path: str | Path,
    image: np.ndarray,
    params: Sequence[int] | None = None,
) -> bool:
    """Write an image while preserving support for Unicode Windows paths."""

    image_path = Path(path)
    extension = image_path.suffix
    if not extension:
        raise ValueError(f"image path must include an extension: {image_path}")

    success, encoded = cv2.imencode(
        extension,
        image,
        list(params) if params is not None else [],
    )
    if not success:
        return False
    image_path.write_bytes(encoded.tobytes())
    return True
