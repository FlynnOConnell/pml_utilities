"""A polygon drawn on an image as the pixels it covers."""

from __future__ import annotations

import cv2
import numpy as np


def fill_polygon(points, ny: int, nx: int) -> np.ndarray:
    """The ``(ny, nx)`` boolean mask of a closed polygon of ``(x, y)`` pixels, its outline included, cut to the image."""
    corners = np.round(np.asarray(points, np.float32)).astype(np.int32)
    corners[:, 0] = corners[:, 0].clip(0, nx - 1)
    corners[:, 1] = corners[:, 1].clip(0, ny - 1)
    filled = np.zeros((ny, nx), np.uint8)
    cv2.fillPoly(filled, [corners], 1)
    return filled.astype(bool)
