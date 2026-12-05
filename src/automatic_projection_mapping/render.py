"""Turn a camera-space overlay into a projector-space image."""

from __future__ import annotations

import cv2
import numpy as np

from .mapping import InverseMap, Mapping


def render(overlay: np.ndarray, inv: InverseMap) -> np.ndarray:
    """`overlay` is an image in camera space (any size; resized to the
    camera resolution the mapping was scanned at). Returns the projector image."""
    w, h = inv.cam_size
    if overlay.shape[1] != w or overlay.shape[0] != h:
        overlay = cv2.resize(overlay, (w, h), interpolation=cv2.INTER_AREA)
    return inv.warp(overlay)


def render_file(mapping: Mapping, overlay: np.ndarray) -> np.ndarray:
    return render(overlay, mapping.invert())
