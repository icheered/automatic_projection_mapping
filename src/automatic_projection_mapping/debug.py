"""Images for judging a scan by eye."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .mapping import Mapping


def _colormap(values: np.ndarray, size: int, valid: np.ndarray) -> np.ndarray:
    scaled = np.clip(values / max(size - 1, 1) * 255, 0, 255).astype(np.uint8)
    out = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    out[~valid] = 0
    return out


def write_debug(
    m: Mapping, out_dir: str | Path, captures: list[np.ndarray] | None = None
) -> None:
    """Write decoded x/y colour maps, the valid mask, a grid warped into
    projector space and, given the captures, the white-black contrast."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w, h = m.proj_size
    images = {
        "reference": m.reference,
        "proj_x": _colormap(m.cam_to_proj_x, w, m.valid),
        "proj_y": _colormap(m.cam_to_proj_y, h, m.valid),
        "valid": m.valid.astype(np.uint8) * 255,
        "reference_in_projector": m.invert().warp(m.reference),
    }
    if captures:
        white, black = (c.astype(np.int16) for c in captures[:2])
        images["contrast"] = np.clip(white - black, 0, 255).astype(np.uint8)
    for name, img in images.items():
        if not cv2.imwrite(str(out / f"{name}.png"), img):
            raise OSError(f"cannot write {out / name}.png")
