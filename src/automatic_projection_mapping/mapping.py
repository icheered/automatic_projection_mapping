"""Projector <-> camera mapping: storage and inversion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Mapping:
    """Result of a scan.

    cam_to_proj_x/y: float32 (Hc, Wc), projector pixel seen by each camera pixel.
    valid:           bool (Hc, Wc), False where the projector didn't reach.
    reference:       uint8 (Hc, Wc, 3) camera image of the scene under white light.
    proj_size:       (width, height) of the projector.
    """

    cam_to_proj_x: np.ndarray
    cam_to_proj_y: np.ndarray
    valid: np.ndarray
    reference: np.ndarray
    proj_size: tuple[int, int]

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            cam_to_proj_x=self.cam_to_proj_x,
            cam_to_proj_y=self.cam_to_proj_y,
            valid=self.valid,
            reference=self.reference,
            proj_size=np.array(self.proj_size),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Mapping":
        with np.load(path) as f:
            return cls(
                f["cam_to_proj_x"],
                f["cam_to_proj_y"],
                f["valid"],
                f["reference"],
                tuple(int(v) for v in f["proj_size"]),
            )

    def invert(self, fill_radius: int = 4, max_fill_distance: int = 8) -> "InverseMap":
        return invert(self, fill_radius, max_fill_distance)


@dataclass
class InverseMap:
    """For each projector pixel, the camera coordinate it illuminates."""

    map_x: np.ndarray  # float32 (Hp, Wp), camera x
    map_y: np.ndarray  # float32 (Hp, Wp), camera y
    valid: np.ndarray  # bool (Hp, Wp)
    cam_size: tuple[int, int]  # (width, height)

    def warp(self, cam_image: np.ndarray) -> np.ndarray:
        """Resample an image in camera space into projector space.

        Projector pixels with no known camera correspondence are black.
        """
        out = cv2.remap(
            cam_image,
            self.map_x,
            self.map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        out[~self.valid] = 0
        return out


def invert(m: Mapping, fill_radius: int = 4, max_fill_distance: int = 8) -> InverseMap:
    """Invert cam->proj into proj->cam.

    Scatter: every valid camera pixel votes its (x, y) for the projector pixel
    it sees; votes are averaged. Gaps (projector pixels no camera pixel hit,
    typical when the camera has lower resolution) are filled by normalized
    convolution with a box of `fill_radius`, but only within
    `max_fill_distance` of a real sample, so true shadows stay black.
    """
    wp, hp = m.proj_size
    hc, wc = m.valid.shape
    ys, xs = np.nonzero(m.valid)
    px = np.rint(m.cam_to_proj_x[ys, xs]).astype(np.int64)
    py = np.rint(m.cam_to_proj_y[ys, xs]).astype(np.int64)
    inside = (px >= 0) & (px < wp) & (py >= 0) & (py < hp)
    xs, ys, px, py = xs[inside], ys[inside], px[inside], py[inside]
    idx = py * wp + px

    n = hp * wp
    weight = np.bincount(idx, minlength=n).astype(np.float32).reshape(hp, wp)
    sum_x = np.bincount(idx, weights=xs, minlength=n).astype(np.float32).reshape(hp, wp)
    sum_y = np.bincount(idx, weights=ys, minlength=n).astype(np.float32).reshape(hp, wp)

    hit = weight > 0
    ksize = (2 * fill_radius + 1,) * 2
    w_b = cv2.boxFilter(weight, -1, ksize, normalize=False)
    x_b = cv2.boxFilter(sum_x, -1, ksize, normalize=False)
    y_b = cv2.boxFilter(sum_y, -1, ksize, normalize=False)
    with np.errstate(invalid="ignore", divide="ignore"):
        fill_x = x_b / w_b
        fill_y = y_b / w_b
        map_x = np.where(hit, sum_x / weight, fill_x)
        map_y = np.where(hit, sum_y / weight, fill_y)

    dist = cv2.distanceTransform((~hit).astype(np.uint8), cv2.DIST_L2, 3)
    valid = (hit | ((w_b > 0) & (dist <= max_fill_distance))) & np.isfinite(map_x)
    map_x = np.where(valid, map_x, -1).astype(np.float32)
    map_y = np.where(valid, map_y, -1).astype(np.float32)
    return InverseMap(map_x, map_y, valid, (wc, hc))
