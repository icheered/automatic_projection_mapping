"""Gray code structured light: pattern generation and decoding.

Pattern sequence (see `generate`):
    [white, black, x_bit0, ~x_bit0, x_bit1, ~x_bit1, ..., y_bit0, ~y_bit0, ...]
Bits are MSB first. Each bit is captured together with its inverse, so decoding
is `pos > inv` and needs no global threshold (robust to dark/bright surfaces).
"""

from __future__ import annotations

import numpy as np


def num_bits(n: int) -> int:
    """Bits needed to encode coordinates 0..n-1."""
    return max(1, int(n - 1).bit_length())


def num_patterns(width: int, height: int) -> int:
    return 2 + 2 * (num_bits(width) + num_bits(height))


def _bit_plane(coords: np.ndarray, bit: int, nbits: int) -> np.ndarray:
    gray = coords ^ (coords >> 1)
    return ((gray >> (nbits - 1 - bit)) & 1).astype(np.uint8)


def generate(width: int, height: int) -> list[np.ndarray]:
    """Projector images (H, W) uint8 in capture order."""
    xs = np.arange(width, dtype=np.uint32)
    ys = np.arange(height, dtype=np.uint32)
    images = [
        np.full((height, width), 255, np.uint8),
        np.zeros((height, width), np.uint8),
    ]
    nbx, nby = num_bits(width), num_bits(height)
    for bit in range(nbx):
        row = _bit_plane(xs, bit, nbx) * 255
        pat = np.broadcast_to(row[None, :], (height, width))
        images += [pat.copy(), 255 - pat]
    for bit in range(nby):
        col = _bit_plane(ys, bit, nby) * 255
        pat = np.broadcast_to(col[:, None], (height, width))
        images += [pat.copy(), 255 - pat]
    return images


def _gray(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.ndim == 2 and img.dtype == np.uint8:
        return img.astype(np.int16)  # signed for differences, small at 4K
    img = img.astype(np.float32)
    return img.mean(axis=2) if img.ndim == 3 else img


def _decode_axis(captures, nbits, min_contrast, lenient_bits):
    value = np.zeros(captures[0].shape, np.uint32)
    valid = np.ones(captures[0].shape, bool)
    prev = np.zeros(captures[0].shape, np.uint32)  # running XOR: gray -> binary
    for k in range(nbits):
        pos, inv = captures[2 * k], captures[2 * k + 1]
        # The finest stripes (1-2 projector px) are blurred below the camera's
        # resolution, so their contrast is legitimately low. Still decode them
        # (error stays within a few px) but don't reject pixels over them.
        if k < nbits - lenient_bits:
            valid &= np.abs(pos - inv) >= min_contrast
        prev ^= (pos > inv).astype(np.uint32)
        value = (value << 1) | prev
    return value, valid


def decode(
    captures: list[np.ndarray],
    width: int,
    height: int,
    min_contrast: float = 12.0,
    lenient_bits: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode captures (same order as `generate`) into per-camera-pixel
    projector coordinates.

    Returns (proj_x, proj_y, valid): int32, int32, bool arrays of camera shape.
    A pixel is valid if the projector lit it with enough contrast in every
    pattern except the `lenient_bits` finest per axis and the decoded coordinate lies inside the projector.
    """
    if len(captures) != num_patterns(width, height):
        raise ValueError(
            f"expected {num_patterns(width, height)} captures, got {len(captures)}"
        )
    caps = [_gray(c) for c in captures]
    valid = (caps[0] - caps[1]) >= min_contrast  # white vs black
    nbx, nby = num_bits(width), num_bits(height)
    px, vx = _decode_axis(caps[2 : 2 + 2 * nbx], nbx, min_contrast, lenient_bits)
    py, vy = _decode_axis(caps[2 + 2 * nbx :], nby, min_contrast, lenient_bits)
    valid &= vx & vy & (px < width) & (py < height)
    return px.astype(np.int32), py.astype(np.int32), valid
