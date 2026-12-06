"""Split the scanned scene into objects with SAM 2.

Only this module needs torch/transformers (dependency group `segment`), and it
only needs a saved mapping, so it can run on a different machine than playback.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from .mapping import Mapping

DEFAULT_MODEL = "facebook/sam2.1-hiera-small"
# smallest to largest; the browser offers these
MODELS = [f"facebook/sam2.1-hiera-{size}" for size in ("tiny", "small", "base-plus", "large")]


def lit_region(m: Mapping) -> np.ndarray:
    """The valid mask with the small decoding holes closed (bool, camera space)."""
    kernel = np.ones((9, 9), np.uint8)
    return cv2.morphologyEx(m.valid.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0


def content_box(mask: np.ndarray, margin: int = 20) -> tuple[slice, slice]:
    """Slices of the bounding box of `mask`, grown by `margin`."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError("nothing is mapped; rescan")
    return (
        slice(max(ys.min() - margin, 0), min(ys.max() + margin + 1, mask.shape[0])),
        slice(max(xs.min() - margin, 0), min(xs.max() + margin + 1, mask.shape[1])),
    )


def brighten(img: np.ndarray, lit: np.ndarray, gamma: float = 0.7) -> np.ndarray:
    """Stretch the (typically dim) reference photo so the model can see it."""
    white = max(float(np.percentile(img[lit], 99.0)), 1.0)
    out = np.clip(img.astype(np.float32) / white, 0, 1) ** gamma
    return (out * 255).astype(np.uint8)


def tiles(
    box: tuple[slice, slice], nx: int = 3, ny: int = 2, size: float = 0.5
) -> list[tuple[slice, slice]]:
    """Overlapping `nx` x `ny` windows covering `box`, each `size` of its width
    and (slightly more, there are fewer of them) of its height."""
    ys, xs = box

    def spans(s: slice, count: int, frac: float) -> list[slice]:
        length = int(round((s.stop - s.start) * frac))
        starts = np.linspace(s.start, s.stop - length, count).round().astype(int)
        return [slice(int(a), int(a) + length) for a in starts]

    return [(y, x) for y in spans(ys, ny, size * 1.2) for x in spans(xs, nx, size)]


def cut_by_window(
    mask: np.ndarray, window: tuple[slice, slice], box: tuple[slice, slice]
) -> bool:
    """True if `mask` touches a side of `window` that lies inside `box`, i.e.
    the object probably continues outside the tile."""
    inner = mask[window]
    ys, xs = window
    return bool(
        (ys.start > box[0].start and inner[:2].any())
        or (ys.stop < box[0].stop and inner[-2:].any())
        or (xs.start > box[1].start and inner[:, :2].any())
        or (xs.stop < box[1].stop and inner[:, -2:].any())
    )


def drop_duplicates(masks: list[np.ndarray], max_iou: float = 0.8) -> list[np.ndarray]:
    """Remove masks that nearly coincide with a larger one."""
    kept: list[tuple[np.ndarray, int]] = []
    for mask in sorted(masks, key=lambda k: -int(k.sum())):
        area = int(mask.sum())
        for other, other_area in kept:
            if area < max_iou * other_area:
                continue
            both = int(np.count_nonzero(mask & other))
            if both > max_iou * (area + other_area - both):
                break
        else:
            kept.append((mask, area))
    return [k for k, _ in kept]


def labels_from_masks(
    masks: list[np.ndarray],
    lit: np.ndarray,
    min_area: int = 150,
    max_fraction: float = 0.2,
    min_lit: float = 0.35,
) -> np.ndarray:
    """Merge possibly overlapping boolean masks into one label image.

    Masks are painted from large to small, so parts win over wholes. Masks that
    are tiny, cover more than `max_fraction` of the lit area (whole furniture),
    or are mostly unlit (shadow gaps) are dropped. Labels are 1..N, 0 is
    background; every label is one connected blob.
    """
    max_area = max_fraction * lit.sum()
    keep = drop_duplicates([
        k for k in masks
        if min_area <= k.sum() <= max_area and lit[k].mean() >= min_lit
    ])
    painted = np.zeros(lit.shape, np.int32)
    for i, k in enumerate(sorted(keep, key=lambda k: -int(k.sum())), start=1):
        painted[k] = i

    # Overpainting leaves slivers and split masks: relabel connected blobs.
    out = np.zeros(lit.shape, np.int32)
    n = 0
    for i in np.unique(painted[painted > 0]):
        count, comp, stats, _ = cv2.connectedComponentsWithStats(
            (painted == i).astype(np.uint8), connectivity=8
        )
        for c in range(1, count):
            if stats[c, cv2.CC_STAT_AREA] >= min_area:
                n += 1
                out[comp == c] = n
    return out


# PCI ids of the Steam Deck APUs (LCD "Van Gogh", OLED): RDNA 2, gfx1033
STEAM_DECK_GPUS = {"0x163f", "0x1435"}


def steam_deck_gpu() -> bool:
    for path in Path("/sys/class/drm").glob("card[0-9]/device"):
        try:
            if ((path / "vendor").read_text().strip() == "0x1002"
                    and (path / "device").read_text().strip() in STEAM_DECK_GPUS):
                return True
        except OSError:
            pass
    return False


def apply_gpu_workarounds() -> None:
    """Settings the ROCm build of PyTorch needs on the Steam Deck. Must run
    before torch is imported; whatever the user already set is left alone.
    - ROCm ships no gfx1033 kernels, but the gfx1030 ones run on it
    - the SDMA copy engine hangs on a host-to-GPU copy
    - without serialised kernel launches the GPU crashes with a hardware
      exception (found by trial; level 2 is the fastest that stays up)"""
    if steam_deck_gpu():
        for key, value in (("HSA_OVERRIDE_GFX_VERSION", "10.3.0"),
                           ("HSA_ENABLE_SDMA", "0"),
                           ("AMD_SERIALIZE_KERNEL", "2")):
            os.environ.setdefault(key, value)


def segment(
    m: Mapping,
    model: str = DEFAULT_MODEL,
    points_per_batch: int = 32,
    iou_threshold: float = 0.75,
    stability_threshold: float = 0.85,
    crop_layers: int = 1,
    min_area: int = 150,
    points_per_crop: int = 32,
    grid: tuple[int, int] = (3, 2),
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Label image (int32, camera shape) of the objects in the reference photo.
    `progress(done, total)` is called as the work advances."""
    apply_gpu_workarounds()
    try:
        import torch
        from PIL import Image
        from transformers import pipeline
    except ImportError as e:
        raise SystemExit(
            f"segmentation needs extra packages ({e.name}): "
            "uv run --group segment-cpu|segment-nvidia|segment-amd apm segment ..."
        ) from e

    lit = lit_region(m)
    box = content_box(lit)
    windows = [box, *tiles(box, *grid)]
    # the whole scene (with crops) takes about as long as three tiles
    weights = [3] + [1] * (len(windows) - 1)
    total = 1 + sum(weights)  # the model load counts one
    done = 0

    def advance(by: int) -> None:
        nonlocal done
        done += by
        if progress:
            progress(done, total)

    advance(0)
    photo = brighten(m.reference, lit)
    generator = pipeline(
        "mask-generation",
        model=model,
        device=0 if torch.cuda.is_available() else -1,
    )
    advance(1)
    masks = []
    # The whole scene first, then closer looks: small objects are often only
    # found when they take up more of the model's input.
    for window, weight in zip(windows, weights):
        result = generator(
            Image.fromarray(cv2.cvtColor(photo[window], cv2.COLOR_BGR2RGB)),
            points_per_batch=points_per_batch,
            points_per_crop=points_per_crop,
            pred_iou_thresh=iou_threshold,
            stability_score_thresh=stability_threshold,
            crops_n_layers=crop_layers if window == box else 0,
        )
        for mask in result["masks"]:
            full = np.zeros(lit.shape, bool)
            full[window] = np.asarray(
                mask.cpu() if hasattr(mask, "cpu") else mask, bool
            )
            if window == box or not cut_by_window(full, window, box):
                masks.append(full)
        advance(weight)
    # `min_area` is meant for a scene about 760 px wide; grow it with resolution
    ys, xs = box
    scale = max(1.0, max(ys.stop - ys.start, xs.stop - xs.start) / 760)
    return labels_from_masks(masks, lit, min_area=int(min_area * scale**2))


def save_labels(path: str | Path, labels: np.ndarray) -> None:
    np.savez_compressed(path, labels=labels)


def load_labels(path: str | Path) -> np.ndarray:
    with np.load(path) as f:
        return f["labels"]


def preview(m: Mapping, labels: np.ndarray, seed: int = 1) -> np.ndarray:
    """Reference photo with each segment tinted, for judging the segmentation."""
    colors = np.random.default_rng(seed).integers(40, 256, (labels.max() + 1, 3))
    base = brighten(m.reference, lit_region(m))
    out = base.copy()
    on = labels > 0
    out[on] = (0.45 * base[on] + 0.55 * colors[labels[on]]).astype(np.uint8)
    return out
