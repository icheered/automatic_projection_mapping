"""Label building, effects and projector-space playback frames (no torch)."""

import numpy as np
import pytest

from automatic_projection_mapping import effects
from automatic_projection_mapping.mapping import Mapping
from automatic_projection_mapping.segment import (
    cut_by_window,
    drop_duplicates,
    labels_from_masks,
    tiles,
)


def box(y0, y1, x0, x1, shape=(100, 120)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def test_labels_prefer_parts_and_drop_junk():
    lit = box(0, 100, 0, 100)
    whole = box(0, 90, 0, 90)  # too large
    big, part = box(10, 50, 10, 50), box(20, 30, 20, 30)
    tiny = box(60, 62, 60, 62)
    shadow = box(10, 40, 100, 120)  # unlit
    lab = labels_from_masks([part, whole, tiny, shadow, big], lit, min_area=50,
                            max_fraction=0.5)
    assert lab.max() == 2
    assert lab[25, 25] != lab[15, 15] != 0
    assert lab[61, 61] == lab[20, 110] == lab[80, 80] == 0


def two_segments():
    lab = np.zeros((100, 120), np.int32)
    lab[10:50, 10:50] = 1
    lab[50:90, 60:110] = 2
    lab[12:20, 70:74] = 3  # small things, which the music effects light
    lab[30:38, 80:85] = 4
    return lab


@pytest.mark.parametrize("name", sorted(effects.EFFECTS))
def test_effects_only_light_segments(name):
    lab = two_segments()
    c = effects.camera_canvas(lab)
    for t in (0.0, 3.7, 19.0):
        img = effects.draw(c, name, t)
        assert img.shape == (100, 120, 3) and img.dtype == np.uint8
        assert not img[lab == 0].any()
    assert img[lab > 0].any()


def test_neighbouring_segments_get_different_colours():
    lab = np.zeros((40, 100), np.int32)
    for i in range(8):
        lab[5:35, 4 + 12 * i : 14 + 12 * i] = i + 1
    swatch = effects.neighbour_colouring(lab, len(effects.PALETTE))
    assert all(swatch[i] != swatch[i + 1] for i in range(1, 8))


def test_tour_visits_shelves_left_to_right_one_at_a_time():
    lab = np.zeros((100, 120), np.int32)
    lab[60:80, 10:30] = 1  # lower shelf
    lab[10:30, 80:100] = 2  # upper right
    lab[14:30, 10:30] = 3  # upper left, centre slightly lower
    c = effects.camera_canvas(lab)
    assert list(effects.reading_order(c.centers)[1:]) == [2, 1, 0]
    for step, label in enumerate((3, 2, 1)):
        img = effects.draw(c, "tour", step * 0.6 + 0.1)
        bright = np.unique(lab[img.max(axis=2) > 200])
        assert list(bright) == [label]


def test_projector_canvas_follows_mapping():
    # projector is the camera at twice the resolution
    ys, xs = np.mgrid[0:100, 0:120].astype(np.float32)
    m = Mapping(xs * 2, ys * 2, np.ones((100, 120), bool),
                np.zeros((100, 120, 3), np.uint8), (240, 200))
    c = effects.projector_canvas(two_segments(), m.invert())
    img = effects.draw(c, "fill")
    assert img.shape == (200, 240, 3)
    assert img[60, 60].any() and img[140, 170].any()
    assert not img[140, 60].any()


def test_tiles_cover_box_and_cut_masks_are_detected():
    whole = (slice(10, 90), slice(20, 120))
    windows = tiles(whole)
    cover = np.zeros((100, 130), bool)
    for w in windows:
        cover[w] = True
    assert cover[whole].all() and cover.sum() == cover[whole].sum()
    first = windows[0]  # top left: only its right and bottom sides are internal
    shape = cover.shape
    assert not cut_by_window(box(10, 20, 20, 30, shape), first, whole)
    assert cut_by_window(box(15, 25, 30, first[1].stop, shape), first, whole)


def test_near_duplicates_are_dropped():
    a, b, part = box(10, 50, 10, 50), box(10, 50, 11, 50), box(10, 30, 10, 50)
    assert len(drop_duplicates([a, b, part])) == 2


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_effects_stay_upright_however_the_camera_is_held(turns):
    # projector space scene: one object high up on the left, one low on the right
    scene = np.zeros((100, 160), np.int32)
    scene[10:30, 20:40] = 1
    scene[70:90, 120:140] = 2
    ys, xs = np.mgrid[0:100, 0:160].astype(np.float32)
    # the camera sees the same scene, rolled by quarter turns
    labels = np.rot90(scene, turns).copy()
    px, py = (np.rot90(v, turns).copy() for v in (xs, ys))
    m = Mapping(px, py, np.ones(labels.shape, bool),
                np.zeros((*labels.shape, 3), np.uint8), (160, 100))
    c = effects.projector_canvas(labels, m.invert())
    assert c.centers[1, 0] < c.centers[2, 0] and c.centers[1, 1] < c.centers[2, 1]
    row, col = np.unravel_index(c.index, c.shape)
    assert np.corrcoef(c.x, col)[0, 1] > 0.99 and np.corrcoef(c.y, row)[0, 1] > 0.99
    assert c.top[1] < c.centers[1, 1] < c.top[2]


def test_fireworks_come_one_at_a_time_with_dark_in_between():
    c = effects.camera_canvas(two_segments())
    bursts = [effects._burst(c, n) for n in range(-2, 40)]
    for a, b in zip(bursts, bursts[1:]):
        assert b["launch"] >= a["launch"] + effects.RISE + effects.LIFE - 1e-9
    just_before = bursts[12]["launch"] - 0.01
    assert effects.draw(c, "fireworks", just_before).max() < 20


@pytest.mark.parametrize("name", ["equalizer", "melody"])
def test_music_effects_skip_big_segments(name):
    lab = two_segments()
    img = effects.draw(effects.camera_canvas(lab), name, 0.0, 1.0, effects.Signals.silent())
    assert not img[lab == 1].any() and not img[lab == 2].any()
