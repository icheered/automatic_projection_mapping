"""Laser presets: thin light on black, any projector size, no scan."""

import numpy as np
import pytest

from automatic_projection_mapping import lasers

from test_stage import make_stage

SIZE = (640, 360)


@pytest.mark.parametrize("name", lasers.NAMES)
def test_presets_draw_thin_light_on_black(name):
    for t in (0.0, 4.2, 31.0):
        img = lasers.render(name, SIZE, t, beam=1)
        assert img.shape == (360, 640, 3) and img.dtype == np.uint8
        assert 0 < (img.max(axis=2) > 0).mean() < 0.25
    assert not lasers.render(name, SIZE, 1.0, brightness=0.0).any()


@pytest.mark.parametrize("name", lasers.NAMES)
def test_presets_move(name):
    assert (lasers.render(name, SIZE, 0.0) != lasers.render(name, SIZE, 0.7)).any()


def test_stage_plays_lasers_without_a_scan(tmp_path):
    stage, hub, windows = make_stage(tmp_path)
    hub.commands.put({"action": "laser", "preset": "tunnel"})
    hub.commands.put({"action": "set", "beam": 3})
    stage.step()
    assert stage.mode == "laser" and stage.laser == "tunnel" and stage.beam == 3
    assert windows[0].frames == 1 and hub.status["laser"] == "tunnel"
    assert stage.frame().any()


@pytest.mark.parametrize("name", lasers.NAMES)
def test_look_controls_change_the_picture(name):
    base = lasers.render(name, SIZE, 3.0)
    for key, (low, high, default) in lasers.LOOK.items():
        for value in (low, high):
            img = lasers.render(name, SIZE, 3.0, **{key: value})
            assert img.shape == base.shape
    assert (lasers.render(name, SIZE, 3.0, count=0.3) != base).any() or name == "show"
    assert not (lasers.render(name, SIZE, 3.0, color=0.0)[..., 0] != lasers.render(name, SIZE, 3.0, color=0.0)[..., 2]).any()


def test_stage_clamps_look_controls(tmp_path):
    stage, hub, _ = make_stage(tmp_path)
    hub.commands.put({"action": "set", "count": 99, "hue": 0.5})
    stage.step()
    assert stage.look["count"] == 3.0 and stage.look["hue"] == 0.5
    assert hub.status["look"]["count"] == 3.0
