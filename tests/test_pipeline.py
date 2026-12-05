"""Simulated projector+camera: the camera sees the projector through a known
homography, so we can check the recovered mapping against ground truth."""

import cv2
import numpy as np
import pytest

from automatic_projection_mapping import graycode
from automatic_projection_mapping.mapping import Mapping, invert
from automatic_projection_mapping.render import render
from automatic_projection_mapping.scan import run_scan

PROJ = (320, 200)  # non power of two on purpose
CAM = (400, 300)
# projector -> camera: scale + rotation + perspective, projector fills part of the view
H_P2C = np.array([[1.1, 0.15, 30.0], [-0.1, 1.0, 40.0], [2e-4, 1e-4, 1.0]])


class SimRig:
    def __init__(self, noise=2.0, ambient=20.0, albedo=0.7, seed=0):
        self.rng = np.random.default_rng(seed)
        self.noise, self.ambient, self.albedo = noise, ambient, albedo
        self.last = None

    def show(self, img):
        self.last = img

    def grab(self):
        lit = cv2.warpPerspective(
            self.last.astype(np.float32), H_P2C, CAM, flags=cv2.INTER_LINEAR
        )
        frame = lit * self.albedo + self.ambient
        frame += self.rng.normal(0, self.noise, frame.shape)
        return np.clip(frame, 0, 255).astype(np.uint8)


def ground_truth():
    """True projector coord for every camera pixel, and where it's in-bounds."""
    ys, xs = np.mgrid[0 : CAM[1], 0 : CAM[0]].astype(np.float64)
    pts = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    p = np.linalg.inv(H_P2C) @ pts
    px, py = (p[0] / p[2]).reshape(xs.shape), (p[1] / p[2]).reshape(xs.shape)
    inb = (px >= 2) & (px <= PROJ[0] - 3) & (py >= 2) & (py <= PROJ[1] - 3)
    return px, py, inb


def test_graycode_roundtrip_identity():
    w, h = PROJ
    pats = graycode.generate(w, h)
    assert len(pats) == graycode.num_patterns(w, h)
    px, py, valid = graycode.decode(pats, w, h)
    assert valid.all()
    assert (px == np.arange(w)[None, :]).all()
    assert (py == np.arange(h)[:, None]).all()


def test_scan_recovers_mapping_under_noise():
    rig = SimRig()
    m = run_scan(rig.show, rig.grab, PROJ)
    gx, gy, inb = ground_truth()

    # camera pixels outside the projector footprint must be rejected
    assert not m.valid[~inb & (np.abs(gx - PROJ[0] / 2) > PROJ[0])].any()
    # in-footprint pixels are almost all decoded, and correctly
    assert m.valid[inb].mean() > 0.95
    ok = m.valid & inb
    err = np.hypot(m.cam_to_proj_x - gx, m.cam_to_proj_y - gy)[ok]
    assert np.median(err) < 1.0
    assert (err < 3).mean() > 0.98


def test_scan_rejects_shadow():
    rig = SimRig()
    grab = rig.grab

    def shadowed():
        f = grab()
        f[100:150, 150:250] = 20  # a region the projector can't reach
        return f

    m = run_scan(rig.show, shadowed, PROJ)
    assert not m.valid[105:145, 155:245].any()


def test_render_lands_on_target():
    """End to end: render a camera-space image and 'project' it through the sim;
    the camera should see (approximately) the image we asked for."""
    rig = SimRig(noise=1.0, ambient=0.0, albedo=1.0)
    m = run_scan(rig.show, rig.grab, PROJ)
    inv = m.invert()

    # target in camera space: gradient + circle, restricted to the lit area
    target = np.zeros((CAM[1], CAM[0]), np.uint8)
    cv2.circle(target, (200, 150), 60, 255, -1)
    out = render(target, inv)
    assert out.shape == (PROJ[1], PROJ[0])

    rig.show(out)
    seen = rig.grab().astype(np.float32)
    _, _, inb = ground_truth()
    mask = inb & m.valid
    # compare away from the circle's edge, where resampling blur lives
    core = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    diff = np.abs(seen - target.astype(np.float32))[core]
    assert diff.mean() < 12
    # and the inside of the circle is actually bright
    assert seen[150, 200] > 200


def test_invert_fills_gaps_but_not_far_holes():
    # camera at 1/2 the projector's resolution => scatter leaves gaps
    wp, hp, wc, hc = 64, 64, 32, 32
    ys, xs = np.mgrid[0:hc, 0:wc].astype(np.float32)
    valid = np.ones((hc, wc), bool)
    valid[:, :8] = False  # left quarter of the camera unmapped
    m = Mapping(xs * 2, ys * 2, valid, np.zeros((hc, wc, 3), np.uint8), (wp, hp))
    inv = invert(m)
    assert inv.valid[32, 40]  # interior gap filled
    assert not inv.valid[32, 2]  # far from any sample: stays dark
    # interior map is approximately the inverse of x*2
    assert abs(inv.map_x[32, 41] - 41 / 2) < 1.0


def test_mapping_save_load(tmp_path):
    rig = SimRig()
    m = run_scan(rig.show, rig.grab, PROJ)
    m.save(tmp_path / "m.npz")
    m2 = Mapping.load(tmp_path / "m.npz")
    assert m2.proj_size == PROJ
    assert np.array_equal(m.valid, m2.valid)
    assert np.array_equal(m.cam_to_proj_x, m2.cam_to_proj_x)
    assert np.array_equal(m.reference, m2.reference)
