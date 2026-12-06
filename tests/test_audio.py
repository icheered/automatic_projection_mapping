"""Music analysis on synthetic tracks, and effects reacting to signals."""

import numpy as np
import pytest

from automatic_projection_mapping import effects
from automatic_projection_mapping.audio import BANDS, RATE, Analyzer, Signals


def track(bpm: float, seconds: float, chord=(220.0, 261.63, 329.63), offset=0.13):
    """A kick on every beat, a hat between, and an A minor chord. Returns the
    samples and the kick times."""
    t = np.arange(int(seconds * RATE)) / RATE
    x = np.zeros_like(t)
    period, kicks, k = 60.0 / bpm, [], offset
    while k < seconds:
        kicks.append(k)
        on = (t >= k) & (t < k + 0.25)
        tt = t[on] - k
        x[on] += 0.8 * np.sin(2 * np.pi * (50 + 80 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 12)
        hat = k + period / 2
        on = (t >= hat) & (t < hat + 0.05)
        noise = np.random.default_rng(int(k * 100)).standard_normal(on.sum())
        x[on] += 0.15 * noise * np.exp(-(t[on] - hat) * 80)
        k += period
    for f in chord:
        x += 0.08 * np.sin(2 * np.pi * f * t)
    return x.astype(np.float32), kicks


def run(x: np.ndarray):
    """(time, signals) after every 10 ms of audio."""
    a, out = Analyzer(), []
    for i in range(0, len(x), 441):
        out.append((a.time, a.feed(x[i : i + 441])))
    return out


def test_silence_is_quiet():
    out = run(np.zeros(RATE * 5, np.float32))
    s = out[-1][1]
    assert s.level == 0 and s.bpm == 0 and s.beat < 0.01 and not s.bands.any()


@pytest.mark.parametrize("bpm", [100, 128, 150])
def test_tempo_and_beat_phase(bpm):
    x, kicks = track(bpm, 20)
    out = run(x)
    assert out[-1][1].bpm == pytest.approx(bpm, rel=0.02)
    for k in (k for k in kicks if k > 12):  # the grid is on the kicks, within 50 ms
        s = min(out, key=lambda o: abs(o[0] - k))[1]
        phase = s.phase if s.phase < 0.5 else s.phase - 1
        assert abs(phase) * 60 / bpm < 0.05


def test_harmony_finds_the_chord():
    s = run(track(120, 10)[0])[-1][1]
    assert set(np.argsort(s.chroma)[-3:]) == {9, 0, 4}  # A, C, E
    assert s.tonal_clarity > 0.2


def test_bass_is_not_treble():
    t = np.arange(RATE * 2) / RATE
    low = run((0.5 * np.sin(2 * np.pi * 80 * t)).astype(np.float32))[-1][1]
    high = run((0.5 * np.sin(2 * np.pi * 8000 * t)).astype(np.float32))[-1][1]
    assert low.bass > 0.3 and low.treble < 1e-3 and high.treble > 0.05 and high.bass < 1e-3
    assert np.argmax(low.bands) < BANDS // 4 < 3 * BANDS // 4 < np.argmax(high.bands)


def bookcase():
    """Five narrow standing books side by side, a pile of four flat ones, a door."""
    lab = np.zeros((200, 300), np.int32)
    for i in range(5):
        lab[40:100, 10 + 12 * i : 20 + 12 * i] = i + 1
    for i in range(4):
        lab[100 + 10 * i : 108 + 10 * i, 100:140] = 6 + i
    lab[20:90, 200:280] = 10
    return lab


def test_piles_are_bars_and_standing_books_are_not():
    c = effects.camera_canvas(bookcase())
    bars = effects.find_bars(c.box)
    assert bars.stacked[6:10].all() and not bars.stacked[1:6].any() and not bars.stacked[10]
    assert bars.position[1] < bars.position[6] < bars.position[10]


def test_equalizer_fills_with_the_level():
    c = effects.camera_canvas(bookcase())
    lab = bookcase()
    zeros = np.zeros(BANDS, np.float32)

    def lit(level):
        s = Signals(bands=np.full(BANDS, level, np.float32), peaks=zeros)
        return effects.draw(c, "equalizer", 0.0, 1.0, s)[lab > 0].astype(float).sum()

    assert lit(0.0) < lit(0.3) < lit(0.7) < lit(1.0)


def test_equalizer_lights_a_book_from_its_bottom():
    c = effects.camera_canvas(bookcase())
    s = Signals(bands=np.full(BANDS, 0.5, np.float32), peaks=np.zeros(BANDS, np.float32))
    img = effects.draw(c, "equalizer", 0.0, 1.0, s).astype(float).sum(axis=2)
    assert img[90:98, 12:18].mean() > 3 * img[42:50, 12:18].mean()  # bottom vs top


def test_effects_without_signals_see_silence():
    c = effects.camera_canvas(bookcase())
    for name in ("equalizer", "pulse", "melody"):
        assert effects.uses_signals(name)
        effects.draw(c, name, 1.0)  # no signals given
    assert not effects.uses_signals("neon")


def test_pulse_is_driven_by_the_beat_not_the_level():
    c = effects.camera_canvas(bookcase())
    loud = Signals(level=1.0, bass=1.0, beat_count=3, phase=0.3, tonal_hue=0.2)
    quiet = Signals(level=0.0, bass=0.0, beat_count=3, phase=0.3, tonal_hue=0.2)
    assert np.array_equal(effects.draw(c, "pulse", 0.0, 1.0, loud),
                          effects.draw(c, "pulse", 0.0, 1.0, quiet))
    later = Signals(beat_count=3, phase=0.6, tonal_hue=0.2)
    assert not np.array_equal(effects.draw(c, "pulse", 0.0, 1.0, loud),
                              effects.draw(c, "pulse", 0.0, 1.0, later))
