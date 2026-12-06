"""Music analysis for effects: spectrum, beat, tempo, harmony.

`Analyzer` turns mono audio into `Signals`, a snapshot effects can read. It is
fed samples (`feed`), so tests and files work the same as live capture. `Listener`
captures what the computer is playing (the default sink's monitor, through `parec`,
so no extra Python packages) and feeds an analyzer from a thread.

Everything that needs history (smoothing, peak hold, tempo, harmony) lives here,
so effects stay pure functions of (canvas, time, signals).
"""

from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass, field

import numpy as np

RATE = 44100
FFT = 2048
HOP = 512  # ~86 analysis frames per second
BANDS = 32
F_LO, F_HI = 50.0, 16000.0
FRAME_RATE = RATE / HOP

BPM_MIN, BPM_MAX = 70.0, 180.0
LOCK, UNLOCK = 0.2, 0.1  # tempo confidence to start / stop trusting the beat grid


def _zeros(n: int) -> np.ndarray:
    return np.zeros(n, np.float32)


@dataclass(frozen=True)
class Signals:
    """What the music is doing right now. All levels are 0..1 unless noted;
    the defaults are silence, which effects must handle."""

    bands: np.ndarray = field(default_factory=lambda: _zeros(BANDS))  # low to high
    peaks: np.ndarray = field(default_factory=lambda: _zeros(BANDS))  # slowly falling
    level: float = 0.0  # overall loudness
    bass: float = 0.0
    mid: float = 0.0
    treble: float = 0.0
    beat: float = 0.0  # 1 on a beat, decaying in about 0.15 s
    beat_count: int = 0  # increases on every beat
    phase: float = 0.0  # 0 on a beat, rising to 1 at the next
    bpm: float = 0.0  # 0 until a tempo is found
    tempo_confidence: float = 0.0
    chroma: np.ndarray = field(default_factory=lambda: _zeros(12))  # C..B, max 1
    tonal_hue: float = 0.0  # colour of the harmony, 0..1 (fifths are neighbours)
    tonal_clarity: float = 0.0  # 0 for noise, 1 for a single clear key
    pitch_height: float = 0.5  # where the melody sits, 0 low .. 1 high
    energy: float = 0.0  # loudness over the last few seconds
    trend: float = 0.0  # -1 fading out .. +1 building up

    @staticmethod
    def silent() -> "Signals":
        return Signals()


def _smooth(old, new, dt: float, attack: float, release: float):
    """Exponential smoothing, quick to rise and slow to fall."""
    tau = np.where(new > old, attack, release)
    return old + (new - old) * (1.0 - np.exp(-dt / tau))


class Analyzer:
    def __init__(self, rate: int = RATE):
        if rate != RATE:
            raise ValueError(f"analysis is tuned for {RATE} Hz audio")
        self.dt = HOP / RATE
        self.time = 0.0
        self.signals = Signals.silent()
        self._pending = _zeros(0)
        self._window = _zeros(FFT)
        self._hann = np.hanning(FFT).astype(np.float32)

        freqs = np.fft.rfftfreq(FFT, 1.0 / RATE)
        edges = np.geomspace(F_LO, F_HI, BANDS + 1) * FFT / RATE  # in bins
        self._slices = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            start = int(lo)
            self._slices.append((start, max(int(np.ceil(hi)), start + 1)))
        centres = np.sqrt(edges[:-1] * edges[1:]) * RATE / FFT
        self._bass = centres < 200
        self._treble = centres > 2500
        self._mid = ~self._bass & ~self._treble

        # chroma and pitch height come from the part of the spectrum where
        # notes are resolved
        note = (freqs >= 110) & (freqs <= 2000)
        self._note_bins = np.flatnonzero(note)
        midi = 69 + 12 * np.log2(freqs[self._note_bins] / 440.0)
        self._pitch_class = (np.round(midi).astype(int)) % 12
        height = (freqs >= 150) & (freqs <= 4000)
        self._height_bins = np.flatnonzero(height)
        self._log_f = np.log2(freqs[self._height_bins])

        self._ref = np.full(BANDS, -50.0)  # per-band loudness reference, dB
        self._bands = _zeros(BANDS)
        self._peaks = _zeros(BANDS)
        self._prev = None
        self._flux = np.zeros(int(6 * FRAME_RATE))  # newest last
        self._frames = 0
        self._last_onset = -1e9
        self._beat_count = 0
        self._period = 0.0  # seconds, 0 = unknown
        self._anchor = 0.0  # time of some beat on the grid
        self._confidence = 0.0
        self._locked = False
        self._last_phase = 0.0
        self._chroma = _zeros(12)
        self._height = 0.5
        self._fast = self._slow = 0.0

    # input -------------------------------------------------------------------

    def feed(self, samples: np.ndarray) -> Signals:
        """Add mono float samples (-1..1); returns the newest signals."""
        self._pending = np.concatenate([self._pending, samples.astype(np.float32)])
        while len(self._pending) >= HOP:
            hop, self._pending = self._pending[:HOP], self._pending[HOP:]
            self._step(hop)
        return self.signals

    # per frame ---------------------------------------------------------------

    def _step(self, hop: np.ndarray) -> None:
        dt = self.dt
        self._window = np.concatenate([self._window[HOP:], hop])
        mag = np.abs(np.fft.rfft(self._window * self._hann)) * (4.0 / FFT)
        self.time += dt
        self._frames += 1

        raw = np.array([mag[a:b].mean() for a, b in self._slices])
        db = 20.0 * np.log10(raw + 1e-9)
        self._ref = np.maximum(np.maximum(self._ref - 3.0 * dt, db), -50.0)
        target = np.clip((db - (self._ref - 30.0)) / 30.0, 0.0, 1.0)
        self._bands = _smooth(self._bands, target, dt, 0.02, 0.12).astype(np.float32)
        self._peaks = np.maximum(self._bands, self._peaks - 0.6 * dt)
        level = float(self._bands.mean())

        self._onsets(np.log1p(30.0 * raw))
        self._harmony(mag, level)
        self._fast += (level - self._fast) * (1 - np.exp(-dt / 0.4))
        self._slow += (level - self._slow) * (1 - np.exp(-dt / 4.0))

        beat, phase, bpm = self._rhythm()
        z = (self._chroma * np.exp(
            2j * np.pi * ((np.arange(12) * 7) % 12) / 12)).sum()
        total = float(self._chroma.sum())
        self.signals = Signals(
            bands=self._bands.copy(), peaks=self._peaks.copy(), level=level,
            bass=float(self._bands[self._bass].mean()),
            mid=float(self._bands[self._mid].mean()),
            treble=float(self._bands[self._treble].mean()),
            beat=beat, beat_count=self._beat_count, phase=phase, bpm=bpm,
            tempo_confidence=float(self._confidence),
            chroma=self._chroma.copy(),
            tonal_hue=float((np.angle(z) / (2 * np.pi)) % 1.0),
            tonal_clarity=float(abs(z) / total) if total > 1e-6 else 0.0,
            pitch_height=float(self._height),
            energy=float(self._slow),
            trend=float(np.clip((self._fast - self._slow) / (self._slow + 0.1), -1, 1)),
        )

    def _harmony(self, mag: np.ndarray, level: float) -> None:
        if level < 0.02:  # silence: keep what we had, fading out slowly
            self._chroma *= np.exp(-self.dt / 3.0)
            return
        power = mag[self._note_bins] ** 2
        chroma = np.bincount(self._pitch_class, power, 12)
        if chroma.max() > 1e-12:
            chroma /= chroma.max()
            self._chroma = _smooth(self._chroma, chroma, self.dt, 0.25, 0.5).astype(
                np.float32)
        p = mag[self._height_bins] ** 2
        if p.sum() > 1e-12:
            octaves = (p * self._log_f).sum() / p.sum()
            lo, hi = np.log2(150.0), np.log2(4000.0)
            height = float(np.clip((octaves - lo) / (hi - lo), 0.0, 1.0))
            self._height += (height - self._height) * (1 - np.exp(-self.dt / 0.15))

    # beat and tempo ----------------------------------------------------------

    def _onsets(self, bands: np.ndarray) -> None:
        """Spectral flux: how much the spectrum grew since the last frame, with
        a peak picked (one frame late) when it clearly stands out."""
        flux = 0.0 if self._prev is None else float(np.maximum(bands - self._prev, 0).sum())
        self._prev = bands
        self._flux = np.roll(self._flux, -1)
        self._flux[-1] = flux
        recent = self._flux[-int(FRAME_RATE) :]
        before, peak, after = self._flux[-3], self._flux[-2], self._flux[-1]
        if (peak > before and peak >= after and peak > recent.mean() + 1.2 * recent.std()
                and peak > 0.5 and self.time - self._last_onset > 0.1):
            self._last_onset = self.time - self.dt
            if not self._locked:
                self._beat_count += 1
        if self._frames % int(FRAME_RATE / 2) == 0 and self._frames > 3 * FRAME_RATE:
            self._tempo()

    def _tempo(self) -> None:
        """Tempo from the autocorrelation of the onset strength, beat phase from
        where the onsets of the last few seconds line up on that tempo."""
        o = self._flux - self._flux.mean()
        energy = float((o * o).sum())
        if energy < 1e-6:
            self._confidence *= 0.5
            return
        n = len(o)
        spectrum = np.fft.rfft(o, 2 * n)
        ac = np.fft.irfft(spectrum * np.conj(spectrum))[:n] / energy
        lags = np.arange(int(FRAME_RATE * 60 / BPM_MAX), int(FRAME_RATE * 60 / BPM_MIN) + 1)
        bpms = 60.0 * FRAME_RATE / lags
        prior = np.exp(-0.5 * (np.log2(bpms / 120.0) / 1.0) ** 2)  # people like ~120
        k = int(np.argmax(ac[lags] * prior))
        lag = float(lags[k])
        if 0 < k < len(lags) - 1:  # parabolic peak: sub-frame tempo precision
            a, b, c = ac[lags[k - 1]], ac[lags[k]], ac[lags[k + 1]]
            if a - 2 * b + c < 0:
                lag += 0.5 * (a - c) / (a - 2 * b + c)
        confidence = float(np.clip(ac[lags[k]] * 2.0, 0.0, 1.0))
        self._confidence += (confidence - self._confidence) * 0.5
        if self._confidence >= LOCK:
            self._locked = True
        elif self._confidence < UNLOCK:
            self._locked = False
        if not self._locked:
            return

        period = lag * HOP / RATE
        if self._period == 0.0 or abs(period / self._period - 1) > 0.06:
            self._period, first = period, self._period == 0.0
        else:
            self._period += 0.3 * (period - self._period)
            first = False
        # the age (frames since the newest beat) whose grid collects the most flux
        smooth = np.convolve(self._flux, [0.25, 0.5, 0.25], "same")
        p = lag
        ages = np.arange(int(p))
        beats = int((n - 1) // p)
        idx = np.round(ages[:, None] + p * np.arange(beats)[None, :]).astype(int)
        score = smooth[n - 1 - np.minimum(idx, n - 1)].sum(axis=1)
        age = int(np.argmax(score))
        found = self.time - age * HOP / RATE
        if first:
            self._anchor = found
        else:
            off = ((found - self._anchor) / self._period + 0.5) % 1.0 - 0.5
            self._anchor += 0.4 * off * self._period

    def _rhythm(self) -> tuple[float, float, float]:
        """(beat pulse, phase, bpm) for this frame."""
        if self._locked and self._period > 0:
            phase = ((self.time - self._anchor) / self._period) % 1.0
            if phase < self._last_phase:
                self._beat_count += 1
            self._last_phase = phase
            return float(np.exp(-phase * self._period / 0.12)), phase, 60.0 / self._period
        since = self.time - self._last_onset
        self._last_phase = 0.0
        return float(np.exp(-since / 0.12)), float(min(since / 0.5, 0.999)), 0.0


# capture ---------------------------------------------------------------------


class Listener:
    """Captures what the machine is playing and keeps an `Analyzer` current.
    `source` is a PulseAudio/PipeWire source name (default: the monitor of the
    default output; use a microphone's name to react to a room instead)."""

    def __init__(self, source: str | None = None):
        self.analyzer = Analyzer()
        self.source = source or "@DEFAULT_MONITOR@"
        self.error: str | None = None
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    @property
    def signals(self) -> Signals:
        return self.analyzer.signals

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        if self.running:
            return True
        cmd = ["parec", "--device", self.source, "--format=float32le",
               f"--rate={RATE}", "--channels=1", "--latency-msec=30"]
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL)
        except OSError as e:
            self.error = f"cannot capture audio ({e}); is `parec` installed?"
            return False
        self.error = None
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()
        return True

    def _pump(self) -> None:
        proc = self._proc
        while True:
            data = proc.stdout.read(4 * HOP)
            if len(data) < 4 * HOP:
                break
            self.analyzer.feed(np.frombuffer(data, np.float32))
        self.error = "audio capture stopped"
        self.analyzer.signals = Signals.silent()

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            self._proc = None
