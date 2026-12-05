# Project plan & context (read this first)

## Goal
Automatic projection mapping. A projector is aimed at a wall of bookcases (books, trinkets,
photo frames; an electric screen can be rolled down in front for movies). A laptop webcam
looks at the same area. Instead of mapping by hand, we scan the scene so that any image or
animation defined in *camera space* can be shown on the bookcase, aligned to its contents,
for parties.

Owner is an engineer (algorithms / CV / image processing) who wants to *build*, not learn;
no need to explain basics. Python, managed with `uv` (Python 3.12).

## Prior art (quick search, Dec 2026)
Nothing packages this end to end. Pieces exist: `elerac/structuredlight` (Gray code lib),
OpenCV `structured_light` module, `sltk`, `3DScanner-GrayCode`, `SLStudio` (3D scanners;
more than needed here). Commercial tools (MadMapper, Resolume) need manual mapping.
We wrote our own small numpy Gray code implementation instead of depending on these.

## Design decisions
- **Gray code structured light instead of a 1-pixel sweep.** Same pixel-to-pixel mapping in
  ~46 frames (1080p) instead of ~2M, far more light per frame, robust to uneven reflectance.
  Each bit is projected with its inverse, so decoding is `pos > inv` with no global threshold.
- **Mapping is camera -> projector** (what each camera pixel sees), then inverted to
  projector -> camera for rendering (`Mapping.invert`): scatter-average, then fill gaps by
  normalized box convolution, only within a max distance of real samples so shadows stay dark.
- **Overlay content lives in camera space**; `render` warps it into projector space with
  `cv2.remap`. For animation, reuse the same inverse maps per frame.
- The finest bits per axis are decoded but not contrast-checked (`lenient_bits`):
  they blur below webcam resolution. CLI defaults after tuning on real captures:
  `--lenient-bits 4 --min-contrast 5` (8.8% of camera pixels mapped vs 4.4% at 2/12,
  of ~11% lit; local-consistency outliers unchanged).
- Projector window is SDL (`pygame-ce`), picked by resolution: COSMIC/Wayland ignores
  `cv2.moveWindow`. libdecor is disabled because it hung window creation.
- Scan logic is hardware-agnostic (`run_scan(show, grab, proj_size)`), so tests use a
  simulated projector+camera (known homography + noise).

## Pipeline / modules (`src/automatic_projection_mapping/`)
1. `graycode.py`: `generate(w,h)`, `decode(captures,w,h)`. Done, tested.
2. `scan.py`: `run_scan`, `SDLProjector` (fullscreen on the projector output),
   `OpenCVCamera` (V4L2 MJPG, calibrated manual exposure, settle, flush, averaging).
   `debug.py` writes decoded x/y maps, valid mask and contrast images.
3. `mapping.py`: `Mapping` (`.npz`: cam_to_proj_x/y, valid, reference image, proj_size),
   `invert()` -> `InverseMap.warp()`. Done, tested.
4. `render.py`: `render(overlay, inv)`. Done, tested in simulation.
5. `cli.py`: `apm scan | decode | render | show`. See README for usage.
6. `segment.py`: SAM 2.1 small (HF `transformers`) on the brightened reference photo,
   one pass over the lit area plus overlapping 3x2 tiles (small objects are missed
   otherwise), masks merged into a label image (`segments.npz`). 122 segments on the
   first scan; the three small frames on the bottom row are still missed.
7. `effects.py`: per-segment effects on a `Canvas` (precomputed per-pixel features), in
   camera space (`apm compose`) or projector space (`apm play`, no per-frame warp),
   threaded; 30 fps at 1080p on the laptop.

## Status
- [x] Gray code gen/decode, mapping file, inversion, render, CLI, simulated tests (6 pass)
- [x] Pushed to `origin/main` (git@github.com:icheered/automatic_projection_mapping.git)
- [x] First hardware scan and projected-outline check: edges land within a few camera px
- [ ] Rescan with the laptop closer (needs a longer HDMI cable)
- [x] Segmentation (`apm segment`), effects (`apm compose`), playback (`apm play`)
- [ ] Tune effects by eye (brightness on dark objects, speeds, new effects)
- [ ] Check playback frame rate on the Steam Deck
- [ ] Stretch: radiometric compensation (boost light on dark objects), live re-scan,
      depth-aware effects

## Hardware setup (laptop)
- Epson projector on HDMI, 1920x1080; COSMIC (Wayland); webcam `/dev/video0`.
- Scan: dark room, projector in brightest mode,
  `uv run apm scan --debug scan_debug --save-captures captures.npz`.
  Over SSH set `XDG_RUNTIME_DIR=/run/user/$(id -u) WAYLAND_DISPLAY=wayland-1`.
- Signal is weak: exposure calibrates to 1200 (max 1250). Pattern changes take
  0.36-0.48 s to reach the camera (`--settle 0.3` plus 5 flushed frames).
- Bookcases fill only ~38% of the camera width; moving closer should help most.
- Dark gaps and deep shadows are unmapped, so thin outlines drawn in the gaps around
  an object can disappear. `compose` should draw on the objects themselves.

## Future: split projection and capture across devices (noted, NOT to be built yet)
The owner wants to eventually:
- keep a Steam Deck permanently on the projector (projects patterns, plays animations,
  generates and analyses the calibration),
- use a phone as the camera, placed in a better (closer) spot, sending captures to the
  Steam Deck.

Keep this in mind in current work:
- `run_scan(show, grab, proj_size)` stays the seam: a phone camera is another `grab`.
  Network sync/latency and locking the phone's exposure/white balance/focus will matter;
  `grab` must only return frames taken after the pattern settled.
- Decoding, rendering and playback must not depend on a local webcam or on V4L2.
- Playback needs only numpy/OpenCV/SDL and saved files (mapping, segments). Heavy
  dependencies (torch, SAM) stay in the optional `segment` dependency group, so
  segmentation can run on another machine.
- Don't assume camera resolution or aspect ratio.

## Known risks
- Webcam auto exposure / white balance drifting mid-scan (must be locked).
- Pattern/capture sync: the frame grabbed may predate the pattern change (raise `--settle`).
- Occluded/shadowed areas (deep shelves, tall objects) can never be lit; they stay holes.
- Camera and projector resolution mismatch affects mapping density and inversion fill.
- Ambient light reduces contrast; scan in the dark.
