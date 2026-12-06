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

8. `audio.py` + music effects: `Analyzer` (numpy: 32-band spectrum with peak hold, onset
   flux, tempo by autocorrelation and a phase-locked beat grid, chroma, pitch height, build-up
   trend) fills a `Signals` snapshot; `Listener` captures the default sink monitor via `parec`.
   Effects stay pure functions of `(canvas, t, signals)`; all history lives in the analyzer.
   `equalizer` groups stacked segments into bars (`find_bars`), `pulse` and `melody` are
   beat- and harmony-driven. Synthetic-track tests: tempo within 2%, beat grid within 50 ms.
   Not tried yet: live check of the effects on the projector, drops/breaks, downbeat.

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

## Remote camera: host and camera on separate devices (in progress)
The projector host (laptop now, Steam Deck later) runs `apm serve`; any device with a
browser provides the camera. Platform-agnostic by design (owner's phone: Samsung S25 FE),
same Wi-Fi.

```
 host: SDL projector + HTTPS/WebSocket server  <->  /camera  (phone, laptop, ...)
       decode, segmentation, playback          <->  /control (any browser)
```
- The host drives: show pattern, ask the camera for a frame, receive it. A remote camera
  is just another `grab` for `run_scan`.
- Browsers need HTTPS for camera access: self-signed certificate; random token in the URL
  (the page controls the projector and receives photos of the room; LAN only).
- Timing: probe the projector-to-camera delay before each scan.
- Exposure/focus/white balance are locked where the browser supports it; elsewhere rely
  on pattern/inverse decoding.
- Phone must be mounted still; compare first and last white frame to detect movement.
- Heavy work (SAM) runs once per scan, so its speed matters little outside development.
  torch stays in the optional `segment` group.

Implementation: `service.py` (unit file), `server.py` (aiohttp, certificate, token, `Hub`), `stage.py` (main-thread
projector loop), `remote.py` (probe, exposure choice, scan), `web/camera.html`,
`web/control.html`.

Findings (laptop webcam through Chrome):
- Locked exposure is not always better: this webcam gains up in automatic mode only, so
  the scan measures usable pixels both ways and keeps the better one (auto: 7.5x more).
- With room lights on, that scan mapped 11.8% of camera pixels, against 8.8% for the
  direct `apm scan` (locked exposure) in the dark. `apm scan` could adopt the same choice.
- Measured projector-to-browser delay 0.2 s; a scan takes about 50 s; SAM 2 on the
  RTX 3050 about 77 s with the tiled passes.

- SAM 2 without the GPU on the laptop CPU: 932 s (niced, other work running), vs about
  77 s on the RTX 3050. Expect the Steam Deck CPU to be slower still (not measured);
  consider fewer tiles / the tiny model, the Deck's GPU, or offloading to the laptop.

Phases:
- [x] 0. Phone camera page (S25 FE, Chrome: exposure/ISO/white balance controllable;
      camera selector, zoom, framing check)
- [x] 1. Remote scan from the phone: 44.6-47.9% of camera pixels mapped (portrait 1080p),
      vs 8.8% with the laptop webcam
- [x] 2. Control page: status, scan list, segmentation queue, effects; projector window
      only on demand (Esc closes it, server stays); `apm service install` (systemd user
      unit); a browser that used the control link once is paired by cookie
- [ ] 3. Resolution independence and better segmentation with the better camera
- [ ] 4. Steam Deck: install, measure segmentation time and playback fps, easy launch
      (laptop stays connected until the system works)

## Known risks
- Webcam auto exposure / white balance drifting mid-scan (must be locked).
- Pattern/capture sync: the frame grabbed may predate the pattern change (raise `--settle`).
- Occluded/shadowed areas (deep shelves, tall objects) can never be lit; they stay holes.
- Camera and projector resolution mismatch affects mapping density and inversion fill.
- Ambient light reduces contrast; scan in the dark.
