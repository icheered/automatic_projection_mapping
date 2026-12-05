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
- Last 2 bits per axis (finest stripes) are decoded but not contrast-checked
  (`lenient_bits=2`): they blur below webcam resolution. Costs a few px of error.
- Scan logic is hardware-agnostic (`run_scan(show, grab, proj_size)`), so tests use a
  simulated projector+camera (known homography + noise).

## Pipeline / modules (`src/automatic_projection_mapping/`)
1. `graycode.py`: `generate(w,h)`, `decode(captures,w,h)`. Done, tested.
2. `scan.py`: `run_scan`, `OpenCVProjector` (fullscreen window on the projector monitor),
   `OpenCVCamera` (locks exposure/WB, settle delay, buffer flush, frame averaging).
   Logic tested in simulation. **Hardware classes untested on real hardware.**
3. `mapping.py`: `Mapping` (`.npz`: cam_to_proj_x/y, valid, reference image, proj_size),
   `invert()` -> `InverseMap.warp()`. Done, tested.
4. `render.py`: `render(overlay, inv)`. Done, tested in simulation.
5. `cli.py`: `apm scan | render | show`. See README for usage.
6. **`compose` (NOT STARTED):** take `mapping_reference.png` (white-light camera image),
   segment it (SAM / SAM 2 via `segment-anything` or `ultralytics`; optionally Depth Anything),
   generate a static overlay image in camera space (e.g. per-object colour fills, edge glow),
   save as a file for `apm render`. Later: animations (shader-like effects per segment,
   precomputed or per-frame remap, fullscreen playback loop).

## Status
- [x] Gray code gen/decode, mapping file, inversion, render, CLI, simulated tests (6 pass)
- [x] Pushed to `origin/main` (git@github.com:icheered/automatic_projection_mapping.git)
- [ ] **Next: first hardware-in-the-loop scan on the laptop** (see checklist below)
- [ ] `compose` module (segmentation + overlay)
- [ ] Animation playback
- [ ] Stretch: radiometric compensation (boost light on dark objects), live re-scan,
      depth-aware effects

## Hardware test checklist
1. `uv sync`, `uv run pytest` (should pass without hardware).
2. Dark room; projector and camera fixed. Projector extended as a second monitor; find its
   desktop offset and pass `--proj-offset X,Y` (CLI default is 1920,0).
3. `uv run apm scan --proj-size 1920x1080 --proj-offset X,Y [--cam-size 1920x1080]`.
   Expect: `mapping.npz`, `mapping_reference.png`, and a printed % of camera pixels mapped.
4. Sanity-check: render a test overlay (grid / checkerboard / a box drawn around a
   bookcase item in camera space), `apm render`, `apm show`, and confirm it lands where
   intended. Debug views of the decoded x/y maps would help if it doesn't.
5. Likely tuning: `--exposure` (raw units differ per webcam/backend; V4L2 manual mode is
   set via `CAP_PROP_AUTO_EXPOSURE=1`), `--settle` (latency; default 0.15 s),
   `--min-contrast` (default 12), `lenient_bits`, camera flush/average counts.

## Known risks
- Webcam auto exposure / white balance drifting mid-scan (must be locked).
- Pattern/capture sync: the frame grabbed may predate the pattern change (raise `--settle`).
- Occluded/shadowed areas (deep shelves, tall objects) can never be lit; they stay holes.
- Camera and projector resolution mismatch affects mapping density and inversion fill.
- Ambient light reduces contrast; scan in the dark.
