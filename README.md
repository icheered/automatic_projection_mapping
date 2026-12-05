# Automatic projection mapping

> Full project plan, design decisions and status: see [PLAN.md](PLAN.md).

Camera + projector + Gray code structured light = automatic mapping of projector
pixels to what the camera sees, so any camera-space image can be projected onto a scene.

```
uv run apm scan --debug scan_debug --save-captures captures.npz  # -> mapping.npz, mapping_reference.png
uv run apm decode captures.npz --min-contrast 8 --debug scan_debug  # re-decode offline
uv run apm render mapping.npz overlay.png --out projector.png # overlay is in camera space
uv run apm show projector.png                                # Esc/q to close
uv run --group segment apm segment mapping.npz               # -> segments.npz + preview (SAM 2)
uv run apm compose segments.npz --effect fill                # still, camera space -> overlay.png
uv run apm play mapping.npz segments.npz --effect party      # animate; Esc/q to stop
uv run pytest
```

Pipeline: `scan` (graycode.py, scan.py) -> `Mapping` file (mapping.py) -> `render` (render.py).
Then `segment` (segment.py, objects via SAM 2) -> `compose` / `play` (effects.py).
Effects: sparkle, neon, party (cycles those two), fill, rainbow, ripple, and
christmas, winter, holidays (alternates the two),
inspect (solid colour per segment, for checking the segmentation) and tour (one
segment at a time; `--speed 0.5` to go slower).
`segment` needs the optional `segment` dependency group (PyTorch, ~GBs, plus a model
download on first use); everything else runs without it.
Scan tips: dark room, fixed camera/projector. Exposure is calibrated against projected
white unless `--exposure` is given. The projector display is picked by resolution
(`--proj-size`); override with `--display N`.
Over SSH, set `XDG_RUNTIME_DIR=/run/user/$(id -u) WAYLAND_DISPLAY=wayland-1`.
