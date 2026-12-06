# Automatic projection mapping

> Full project plan, design decisions and status: see [PLAN.md](PLAN.md).

Camera + projector + Gray code structured light = automatic mapping of projector
pixels to what the camera sees, so any camera-space image can be projected onto a scene.

```
uv run apm scan --debug scan_debug --save-captures captures.npz  # -> mapping.npz, mapping_reference.png
uv run apm decode captures.npz --min-contrast 8 --debug scan_debug  # re-decode offline
uv run apm render mapping.npz overlay.png --out projector.png # overlay is in camera space
uv run apm show projector.png                                # Esc/q to close
uv run --group segment-amd apm segment mapping.npz               # -> segments.npz + preview (SAM 2)
uv run apm compose segments.npz --effect fill                # still, camera space -> overlay.png
uv run apm play mapping.npz segments.npz --effect party      # animate; Esc/q to stop
uv run apm laser tunnel                                      # lines/points on black, for smoke; no scan needed
uv run apm preview --effect equalizer                        # window on this computer, no projector;
                                                             # reloads effects.py on save, </> switch effect
uv run pytest
```

## Remote camera (phone or any browser)
```
uv run --group segment-amd apm service install   # background service, starts with the desktop
uv run apm link                              # open this once on each device you control from
uv run apm service status | uninstall
uv run --group segment-amd apm serve --preview   # same, but output in a window on this computer
uv run --group segment-amd apm serve             # or run it in a terminal instead
```
The projector window stays closed until a device asks for something to be shown (or "Open
full screen"); Esc or q on the host closes it and leaves the server running. The control
page shows the status, lists the scans and their segmentation, and starts effects. Once a
browser has opened the control link it only needs `host:port`; "Use this device as the
camera" puts the camera on the same page.
On the camera device, type the printed `host:port` or scan the QR code (projected on a
flat patch of the last scan, and shown on the control page). That address only gives
camera access; the printed control link opens everything. Same network; the certificate is self-signed, so accept the browser warning.
On the camera device press "Start camera", mount it so it cannot move, then "Scan".
The page can switch between the cameras and zoom the browser offers; "Check framing"
reports how many camera pixels the projection covers and whether it is cut off.
Scans are kept in `scans/<time>/`; segmentation starts automatically (needs the `segment`
group), after which the current effect plays. Anyone on the network can
connect as a camera (and aim, scan or stop); the control link holds a secret token
(stored in `~/.config/apm/`).

Pipeline: `scan` (graycode.py, scan.py) -> `Mapping` file (mapping.py) -> `render` (render.py).
Then `segment` (segment.py, objects via SAM 2) -> `compose` / `play` (effects.py).
Effects: fireworks, sparkle, neon, party (cycles those two), fill, rainbow, ripple, and
christmas, winter, holidays (alternates the two),
Music effects (listen to what the computer plays, via `parec`; check with `apm listen`,
pick another source with `--audio-source`): equalizer (the spectrum runs left to right,
every book is a level meter with a peak cap), pulse (rings leave an object on every beat,
coloured by the harmony) and melody (pitch classes light their own column, at the height of the
melody). Effects take an optional `signals` argument (`audio.Signals`); with none they see silence.
Laser mode (control page, or `apm laser <preset>`): the picture is black with a few thin lines
and points, which show up as beams and sheets of light in smoke. Presets ignore the scan:
dots, comets (points), curtain, fan, sweep, ribbon (sheets), polygons, tunnel (outlines) and
show (cycles all). The beam width slider goes down to a single pixel.
inspect (solid colour per segment, for checking the segmentation) and tour (one
segment at a time; `--speed 0.5` to go slower).
`segment` needs one of the optional dependency groups (PyTorch, ~GBs, plus a model
download on first use); everything else runs without them: `segment-nvidia` (CUDA),
`segment-amd` (ROCm) or `segment-cpu` (any computer, much slower, a few minutes).
Replace `segment-amd` in the commands above with the one for your machine. Switching
groups swaps the installed PyTorch, so stick to one per machine.
Steam Deck: `segment-amd` works, but only with workarounds that `segment.py` sets by
itself on that GPU (`HSA_OVERRIDE_GFX_VERSION=10.3.0`, `HSA_ENABLE_SDMA=0`,
`AMD_SERIALIZE_KERNEL=2`; without them it hangs or crashes).
Scan tips: dark room, fixed camera/projector. Exposure is calibrated against projected
white unless `--exposure` is given. The projector display is picked by resolution
(`--proj-size`); override with `--display N`.
Over SSH, set `XDG_RUNTIME_DIR=/run/user/$(id -u) WAYLAND_DISPLAY=wayland-1`.
