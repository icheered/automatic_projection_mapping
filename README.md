# Automatic projection mapping

> Full project plan, design decisions and status: see [PLAN.md](PLAN.md).

Camera + projector + Gray code structured light = automatic mapping of projector
pixels to what the camera sees, so any camera-space image can be projected onto a scene.

```
uv run apm scan --proj-size 1920x1080 --proj-offset 1920,0   # -> mapping.npz, mapping_reference.png
uv run apm render mapping.npz overlay.png --out projector.png # overlay is in camera space
uv run apm show projector.png --proj-offset 1920,0
uv run pytest
```

Pipeline: `scan` (graycode.py, scan.py) -> `Mapping` file (mapping.py) -> `render` (render.py).
Segmentation / overlay generation (`compose`) is not implemented yet.
Scan tips: dark room, fixed camera/projector, camera exposure locked (`--exposure`).
