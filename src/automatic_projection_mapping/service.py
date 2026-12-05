"""`apm serve` as a systemd user service, tied to the desktop session (it needs
the session's display variables to open the projector window)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

NAME = "apm.service"
UNIT = Path.home() / ".config" / "systemd" / "user" / NAME


def unit_text(workdir: Path, python: str = sys.executable) -> str:
    return f"""[Unit]
Description=Automatic projection mapping server
After=graphical-session.target
PartOf=graphical-session.target

[Service]
WorkingDirectory={workdir}
ExecStart="{python}" -m automatic_projection_mapping serve --dir "{workdir}"
Environment=PYTHONUNBUFFERED=1
Restart=on-failure
RestartSec=5

[Install]
WantedBy=graphical-session.target
"""


def _systemctl(*args: str, check: bool = True) -> None:
    subprocess.run(["systemctl", "--user", *args], check=check)


def run(action: str, workdir: Path) -> None:
    if action == "install":
        UNIT.parent.mkdir(parents=True, exist_ok=True)
        UNIT.write_text(unit_text(workdir))
        _systemctl("daemon-reload")
        _systemctl("enable", NAME)
        _systemctl("restart", NAME)
        print(f"installed and started ({UNIT}); starts with your desktop session")
        print(f"log: journalctl --user -u {NAME} -f      pairing link: apm link")
    elif action == "uninstall":
        _systemctl("disable", "--now", NAME, check=False)
        UNIT.unlink(missing_ok=True)
        _systemctl("daemon-reload")
        print("removed")
    else:
        _systemctl("status", "--no-pager", NAME, check=False)
