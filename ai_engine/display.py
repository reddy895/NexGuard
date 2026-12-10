"""OpenCV GUI availability detection and Ubuntu headless guidance."""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2


@dataclass(frozen=True)
class DisplayStatus:
    available: bool
    backend: str
    reason: str
    install_hint: str = ""


UBUNTU_GUI_INSTALL_HINT = (
    "No graphical display or OpenCV GUI backend detected.\n"
    "On Ubuntu desktop:\n"
    "  1. Ensure you are running inside a graphical session (DISPLAY or WAYLAND_DISPLAY set).\n"
    "  2. Install required OpenCV GUI libraries if missing:\n"
    "     sudo apt update && sudo apt install -y libgl1 libglib2.0-0 libxcb-xinerama0 libxkbcommon-x11-0 qt5dxcb-plugin\n"
    "  3. Ensure `opencv-python` (not `opencv-python-headless`) is installed.\n"
    "For headless SSH/server testing, run with `--headless`."
)


def detect_opencv_gui_backend() -> str:
    """Inspect OpenCV build information to identify compiled GUI backend."""
    try:
        build_info = cv2.getBuildInformation()
        for line in build_info.splitlines():
            stripped = line.strip()
            if stripped.startswith("GUI:"):
                return stripped.split(":", 1)[1].strip() or "UNKNOWN"
    except Exception:
        pass
    return "UNKNOWN"


def check_gui_available(probe_window: bool = False) -> DisplayStatus:
    """Verify whether an OpenCV surveillance window can be opened safely."""
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    backend = detect_opencv_gui_backend()

    if not has_display:
        return DisplayStatus(
            available=False,
            backend=backend,
            reason="Neither DISPLAY nor WAYLAND_DISPLAY is set in the environment.",
            install_hint=UBUNTU_GUI_INSTALL_HINT,
        )

    if backend.upper() == "NONE":
        return DisplayStatus(
            available=False,
            backend=backend,
            reason="Installed OpenCV package was built without GUI support (headless build).",
            install_hint=UBUNTU_GUI_INSTALL_HINT,
        )

    if probe_window:
        test_name = "__nexguard_gui_probe__"
        try:
            cv2.namedWindow(test_name, cv2.WINDOW_NORMAL)
            cv2.destroyWindow(test_name)
            cv2.waitKey(1)
        except Exception as exc:
            return DisplayStatus(
                available=False,
                backend=backend,
                reason=f"OpenCV failed to create a GUI window: {exc}",
                install_hint=UBUNTU_GUI_INSTALL_HINT,
            )

    return DisplayStatus(
        available=True,
        backend=backend,
        reason="Graphical display and OpenCV GUI backend are ready.",
    )
