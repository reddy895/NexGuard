"""OpenCV GUI availability detection, full-screen management, and aspect-ratio letterboxing."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np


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


def get_screen_resolution(default: tuple[int, int] = (1920, 1080)) -> tuple[int, int]:
    """Detect primary display resolution without leaking GUI handles."""
    if shutil.which("xrandr") and os.environ.get("DISPLAY"):
        try:
            proc = subprocess.run(["xrandr", "--current"], capture_output=True, text=True, timeout=2, check=False)
            m = re.search(r"\*\s+.*?(\d{3,5})x(\d{3,5})", proc.stdout)
            if not m:
                m = re.search(r"current\s+(\d{3,5})\s*x\s*(\d{3,5})", proc.stdout)
            if m:
                w, h = int(m.group(1)), int(m.group(2))
                if w >= 640 and h >= 480:
                    return (w, h)
        except Exception:
            pass
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        try:
            import tkinter as tk

            root = tk.Tk()
            root.withdraw()
            w = int(root.winfo_screenwidth())
            h = int(root.winfo_screenheight())
            root.destroy()
            if w >= 640 and h >= 480:
                return (w, h)
        except Exception:
            pass
    return default


def letterbox_to_viewport(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize frame to fit (target_w, target_h) preserving aspect ratio without distortion."""
    if frame is None or frame.size == 0 or target_w <= 0 or target_h <= 0:
        return frame
    src_h, src_w = frame.shape[:2]
    if src_w == target_w and src_h == target_h:
        return frame

    scale = min(float(target_w) / float(src_w), float(target_h) / float(src_h))
    new_w = max(2, int(round(src_w * scale)))
    new_h = max(2, int(round(src_h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)

    if new_w == target_w and new_h == target_h:
        return resized

    canvas = np.zeros((target_h, target_w, 3), dtype=frame.dtype)
    x_off = (target_w - new_w) // 2
    y_off = (target_h - new_h) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


class WindowController:
    """Manages large maximized OpenCV window, fullscreen toggle [F], and viewport sizing."""

    def __init__(self, window_name: str, start_fullscreen: bool = False) -> None:
        self.base_window_name = window_name
        self.window_name = window_name
        self.screen_w, self.screen_h = get_screen_resolution()
        self.normal_w = max(960, int(self.screen_w * 0.92))
        self.normal_h = max(540, int(self.screen_h * 0.90))
        self.fullscreen = start_fullscreen
        self._opened = False

    def open(self, subtitle: str | None = None) -> None:
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        if subtitle and hasattr(cv2, "setWindowTitle"):
            try:
                cv2.setWindowTitle(self.window_name, f"{self.base_window_name} — {subtitle}")
            except Exception:
                pass
        self._opened = True
        self._apply_mode()

    def ensure_maximized_or_fullscreen(self) -> None:
        """Apply fullscreen if configured or resize smoothly to 92% screen geometry preserving aspect."""
        if not self._opened:
            self.open()
        else:
            self._apply_mode()

    def _apply_mode(self) -> None:
        if not self._opened:
            return
        try:
            if self.fullscreen:
                cv2.resizeWindow(self.window_name, self.screen_w, self.screen_h)
                cv2.moveWindow(self.window_name, 0, 0)
                cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                if shutil.which("wmctrl") and os.environ.get("DISPLAY"):
                    subprocess.Popen(
                        ["wmctrl", "-r", self.window_name, "-b", "add,fullscreen"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
            else:
                if shutil.which("wmctrl") and os.environ.get("DISPLAY"):
                    subprocess.Popen(
                        ["wmctrl", "-r", self.window_name, "-b", "remove,fullscreen"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.window_name, self.normal_w, self.normal_h)
                cv2.moveWindow(self.window_name, 0, 0)
        except Exception:
            pass

    def set_fullscreen(self, enabled: bool) -> bool:
        self.fullscreen = bool(enabled)
        self._apply_mode()
        return self.fullscreen

    def toggle_fullscreen(self) -> bool:
        self.fullscreen = not self.fullscreen
        self._apply_mode()
        return self.fullscreen

    def viewport_size(self) -> tuple[int, int]:
        if self.fullscreen:
            return (self.screen_w, self.screen_h)
        try:
            rect = cv2.getWindowImageRect(self.window_name)
            if rect and rect[2] >= 320 and rect[3] >= 240:
                return (int(rect[2]), int(rect[3]))
        except Exception:
            pass
        return (self.normal_w, self.normal_h)

    def render_frame(self, frame: np.ndarray) -> np.ndarray:
        vw, vh = self.viewport_size()
        return letterbox_to_viewport(frame, vw, vh)

    def close(self) -> None:
        """Close the managed OpenCV window cleanly."""
        if not self._opened:
            return
        try:
            cv2.destroyWindow(self.window_name)
            cv2.waitKey(1)
        except Exception:
            pass
        finally:
            self._opened = False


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
