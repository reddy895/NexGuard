"""Interactive terminal menu and video file selector for NexGuard AI Surveillance."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ai_engine.camera import CameraError, SourceSpec, parse_source, validate_video_file

MENU_BANNER = """===================================
       NEXGUARD AI SURVEILLANCE
===================================

Choose your input source:

[1] Live CCTV / Webcam
[2] Upload Video
"""


@dataclass(frozen=True)
class SelectedInput:
    """User-selected surveillance input specification and playback preferences."""

    spec: SourceSpec
    mode_label: str
    realtime_playback: bool = True


def try_gui_file_picker(title: str = "Select Video File for NexGuard") -> Path | None:
    """Attempt to open a native tkinter file picker if a graphical display is present."""
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return None
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title=title,
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mov *.mkv *.webm *.m4v *.ts"),
                ("All Files", "*.*"),
            ],
        )
        root.destroy()
        if selected:
            return validate_video_file(selected)
        return None
    except Exception:
        return None


def prompt_input_source(
    default_camera_source: str = "0",
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
    picker_fn: Callable[[], Path | None] = try_gui_file_picker,
    enable_gui_picker: bool = True,
) -> SelectedInput:
    """Display the NexGuard input menu and return a validated source selection."""
    print_fn(MENU_BANNER)

    while True:
        choice = input_fn("Enter your choice: ").strip()
        if choice == "1":
            prompt = f"Enter camera index or RTSP URL [{default_camera_source}]: "
            raw = input_fn(prompt).strip() or str(default_camera_source)
            try:
                spec = parse_source(raw)
                return SelectedInput(spec=spec, mode_label="LIVE CCTV / WEBCAM", realtime_playback=False)
            except CameraError as exc:
                print_fn(f"[error] {exc}")
                continue

        if choice == "2":
            selected_path: Path | None = None
            if enable_gui_picker and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
                use_picker = input_fn("Open file picker dialog? [y/N]: ").strip().lower()
                if use_picker in {"y", "yes"}:
                    selected_path = picker_fn()
                    if selected_path is None:
                        print_fn("[info] No file selected from dialog; falling back to terminal path input.")

            while selected_path is None:
                raw_path = input_fn("Enter video file path: ").strip()
                try:
                    selected_path = validate_video_file(raw_path)
                except CameraError as exc:
                    print_fn(f"[error] {exc}")
                    retry = input_fn("Try another path? [Y/n]: ").strip().lower()
                    if retry in {"n", "no"}:
                        break
            if selected_path is not None:
                spec = parse_source(str(selected_path))
                return SelectedInput(spec=spec, mode_label="UPLOADED VIDEO", realtime_playback=True)
            continue

        print_fn("[error] Invalid choice. Please enter 1 or 2.")
