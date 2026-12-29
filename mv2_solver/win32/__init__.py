"""Pure-ctypes Win32 automation layer (safe to import on non-Windows platforms)."""

from mv2_solver.win32.capture import capture_client_area
from mv2_solver.win32.input_driver import click_client, is_escape_pressed
from mv2_solver.win32.window import (
    WindowInfo,
    Win32Error,
    bring_to_foreground,
    enable_dpi_awareness,
    find_game_window,
    get_client_rect_screen,
)

__all__ = [
    "Win32Error",
    "WindowInfo",
    "bring_to_foreground",
    "capture_client_area",
    "click_client",
    "enable_dpi_awareness",
    "find_game_window",
    "get_client_rect_screen",
    "is_escape_pressed",
]
