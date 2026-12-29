"""Win32 window lookup, DPI awareness, and client-rect helpers."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass

from mv2_solver.models import Rect

IS_WINDOWS = sys.platform == "win32"


class Win32Error(RuntimeError):
    """Raised when a Win32 API operation fails or is invoked off Windows."""


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    class_name: str
    caption: str
    client_rect: Rect


if IS_WINDOWS:
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    SW_RESTORE = 9
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)

    class _POINT(ctypes.Structure):
        _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

    class _RECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG),
            ("top", wintypes.LONG),
            ("right", wintypes.LONG),
            ("bottom", wintypes.LONG),
        ]

    _WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowW.restype = wintypes.HWND
    user32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(_POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL


def _require_windows() -> None:
    if not IS_WINDOWS:
        raise Win32Error("Win32 automation is only available on Windows.")


def enable_dpi_awareness() -> None:
    """Enable Per-Monitor DPI Awareness v2 (with safe fallbacks)."""
    if not IS_WINDOWS:
        return
    try:
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = ctypes.wintypes.BOOL
        if user32.SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2):
            return
    except (AttributeError, OSError):
        pass
    try:
        shcore = ctypes.windll.shcore
        if shcore.SetProcessDpiAwareness(2) == 0:
            return
    except (AttributeError, OSError):
        pass
    try:
        user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        pass


def get_client_rect_screen(hwnd: int) -> Rect:
    """Return the window's client rectangle in virtual-screen coordinates."""
    _require_windows()
    rect = _RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        raise Win32Error(f"GetClientRect failed for hwnd={hwnd:#x}")
    pt = _POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        raise Win32Error(f"ClientToScreen failed for hwnd={hwnd:#x}")
    return Rect(pt.x, pt.y, rect.right - rect.left, rect.bottom - rect.top)


def find_game_window(
    class_name: str = "Engine",
    caption: str = "Minesweeper Variants 2",
) -> WindowInfo:
    """Locate the game window by class name and caption (exact, then prefix match)."""
    _require_windows()
    hwnd = int(user32.FindWindowW(class_name, caption) or 0)
    found_caption = caption

    if not hwnd:
        matches: list[tuple[int, str]] = []
        cls_buf = ctypes.create_unicode_buffer(256)
        txt_buf = ctypes.create_unicode_buffer(512)

        def _enum_cb(h: int, _lp: int) -> bool:
            if not user32.IsWindowVisible(h):
                return True
            user32.GetClassNameW(h, cls_buf, len(cls_buf))
            if cls_buf.value != class_name:
                return True
            user32.GetWindowTextW(h, txt_buf, len(txt_buf))
            if txt_buf.value.startswith(caption):
                matches.append((int(h), txt_buf.value))
                return False
            return True

        user32.EnumWindows(_WNDENUMPROC(_enum_cb), 0)
        if matches:
            hwnd, found_caption = matches[0]

    if not hwnd:
        raise Win32Error(
            f"Could not find game window (class={class_name!r}, caption={caption!r})."
        )

    client_rect = get_client_rect_screen(hwnd)
    return WindowInfo(
        hwnd=hwnd,
        class_name=class_name,
        caption=found_caption,
        client_rect=client_rect,
    )


def bring_to_foreground(hwnd: int) -> None:
    """Restore (if minimized) and bring the game window to the foreground."""
    _require_windows()
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    user32.SetForegroundWindow(hwnd)
