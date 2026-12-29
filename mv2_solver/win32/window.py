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


MV1_CAPTION = "Minesweeper Variants"
MV2_CAPTION = "Minesweeper Variants 2"


def _is_mv2_caption(title: str) -> bool:
    return title == MV2_CAPTION or title.startswith(MV2_CAPTION)


def _is_mv1_caption(title: str) -> bool:
    return (title == MV1_CAPTION or title.startswith(MV1_CAPTION)) and not _is_mv2_caption(title)


def _select_game_window(
    candidates: list[tuple[int, str, str]],
    class_name: str = "Engine",
    caption: str | None = None,
    game: int | None = None,
) -> tuple[int, str]:
    """Select a single game window from `(hwnd, class_name, title)` candidates."""
    if game not in (None, 1, 2):
        raise Win32Error(f"Unsupported game version {game!r}; expected 1, 2, or None.")

    same_class = [(hwnd, title) for hwnd, cls, title in candidates if cls == class_name]

    if caption is not None:
        exact = [(h, t) for h, t in same_class if t == caption]
        matches = exact if exact else [(h, t) for h, t in same_class if t.startswith(caption)]
    elif game == 1:
        exact = [(h, t) for h, t in same_class if t == MV1_CAPTION]
        matches = exact if exact else [(h, t) for h, t in same_class if _is_mv1_caption(t)]
    elif game == 2:
        exact = [(h, t) for h, t in same_class if t == MV2_CAPTION]
        matches = exact if exact else [(h, t) for h, t in same_class if _is_mv2_caption(t)]
    else:
        matches = [(h, t) for h, t in same_class if _is_mv1_caption(t) or _is_mv2_caption(t)]

    if not matches:
        if caption is not None:
            desc = f"class={class_name!r}, caption={caption!r}"
        elif game is not None:
            target = MV1_CAPTION if game == 1 else MV2_CAPTION
            desc = f"game={game}, class={class_name!r}, caption={target!r}"
        else:
            desc = f"class={class_name!r}, caption={MV1_CAPTION!r} or {MV2_CAPTION!r}"
        raise Win32Error(f"Could not find game window ({desc}).")

    if len(matches) > 1:
        titles = [t for _, t in matches]
        if caption is None and game is None:
            raise Win32Error(
                f"Multiple Minesweeper Variants windows found: {titles!r}. "
                "Specify --game 1 or --game 2 (or --caption) to choose one."
            )
        raise Win32Error(
            f"Multiple matching game windows found: {titles!r}. "
            "Close extra windows or specify an exact --caption."
        )

    return matches[0]


def find_game_window(
    class_name: str = "Engine",
    caption: str | None = None,
    game: int | None = None,
) -> WindowInfo:
    """Locate the game window by class name and caption or game version (1 or 2).

    When neither `caption` nor `game` is provided, automatically finds a single
    window matching either MV1 (`"Minesweeper Variants"`) or MV2
    (`"Minesweeper Variants 2"`), raising `Win32Error` if multiple are found.
    """
    _require_windows()
    candidates: list[tuple[int, str, str]] = []
    cls_buf = ctypes.create_unicode_buffer(256)
    txt_buf = ctypes.create_unicode_buffer(512)

    def _enum_cb(h: int, _lp: int) -> bool:
        if not user32.IsWindowVisible(h):
            return True
        user32.GetClassNameW(h, cls_buf, len(cls_buf))
        if cls_buf.value != class_name:
            return True
        user32.GetWindowTextW(h, txt_buf, len(txt_buf))
        candidates.append((int(h), cls_buf.value, txt_buf.value))
        return True

    user32.EnumWindows(_WNDENUMPROC(_enum_cb), 0)
    hwnd, found_caption = _select_game_window(
        candidates,
        class_name=class_name,
        caption=caption,
        game=game,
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
