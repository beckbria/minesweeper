"""64-bit-safe SendInput mouse injection with virtual desktop mapping & ESC abort."""

from __future__ import annotations

import ctypes
import time

from mv2_solver.win32.window import IS_WINDOWS, Win32Error, get_client_rect_screen

INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
VK_ESCAPE = 0x1B

if IS_WINDOWS:
    from ctypes import wintypes

    user32 = ctypes.windll.user32

    ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", _MOUSEINPUT),
            ("ki", _KEYBDINPUT),
            ("hi", _HARDWAREINPUT),
        ]

    class _INPUT(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_ = [
            ("type", wintypes.DWORD),
            ("u", _INPUT_UNION),
        ]

    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short

    def _send_mouse(flags: int, abs_x: int = 0, abs_y: int = 0) -> None:
        inp = _INPUT()
        inp.type = INPUT_MOUSE
        inp.mi.dx = abs_x
        inp.mi.dy = abs_y
        inp.mi.mouseData = 0
        inp.mi.dwFlags = flags
        inp.mi.time = 0
        inp.mi.dwExtraInfo = 0
        sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        if sent != 1:
            raise Win32Error("SendInput failed to inject mouse event.")

    def _to_virtual_abs(screen_x: int, screen_y: int) -> tuple[int, int]:
        vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
        vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
        vw = max(1, user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
        vh = max(1, user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
        nx = int(round((screen_x - vx) * 65535.0 / max(1, vw - 1)))
        ny = int(round((screen_y - vy) * 65535.0 / max(1, vh - 1)))
        return max(0, min(65535, nx)), max(0, min(65535, ny))
else:

    def _send_mouse(flags: int, abs_x: int = 0, abs_y: int = 0) -> None:
        raise Win32Error("SendInput is only available on Windows.")

    def _to_virtual_abs(screen_x: int, screen_y: int) -> tuple[int, int]:
        raise Win32Error("SendInput is only available on Windows.")


def click_client(
    hwnd: int,
    client_x: int,
    client_y: int,
    button: str = "left",
    park_pos: tuple[int, int] | None = None,
) -> None:
    """Click client coordinates inside `hwnd` and park cursor away from the board."""
    if not IS_WINDOWS:
        raise Win32Error("click_client is only available on Windows.")
    if button not in ("left", "right"):
        raise ValueError(f"Unsupported button: {button!r}")

    rect = get_client_rect_screen(hwnd)
    sx = rect.x + int(client_x)
    sy = rect.y + int(client_y)
    ax, ay = _to_virtual_abs(sx, sy)

    move_flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
    down_flag = MOUSEEVENTF_LEFTDOWN if button == "left" else MOUSEEVENTF_RIGHTDOWN
    up_flag = MOUSEEVENTF_LEFTUP if button == "left" else MOUSEEVENTF_RIGHTUP

    _send_mouse(move_flags, ax, ay)
    time.sleep(0.060)
    _send_mouse(move_flags | down_flag, ax, ay)
    time.sleep(0.040)
    _send_mouse(move_flags | up_flag, ax, ay)
    time.sleep(0.040)

    # Park cursor in a neutral area so cell hover highlight doesn't affect OCR
    if park_pos is None:
        park_pos = (int(rect.w * 0.50), int(rect.h * 0.12))
    px, py = _to_virtual_abs(rect.x + park_pos[0], rect.y + park_pos[1])
    _send_mouse(move_flags, px, py)


def is_escape_pressed() -> bool:
    """Return True if the ESC key is currently held down (live abort trigger)."""
    if not IS_WINDOWS:
        return False
    return bool(user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000)
