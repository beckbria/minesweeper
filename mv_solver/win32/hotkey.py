"""Pure-ctypes Win32 global abort hotkey listener (safe to import off Windows)."""

from __future__ import annotations

import ctypes
import logging
import threading
from typing import Callable

from mv_solver.win32.window import IS_WINDOWS

logger = logging.getLogger(__name__)

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
PM_NOREMOVE = 0x0000

ERROR_HOTKEY_ALREADY_REGISTERED = 1409

DEFAULT_ABORT_HOTKEY = "Ctrl+Alt+Shift+Q"
DEFAULT_ABORT_MODIFIERS = MOD_CONTROL | MOD_ALT | MOD_SHIFT | MOD_NOREPEAT
DEFAULT_ABORT_VK = 0x51

_MODIFIER_MAP: dict[str, int] = {
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "alt": MOD_ALT,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
    "super": MOD_WIN,
}

_NAMED_VK_MAP: dict[str, int] = {
    "esc": 0x1B,
    "escape": 0x1B,
    "pause": 0x13,
    "break": 0x13,
    "end": 0x23,
    "home": 0x24,
    "delete": 0x2E,
    "del": 0x2E,
    "space": 0x20,
}


def parse_hotkey(spec: str) -> tuple[int, int]:
    """Parse a human-readable hotkey spec like `'Ctrl+Alt+Shift+Q'` into `(modifiers, vk)`.

    Always ORs `MOD_NOREPEAT` into the returned modifier bitmask.
    """
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError(f"Hotkey specification must be a non-empty string, got {spec!r}.")

    parts = [p.strip() for p in spec.split("+")]
    if any(not p for p in parts):
        raise ValueError(f"Invalid hotkey specification {spec!r}: empty token.")

    modifiers = 0
    vk: int | None = None

    for raw_tok in parts:
        tok = raw_tok.lower()
        if tok in _MODIFIER_MAP:
            modifiers |= _MODIFIER_MAP[tok]
            continue

        if vk is not None:
            raise ValueError(
                f"Invalid hotkey specification {spec!r}: multiple non-modifier keys specified."
            )

        if len(tok) == 1 and tok.isascii() and (tok.isalpha() or tok.isdigit()):
            vk = ord(tok.upper())
        elif tok.startswith("f") and tok[1:].isdigit():
            fnum = int(tok[1:])
            if 1 <= fnum <= 24:
                vk = 0x70 + (fnum - 1)
            else:
                raise ValueError(
                    f"Invalid hotkey specification {spec!r}: unsupported function key {raw_tok!r}."
                )
        elif tok in _NAMED_VK_MAP:
            vk = _NAMED_VK_MAP[tok]
        else:
            raise ValueError(f"Invalid hotkey specification {spec!r}: unknown key {raw_tok!r}.")

    if vk is None:
        raise ValueError(
            f"Invalid hotkey specification {spec!r}: must include a non-modifier key."
        )

    return modifiers | MOD_NOREPEAT, vk


if IS_WINDOWS:
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _POINT(ctypes.Structure):
        _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

    class _MSG(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("message", wintypes.UINT),
            ("wParam", wintypes.WPARAM),
            ("lParam", wintypes.LPARAM),
            ("time", wintypes.DWORD),
            ("pt", _POINT),
        ]

    user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    user32.RegisterHotKey.restype = wintypes.BOOL
    user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.UnregisterHotKey.restype = wintypes.BOOL
    user32.PeekMessageW.argtypes = [
        ctypes.POINTER(_MSG),
        wintypes.HWND,
        wintypes.UINT,
        wintypes.UINT,
        wintypes.UINT,
    ]
    user32.PeekMessageW.restype = wintypes.BOOL
    user32.GetMessageW.argtypes = [
        ctypes.POINTER(_MSG),
        wintypes.HWND,
        wintypes.UINT,
        wintypes.UINT,
    ]
    user32.GetMessageW.restype = ctypes.c_int
    user32.PostThreadMessageW.argtypes = [
        wintypes.DWORD,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    user32.PostThreadMessageW.restype = wintypes.BOOL
    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD

    def _get_current_thread_id() -> int:
        return int(kernel32.GetCurrentThreadId())

    def _peek_message_queue() -> None:
        msg = _MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_NOREMOVE)

    def _register_hotkey(hotkey_id: int, modifiers: int, vk: int) -> tuple[bool, int]:
        ctypes.set_last_error(0)
        ok = bool(user32.RegisterHotKey(None, hotkey_id, modifiers, vk))
        err = 0 if ok else int(ctypes.get_last_error())
        return ok, err

    def _unregister_hotkey(hotkey_id: int) -> None:
        user32.UnregisterHotKey(None, hotkey_id)

    def _get_message() -> tuple[int, int, int]:
        msg = _MSG()
        ret = int(user32.GetMessageW(ctypes.byref(msg), None, 0, 0))
        return ret, int(msg.message), int(msg.wParam)

    def _post_thread_quit(thread_id: int) -> bool:
        return bool(user32.PostThreadMessageW(thread_id, WM_QUIT, 0, 0))
else:

    def _get_current_thread_id() -> int:
        return 0

    def _peek_message_queue() -> None:
        return None

    def _register_hotkey(hotkey_id: int, modifiers: int, vk: int) -> tuple[bool, int]:
        return False, 0

    def _unregister_hotkey(hotkey_id: int) -> None:
        return None

    def _get_message() -> tuple[int, int, int]:
        return 0, WM_QUIT, 0

    def _post_thread_quit(thread_id: int) -> bool:
        return False


class GlobalHotkeyListener:
    """Listens for a Win32 global hotkey on a dedicated message-loop daemon thread."""

    def __init__(
        self,
        on_trigger: Callable[[], None] | None = None,
        *,
        modifiers: int = DEFAULT_ABORT_MODIFIERS,
        vk: int = DEFAULT_ABORT_VK,
        label: str = DEFAULT_ABORT_HOTKEY,
        hotkey_id: int = 1,
    ) -> None:
        self._on_trigger = on_trigger
        self._modifiers = modifiers
        self._vk = vk
        self.label = label
        self._hotkey_id = hotkey_id
        self.triggered = threading.Event()
        self.last_error: int = 0
        self._active = False
        self._thread_id: int | None = None
        self._thread: threading.Thread | None = None
        self._ready_event = threading.Event()
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._active

    def is_triggered(self) -> bool:
        return self.triggered.is_set()

    def start(self, timeout: float = 2.0) -> bool:
        """Start the listener thread and wait for hotkey registration.

        Returns `True` if the hotkey is active, `False` off Windows or on failure.
        """
        if not IS_WINDOWS:
            return False

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self._active
            self.last_error = 0
            self._ready_event.clear()
            thread = threading.Thread(
                target=self._run,
                name=f"mv-solver-hotkey-{self._hotkey_id}",
                daemon=True,
            )
            self._thread = thread
            thread.start()

        self._ready_event.wait(timeout)
        return self._active

    def _run(self) -> None:
        self._thread_id = _get_current_thread_id()
        _peek_message_queue()

        ok, err = _register_hotkey(self._hotkey_id, self._modifiers, self._vk)
        if not ok:
            self.last_error = err
            self._active = False
            if err == ERROR_HOTKEY_ALREADY_REGISTERED:
                logger.warning(
                    "Global abort hotkey %s is already registered by another application "
                    "(error %d); ESC abort remains active.",
                    self.label,
                    err,
                )
            else:
                logger.warning(
                    "Failed to register global abort hotkey %s (error %d); "
                    "ESC abort remains active.",
                    self.label,
                    err,
                )
            self._ready_event.set()
            return

        self._active = True
        logger.info("Global abort hotkey active: %s (ESC also aborts).", self.label)
        self._ready_event.set()

        try:
            while True:
                ret, message, wparam = _get_message()
                if ret == 0:
                    break
                if ret == -1:
                    logger.warning(
                        "GetMessageW failed in global abort hotkey listener (%s); stopping listener.",
                        self.label,
                    )
                    break
                if message == WM_HOTKEY and wparam == self._hotkey_id:
                    self.triggered.set()
                    logger.info("Global abort hotkey pressed (%s); aborting.", self.label)
                    if self._on_trigger is not None:
                        try:
                            self._on_trigger()
                        except Exception:
                            logger.exception(
                                "Error in global abort hotkey callback for %s.",
                                self.label,
                            )
        finally:
            _unregister_hotkey(self._hotkey_id)
            self._active = False

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the listener thread and unregister the global hotkey (idempotent)."""
        with self._lock:
            thread = self._thread
            thread_id = self._thread_id
            self._thread = None
            self._thread_id = None

        if thread is not None and thread.is_alive():
            if thread_id is not None:
                _post_thread_quit(thread_id)
            thread.join(timeout=timeout)
        self._active = False

    def __enter__(self) -> GlobalHotkeyListener:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()
