"""Windows Tkinter GUI package for mv_solver (lazy-loads tkinter on `main()`)."""

from __future__ import annotations


def main() -> int:
    from mv_solver.gui.app import main as _app_main

    return _app_main()


__all__ = ["main"]
