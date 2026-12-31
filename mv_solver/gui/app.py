"""Tkinter / ttk Windows desktop GUI for mv_solver."""

from __future__ import annotations

import logging
import queue
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, font as tkfont, messagebox, ttk

from mv_solver.gui.log_handler import QueueLogHandler
from mv_solver.gui.state import (
    RUN_MODE_LABELS,
    SUCCESS_OUTCOMES,
    GameTarget,
    RunConfig,
    RunMode,
    validate_config,
)
from mv_solver.gui.worker import SolverWorker, WorkerEvent
from mv_solver.win32.hotkey import (
    DEFAULT_ABORT_HOTKEY,
    DEFAULT_ABORT_MODIFIERS,
    DEFAULT_ABORT_VK,
    GlobalHotkeyListener,
)
from mv_solver.win32.window import IS_WINDOWS, enable_dpi_awareness

GUI_LOGGER = logging.getLogger("mv_solver.gui")
MAX_LOG_LINES = 5000
POLL_INTERVAL_MS = 50


class SolverApp:
    """Main Tkinter controller owning widgets, logging pane, worker, and global hotkey."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("14 Minesweeper Variants Solver")
        self.root.geometry("780x640")
        self.root.minsize(640, 480)
        # Do NOT set always-on-top: overlapping the game intercepts SendInput clicks.

        self._event_queue: queue.Queue[WorkerEvent] = queue.Queue()
        self._log_handler = QueueLogHandler()
        self._pkg_logger = logging.getLogger("mv_solver")
        self._pkg_logger.addHandler(self._log_handler)
        self._pkg_logger.setLevel(logging.INFO)

        self._worker = SolverWorker(self._event_queue)
        self._hotkey_listener = GlobalHotkeyListener(
            on_trigger=self._on_global_hotkey,
            modifiers=DEFAULT_ABORT_MODIFIERS,
            vk=DEFAULT_ABORT_VK,
            label=DEFAULT_ABORT_HOTKEY,
        )
        self._ui_state = "IDLE"
        self._options_expanded = False
        self._poll_after_id: str | None = None
        self._closing = False

        # Tk variables
        self._game_var = tk.StringVar(value=GameTarget.AUTO.value)
        self._mode_var = tk.StringVar(value=RunMode.SINGLE.value)
        self._count_var = tk.StringVar(value="5")
        self._target_clears_var = tk.StringVar(value="10")
        self._click_mode_var = tk.StringVar(value="batch")
        self._click_delay_var = tk.StringVar(value="0.15")
        self._dry_run_var = tk.BooleanVar(value=False)
        self._debug_dir_var = tk.StringVar(value="")
        self._verbose_var = tk.BooleanVar(value=False)
        self._status_var = tk.StringVar(value="Status: Idle")
        self._last_run_var = tk.StringVar(value="")
        self._hotkey_status_var = tk.StringVar(value="")

        self._config_widgets: list[ttk.Widget] = []
        self._build_ui()
        self._start_hotkey()
        self._apply_ui_state("IDLE")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_after_id = self.root.after(POLL_INTERVAL_MS, self._poll_queues)

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(4, weight=1)

        pad = {"padx": 10, "pady": 4}

        # 1. Game selector
        game_frame = ttk.LabelFrame(self.root, text="Game", padding=(10, 6))
        game_frame.grid(row=0, column=0, sticky="ew", **pad)
        for col, (label, target) in enumerate(
            (
                ("Auto", GameTarget.AUTO),
                ("1 (Minesweeper Variants)", GameTarget.MV1),
                ("2 (Minesweeper Variants 2)", GameTarget.MV2),
            )
        ):
            rb = ttk.Radiobutton(
                game_frame,
                text=label,
                value=target.value,
                variable=self._game_var,
            )
            rb.grid(row=0, column=col, sticky="w", padx=(0, 18))
            self._config_widgets.append(rb)

        # 2. Mode selector
        mode_frame = ttk.LabelFrame(self.root, text="Mode", padding=(10, 6))
        mode_frame.grid(row=1, column=0, sticky="ew", **pad)

        rb_single = ttk.Radiobutton(
            mode_frame,
            text=RUN_MODE_LABELS[RunMode.SINGLE],
            value=RunMode.SINGLE.value,
            variable=self._mode_var,
            command=self._update_mode_spinboxes,
        )
        rb_single.grid(row=0, column=0, columnspan=3, sticky="w", pady=1)

        rb_n = ttk.Radiobutton(
            mode_frame,
            text=RUN_MODE_LABELS[RunMode.SOLVE_N],
            value=RunMode.SOLVE_N.value,
            variable=self._mode_var,
            command=self._update_mode_spinboxes,
        )
        rb_n.grid(row=1, column=0, sticky="w", pady=1)
        ttk.Label(mode_frame, text="N:").grid(row=1, column=1, sticky="e", padx=(16, 4))
        self._count_spin = ttk.Spinbox(
            mode_frame, from_=1, to=20, width=5, textvariable=self._count_var
        )
        self._count_spin.grid(row=1, column=2, sticky="w")
        ttk.Label(mode_frame, text="(1–20)").grid(row=1, column=3, sticky="w", padx=(6, 0))

        rb_to = ttk.Radiobutton(
            mode_frame,
            text=RUN_MODE_LABELS[RunMode.SOLVE_TO_N],
            value=RunMode.SOLVE_TO_N.value,
            variable=self._mode_var,
            command=self._update_mode_spinboxes,
        )
        rb_to.grid(row=2, column=0, sticky="w", pady=1)
        ttk.Label(mode_frame, text="N:").grid(row=2, column=1, sticky="e", padx=(16, 4))
        self._target_clears_spin = ttk.Spinbox(
            mode_frame, from_=1, to=20, width=5, textvariable=self._target_clears_var
        )
        self._target_clears_spin.grid(row=2, column=2, sticky="w")
        ttk.Label(mode_frame, text="(1–20)").grid(row=2, column=3, sticky="w", padx=(6, 0))

        rb_auto = ttk.Radiobutton(
            mode_frame,
            text=RUN_MODE_LABELS[RunMode.AUTOCOMPLETE],
            value=RunMode.AUTOCOMPLETE.value,
            variable=self._mode_var,
            command=self._update_mode_spinboxes,
        )
        rb_auto.grid(row=3, column=0, columnspan=4, sticky="w", pady=1)

        rb_full = ttk.Radiobutton(
            mode_frame,
            text=RUN_MODE_LABELS[RunMode.FULLAUTO],
            value=RunMode.FULLAUTO.value,
            variable=self._mode_var,
            command=self._update_mode_spinboxes,
        )
        rb_full.grid(row=4, column=0, columnspan=4, sticky="w", pady=1)

        self._config_widgets.extend([rb_single, rb_n, rb_to, rb_auto, rb_full])

        # 3. Collapsible Options section
        opts_container = ttk.Frame(self.root)
        opts_container.grid(row=2, column=0, sticky="ew", **pad)
        opts_container.columnconfigure(0, weight=1)

        self._opts_toggle_btn = ttk.Button(
            opts_container,
            text="▸ Options",
            command=self._toggle_options,
            width=12,
        )
        self._opts_toggle_btn.grid(row=0, column=0, sticky="w")

        self._opts_frame = ttk.LabelFrame(opts_container, text="Solver Options", padding=(10, 6))
        self._opts_frame.columnconfigure(3, weight=1)

        ttk.Label(self._opts_frame, text="Click strategy:").grid(row=0, column=0, sticky="w", padx=(0, 6))
        rb_batch = ttk.Radiobutton(
            self._opts_frame, text="Batch (all provable)", value="batch", variable=self._click_mode_var
        )
        rb_batch.grid(row=0, column=1, sticky="w", padx=(0, 12))
        rb_one = ttk.Radiobutton(
            self._opts_frame, text="Single move", value="single", variable=self._click_mode_var
        )
        rb_one.grid(row=0, column=2, sticky="w")

        ttk.Label(self._opts_frame, text="Click delay (s):").grid(
            row=1, column=0, sticky="w", padx=(0, 6), pady=(6, 0)
        )
        delay_spin = ttk.Spinbox(
            self._opts_frame,
            from_=0.0,
            to=5.0,
            increment=0.05,
            width=7,
            textvariable=self._click_delay_var,
        )
        delay_spin.grid(row=1, column=1, sticky="w", pady=(6, 0))

        dry_run_cb = ttk.Checkbutton(
            self._opts_frame, text="Dry run (no clicks)", variable=self._dry_run_var
        )
        dry_run_cb.grid(row=1, column=2, sticky="w", pady=(6, 0))

        ttk.Label(self._opts_frame, text="Debug dir:").grid(
            row=2, column=0, sticky="w", padx=(0, 6), pady=(6, 0)
        )
        debug_entry = ttk.Entry(self._opts_frame, textvariable=self._debug_dir_var)
        debug_entry.grid(row=2, column=1, columnspan=3, sticky="ew", pady=(6, 0), padx=(0, 6))
        browse_btn = ttk.Button(
            self._opts_frame, text="Browse…", command=self._browse_debug_dir, width=9
        )
        browse_btn.grid(row=2, column=4, sticky="e", pady=(6, 0))

        self._config_widgets.extend([rb_batch, rb_one, delay_spin, dry_run_cb, debug_entry, browse_btn])

        # 4. Action bar (Start / Stop / Hotkey status)
        action_frame = ttk.Frame(self.root, padding=(10, 6))
        action_frame.grid(row=3, column=0, sticky="ew")
        action_frame.columnconfigure(2, weight=1)

        self._start_btn = ttk.Button(
            action_frame, text="Start", command=self._on_start, width=12
        )
        self._start_btn.grid(row=0, column=0, padx=(0, 8))

        self._stop_btn = ttk.Button(
            action_frame, text="Stop", command=self._on_stop, width=12, state="disabled"
        )
        self._stop_btn.grid(row=0, column=1, padx=(0, 16))

        ttk.Label(action_frame, textvariable=self._hotkey_status_var).grid(
            row=0, column=2, sticky="e"
        )

        # 5. Output Log panel
        log_frame = ttk.LabelFrame(self.root, text="Output Log", padding=(6, 4))
        log_frame.grid(row=4, column=0, sticky="nsew", padx=10, pady=(2, 6))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(1, weight=1)

        log_toolbar = ttk.Frame(log_frame)
        log_toolbar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        log_toolbar.columnconfigure(0, weight=1)

        verbose_cb = ttk.Checkbutton(
            log_toolbar,
            text="Verbose (DEBUG)",
            variable=self._verbose_var,
            command=self._on_toggle_verbose,
        )
        verbose_cb.grid(row=0, column=1, padx=(0, 10))
        ttk.Button(log_toolbar, text="Clear", command=self._on_clear_log, width=8).grid(
            row=0, column=2, padx=(0, 6)
        )
        ttk.Button(log_toolbar, text="Save Log…", command=self._on_save_log, width=10).grid(
            row=0, column=3
        )

        log_font = ("Consolas", 9) if IS_WINDOWS else tkfont.nametofont("TkFixedFont")
        self._log_text = tk.Text(
            log_frame,
            wrap="none",
            state="disabled",
            font=log_font,
            height=12,
        )
        self._log_text.grid(row=1, column=0, sticky="nsew")

        v_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self._log_text.yview)
        v_scroll.grid(row=1, column=1, sticky="ns")
        h_scroll = ttk.Scrollbar(log_frame, orient="horizontal", command=self._log_text.xview)
        h_scroll.grid(row=2, column=0, sticky="ew")
        self._log_text.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)

        self._log_text.tag_configure("DEBUG", foreground="#6b7280")
        self._log_text.tag_configure("INFO")
        self._log_text.tag_configure("WARNING", foreground="#b45309")
        self._log_text.tag_configure("ERROR", foreground="#b91c1c")
        self._log_text.tag_configure("CRITICAL", foreground="#991b1b")
        self._log_text.tag_configure("SUCCESS", foreground="#15803d")

        # 6. Status bar
        status_frame = ttk.Frame(self.root, padding=(10, 4))
        status_frame.grid(row=5, column=0, sticky="ew")
        status_frame.columnconfigure(1, weight=1)
        ttk.Label(status_frame, textvariable=self._status_var).grid(row=0, column=0, sticky="w")
        ttk.Label(status_frame, textvariable=self._last_run_var).grid(
            row=0, column=1, sticky="e", padx=(16, 0)
        )

    def _start_hotkey(self) -> None:
        if not IS_WINDOWS:
            self._hotkey_status_var.set(
                f"Stop hotkey: {DEFAULT_ABORT_HOTKEY} (Windows only)"
            )
            return
        ok = self._hotkey_listener.start()
        if ok:
            self._hotkey_status_var.set(
                f"Stop hotkey: {DEFAULT_ABORT_HOTKEY} (active)"
            )
        else:
            self._hotkey_status_var.set(
                f"Stop hotkey: {DEFAULT_ABORT_HOTKEY} (unavailable — ESC still works)"
            )

    def _on_global_hotkey(self) -> None:
        # Runs on the Win32 hotkey daemon thread — never touch Tk widgets here.
        self._worker.request_stop(reason=f"hotkey {DEFAULT_ABORT_HOTKEY} pressed")

    def _toggle_options(self) -> None:
        self._options_expanded = not self._options_expanded
        if self._options_expanded:
            self._opts_toggle_btn.configure(text="▾ Options")
            self._opts_frame.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        else:
            self._opts_toggle_btn.configure(text="▸ Options")
            self._opts_frame.grid_forget()

    def _browse_debug_dir(self) -> None:
        chosen = filedialog.askdirectory(title="Select Debug Screenshots Directory")
        if chosen:
            self._debug_dir_var.set(chosen)

    def _on_toggle_verbose(self) -> None:
        level = logging.DEBUG if self._verbose_var.get() else logging.INFO
        self._pkg_logger.setLevel(level)

    def _on_clear_log(self) -> None:
        self._log_text.configure(state="normal")
        self._log_text.delete("1.0", "end")
        self._log_text.configure(state="disabled")

    def _on_save_log(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save Output Log",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("Log files", "*.log"), ("All files", "*.*")],
        )
        if not path:
            return
        content = self._log_text.get("1.0", "end-1c")
        try:
            Path(path).write_text(content, encoding="utf-8")
            GUI_LOGGER.info("Saved log to %s", path)
        except OSError as exc:
            messagebox.showerror("Save Log Failed", str(exc))

    def _update_mode_spinboxes(self) -> None:
        if self._ui_state != "IDLE":
            self._count_spin.configure(state="disabled")
            self._target_clears_spin.configure(state="disabled")
            return
        mode = RunMode(self._mode_var.get())
        self._count_spin.configure(state="normal" if mode == RunMode.SOLVE_N else "disabled")
        self._target_clears_spin.configure(
            state="normal" if mode == RunMode.SOLVE_TO_N else "disabled"
        )

    def _apply_ui_state(self, state: str) -> None:
        self._ui_state = state
        is_idle = state == "IDLE"
        widget_state = "normal" if is_idle else "disabled"
        for w in self._config_widgets:
            w.configure(state=widget_state)
        self._update_mode_spinboxes()
        self._start_btn.configure(state="normal" if is_idle else "disabled")
        self._stop_btn.configure(state="normal" if state == "RUNNING" else "disabled")

    def _build_config(self) -> RunConfig:
        mode = RunMode(self._mode_var.get())
        game = GameTarget(self._game_var.get())

        count = 5
        if mode == RunMode.SOLVE_N:
            try:
                count = int(self._count_var.get().strip())
            except ValueError as exc:
                raise ValueError("Solve count (N) must be an integer between 1 and 20.") from exc

        target_clears = 10
        if mode == RunMode.SOLVE_TO_N:
            try:
                target_clears = int(self._target_clears_var.get().strip())
            except ValueError as exc:
                raise ValueError("Target clears (N) must be an integer between 1 and 20.") from exc

        try:
            click_delay = float(self._click_delay_var.get().strip())
        except ValueError as exc:
            raise ValueError("Click delay must be a non-negative number.") from exc

        debug_raw = self._debug_dir_var.get().strip()
        config = RunConfig(
            game=game,
            run_mode=mode,
            count=count,
            target_clears=target_clears,
            click_mode=self._click_mode_var.get(),
            click_delay=click_delay,
            dry_run=bool(self._dry_run_var.get()),
            debug_dir=Path(debug_raw) if debug_raw else None,
        )
        validate_config(config)
        return config

    def _on_start(self) -> None:
        if self._worker.is_running:
            return
        try:
            config = self._build_config()
            self._worker.start(config)
        except (ValueError, RuntimeError) as exc:
            messagebox.showerror("Invalid Configuration", str(exc))
            return
        self._apply_ui_state("RUNNING")
        self._status_var.set("Status: Running...")

    def _on_stop(self) -> None:
        if self._worker.request_stop(reason="Stop button clicked"):
            self._apply_ui_state("STOPPING")
            self._status_var.set("Status: Stopping...")

    def _append_log_lines(self, entries: list[tuple[str, str]]) -> None:
        if not entries:
            return
        _, bottom = self._log_text.yview()
        stick_bottom = bottom >= 0.99

        self._log_text.configure(state="normal")
        for text, tag in entries:
            self._log_text.insert("end", text + "\n", tag)
        line_count = int(self._log_text.index("end-1c").split(".")[0])
        if line_count > MAX_LOG_LINES:
            excess = line_count - MAX_LOG_LINES
            self._log_text.delete("1.0", f"{excess + 1}.0")
        self._log_text.configure(state="disabled")

        if stick_bottom:
            self._log_text.see("end")

    def _tag_for_level(self, levelname: str) -> str:
        if levelname in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL", "SUCCESS"):
            return levelname
        return "INFO"

    def _poll_queues(self) -> None:
        if self._closing:
            return

        log_entries = self._log_handler.drain(200)
        if log_entries:
            self._append_log_lines(
                [(e.text, self._tag_for_level(e.levelname)) for e in log_entries]
            )

        while True:
            try:
                ev = self._event_queue.get_nowait()
            except queue.Empty:
                break
            if ev.kind == "STARTED":
                self._apply_ui_state("RUNNING")
                self._status_var.set(f"Status: {ev.summary}")
            elif ev.kind == "STOP_REQUESTED":
                self._apply_ui_state("STOPPING")
                self._status_var.set(f"Status: Stopping ({ev.summary})...")
            elif ev.kind == "FINISHED":
                self._apply_ui_state("IDLE")
                self._status_var.set("Status: Idle")
                self._last_run_var.set(ev.summary)
                if ev.result is not None and ev.result.outcome in SUCCESS_OUTCOMES:
                    self._append_log_lines([(f"--- {ev.summary} ---", "SUCCESS")])
            elif ev.kind == "ERROR":
                self._apply_ui_state("IDLE")
                self._status_var.set("Status: Idle")
                self._last_run_var.set(ev.summary)

        self._poll_after_id = self.root.after(POLL_INTERVAL_MS, self._poll_queues)

    def _on_close(self) -> None:
        self._closing = True
        if self._poll_after_id is not None:
            try:
                self.root.after_cancel(self._poll_after_id)
            except tk.TclError:
                pass
            self._poll_after_id = None
        self._hotkey_listener.stop()
        if self._worker.is_running:
            self._worker.request_stop(reason="window closed")
            self._worker.wait(timeout=2.0)
        self._pkg_logger.removeHandler(self._log_handler)
        self.root.destroy()


def main() -> int:
    """Launch the mv_solver Tkinter GUI."""
    # Enable DPI awareness before creating the first Tk window.
    enable_dpi_awareness()
    root = tk.Tk()
    if IS_WINDOWS:
        style = ttk.Style(root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
    SolverApp(root)
    root.mainloop()
    return 0
