"""Thread-safe queue-backed logging handler for streaming solver logs into the GUI."""

from __future__ import annotations

import logging
import queue
from dataclasses import dataclass


@dataclass(frozen=True)
class LogEntry:
    levelno: int
    levelname: str
    text: str


class QueueLogHandler(logging.Handler):
    """Captures `logging.LogRecord`s into a bounded queue without blocking worker threads."""

    def __init__(self, maxsize: int = 4096) -> None:
        super().__init__()
        self.queue: queue.Queue[LogEntry] = queue.Queue(maxsize=maxsize)
        self.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s %(levelname)-7s %(message)s",
                datefmt="%H:%M:%S",
            )
        )

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = self.format(record)
            entry = LogEntry(
                levelno=record.levelno,
                levelname=record.levelname,
                text=text,
            )
            try:
                self.queue.put_nowait(entry)
            except queue.Full:
                # Drop oldest entry to keep newest output without blocking the solver thread.
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.queue.put_nowait(entry)
                except queue.Full:
                    pass
        except Exception:
            self.handleError(record)

    def drain(self, max_items: int = 200) -> list[LogEntry]:
        """Drain up to `max_items` queued log entries without blocking."""
        items: list[LogEntry] = []
        for _ in range(max_items):
            try:
                items.append(self.queue.get_nowait())
            except queue.Empty:
                break
        return items
