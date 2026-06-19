import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from src.utils.logger import get_logger

log = get_logger("debounce")

INTAKE_QUEUE: asyncio.Queue = asyncio.Queue(maxsize=200)

@dataclass
class FileEvent:
    path: Path
    mtime: float
    event_type: str

class AsyncDebouncer:
    def __init__(self, loop: asyncio.AbstractEventLoop, delay: float = 15.0):
        self._loop    = loop
        self._delay   = delay
        self._pending: dict[str, asyncio.Task] = {}
        self._seen_mtime: dict[str, float] = {}

    def schedule(self, path: str, event_type: str) -> None:
        self._loop.call_soon_threadsafe(self._schedule_async, path, event_type)

    def _schedule_async(self, path: str, event_type: str) -> None:
        p = Path(path)
        if p.suffix != ".jsonl":
            return

        mtime = p.stat().st_mtime if p.exists() else 0.0
        if mtime <= self._seen_mtime.get(path, 0.0):
            return 

        if path in self._pending:
            self._pending[path].cancel()
            log.debug("Debounce reset", extra={"extra": {"path": p.name}})

        self._seen_mtime[path] = mtime
        self._pending[path] = asyncio.ensure_future(
            self._delayed_enqueue(path, mtime, event_type)
        )

    async def _delayed_enqueue(self, path: str, mtime: float, event_type: str) -> None:
        try:
            await asyncio.sleep(self._delay)
            event = FileEvent(path=Path(path), mtime=mtime, event_type=event_type)
            try:
                INTAKE_QUEUE.put_nowait(event)
                log.info("Event enqueued after debounce",
                         extra={"extra": {"path": Path(path).name, "queue_size": INTAKE_QUEUE.qsize()}})
            except asyncio.QueueFull:
                log.warning("Intake queue full -- event dropped",
                            extra={"extra": {"path": Path(path).name}})
        except asyncio.CancelledError:
            pass  
        finally:
            self._pending.pop(path, None)

from watchdog.events import FileSystemEventHandler

class WatchdogHandler(FileSystemEventHandler):
    def __init__(self, debouncer: AsyncDebouncer):
        super().__init__()
        self._deb = debouncer

    def on_modified(self, event):
        if not event.is_directory:
            self._deb.schedule(event.src_path, "modified")

    def on_created(self, event):
        if not event.is_directory:
            self._deb.schedule(event.src_path, "created")
