import asyncio, json, logging, os, tempfile
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from supabase import create_client, Client
from src.utils.logger import get_logger

log = get_logger("sync_buffer")

BATCH_SIZE           = 10
FLUSH_INTERVAL_S     = 30
DLQ_MAXLEN           = 500
DLQ_RETRY_INTERVAL_S = 300
CURSOR_FILE          = Path("runtime/last_sync_cursor.json")


class SyncBuffer:
    def __init__(self, supabase_url: str, supabase_key: str, table: str = "worklogs"):
        if supabase_url and supabase_key:
            self._client: Client = create_client(supabase_url, supabase_key)
        else:
            self._client = None
        self._table  = table
        self._buffer: list = []
        self._dlq:    deque = deque(maxlen=DLQ_MAXLEN)
        self._lock   = asyncio.Lock()

    def start(self) -> None:
        if not self._client:
            log.warning("Supabase credentials missing, SyncBuffer disabled.")
            return
        asyncio.ensure_future(self._periodic_flush())
        asyncio.ensure_future(self._periodic_dlq_retry())
        log.info("SyncBuffer started", extra={"extra": {"table": self._table}})

    async def push(self, record: dict) -> None:
        if not self._client:
            return
        async with self._lock:
            record.setdefault("created_at", datetime.now(timezone.utc).isoformat())
            self._buffer.append(record)
            if len(self._buffer) >= BATCH_SIZE:
                await self._flush()

    async def flush_all(self) -> None:
        if not self._client:
            return
        async with self._lock:
            while self._buffer:
                await self._flush()
        log.info("SyncBuffer fully flushed on shutdown")

    async def _periodic_flush(self) -> None:
        while True:
            await asyncio.sleep(FLUSH_INTERVAL_S)
            async with self._lock:
                if self._buffer:
                    await self._flush()

    async def _periodic_dlq_retry(self) -> None:
        while True:
            await asyncio.sleep(DLQ_RETRY_INTERVAL_S)
            if self._dlq:
                batch = [self._dlq.popleft()
                         for _ in range(min(BATCH_SIZE, len(self._dlq)))]
                log.info("DLQ retry attempt",
                         extra={"extra": {"count": len(batch)}})
                async with self._lock:
                    self._buffer.extend(batch)
                    await self._flush()

    async def _flush(self) -> None:
        batch = self._buffer[:]
        self._buffer.clear()
        try:
            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self._client.table(self._table)
                    .upsert(batch, on_conflict="hash")  
                    .execute()
            )
            if hasattr(response, "error") and response.error:
                raise RuntimeError(f"Supabase error: {response.error}")
            self._write_cursor(batch)
            log.info("Batch flushed to Supabase",
                     extra={"extra": {"count": len(batch), "table": self._table}})
        except Exception:
            log.error("Supabase flush failed -- moving to DLQ",
                      exc_info=True,
                      extra={"extra": {"count": len(batch), "dlq_depth": len(self._dlq)}})
            self._dlq.extend(batch)
            self._write_error_signal()

    def _write_cursor(self, batch: list) -> None:
        CURSOR_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "last_synced_at": datetime.now(timezone.utc).isoformat(),
            "last_doc_id":    batch[-1].get("chunk_id"),
        }
        fd, tmp_path = tempfile.mkstemp(dir=CURSOR_FILE.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(payload, f)
            os.replace(tmp_path, CURSOR_FILE)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            log.error("Cursor write failed", exc_info=True)

    def _write_error_signal(self) -> None:
        signal_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dlq_depth": len(self._dlq),
        }
        Path("runtime/sync_error.json").write_text(json.dumps(signal_data, indent=2))

import os
from dotenv import load_dotenv
load_dotenv()
SYNC_BUFFER = SyncBuffer(os.getenv("SUPABASE_URL", ""), os.getenv("SUPABASE_KEY", ""))
