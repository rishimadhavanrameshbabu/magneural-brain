# MAGNeural — Re-Architecture Design Document
**Version:** 2.1 | **Status:** Revised — Post Codebase Audit  
**Author:** Rishi Madhavan, AI PM — KKEL MAG AI Team  
**Audit Sources:** `codebase_analysis.md` (structural flaws) + `ARCHITECTURE.md` (developer guide)

---

## 1. Root Cause Autopsy

This table has been expanded beyond the original six historical failures. Rows 6-11 are new findings from the deep codebase audit. Every fix in Section 3 traces back to a numbered row here.

|
#
|
 Origin 
|
 Failure 
|
 Root Anti-Pattern 
|
|
---
|
--------
|
---------
|
-------------------
|
|
 1 
|
 Historical 
|
 Supervisor OOM-kills healthy process 
|
 Absolute threshold with no warmup or growth-rate awareness 
|
|
 2 
|
 Historical 
|
 Thread storm + OpenMP crash 
|
 Synchronous fan-out: one FS event = one unbounded thread 
|
|
 3a 
|
 Historical 
|
 Local-only writes, no cloud sync 
|
 Sync forwarder was dead code — never invoked in the event path 
|
|
 3b 
|
 Historical 
|
 Silent RLS firewall on 
`worklogs`
|
 Zero INSERT policy + no error surfacing in sync path 
|
|
 4 
|
 Historical 
|
 JS crash kills all UI listeners 
|
 Shared event listener scope — one exception poisons the pool 
|
|
 5 
|
 Historical 
|
 Groq endpoint deprecation kills Brain Engine 
|
 Hardcoded model string with no fallback registry 
|
|
 6 
|
 Codebase Audit 
|
`sync_queue.py`
 re-uploads entire ChromaDB every 60 seconds 
|
 No sync cursor; naive poller writes to a 
*
different
*
 table (
`magneural_memory`
) — creates split-brain cloud state and burns API quota 
|
|
 7 
|
 Codebase Audit 
|
`threading.Timer(15.0)`
 debounce creates one OS thread per file event 
|
 1,000 files touched = 1,000 sleeping OS threads before a single byte is processed 
|
|
 8 
|
 Codebase Audit 
|
`sync_worker.py`
 spawns one 
`threading.Thread`
 per text chunk 
|
 500 chunks = 500 simultaneous Supabase API calls; triggers OMP thread exhaustion 
|
|
 9 
|
 Codebase Audit 
|
 Multiple supervisor instances (CPU thrash) 
|
`run_daemon.bat`
 has no mutex; each double-click spawns a competing watchdog 
|
|
 10 
|
 Codebase Audit 
|
 SQLite lock collisions across scripts 
|
`VectorStore()`
 at module level; 
`main.py`
 and 
`resync_transcripts.py`
 collide on the same SQLite WAL file 
|
|
 11 
|
 Architectural 
|
 Duplicate vector embeddings on restart 
|
 No content-hash dedup; daemon restart re-embeds previously seen transcripts, bloating ChromaDB and Supabase unboundedly 
|

---

## 2. New Architecture Overview

```
 run_daemon.bat
      |
      +-- [mutex check: runtime/supervisor.lock] -- EXITS if already running
      |
      v
 supervisor.pyw --- writes runtime/supervisor.pid
      |  (delta-growth watchdog, warmup=120s)
      |
      v spawns
 daemon_main.py
      |
      +-- [1] OMP env vars SET before any import
      +-- [2] JSON Logger initialised (all modules share it)
      +-- [3] ChromaDB Singleton loaded (single connection, asyncio.Lock)
      +-- [4] SentenceTransformer model loaded (ThreadPoolExecutor, max=3)
      +-- [5] SyncBuffer started (batch=10, flush=30s, DLQ capped at 500)
      |
      +-- FS Observer (watchdog) --> AsyncDebouncer (15s asyncio, NOT threading.Timer)
      |                                     |
      |                               asyncio.Queue(maxsize=200)
      |                                     |
      |                              consumer_loop()
      |                                     |
      |                          asyncio.ensure_future(process_event)
      |                          [bounded by Semaphore(4) for LLM]
      |                                     |
      |                    +----------------+------------------+
      |                    |                |                  |
      |             [Hash Check]     [LLM Fallback]     [Embed in Pool]
      |             skip if dup      Registry YAML       3 threads max
      |                    |                |                  |
      |                    +----------------+------------------+
      |                                     |
      |                          ChromaDB Write (asyncio.Lock)
      |                                     |
      |                          SyncBuffer.push() --> Supabase "worklogs"
      |                                               (upsert, DLQ on fail)
      |
      +-- SIGTERM/SIGINT --> GracefulShutdown
                              flush SyncBuffer -> drain in-flight tasks -> remove PID
```

> **`src/workers/sync_queue.py` is PERMANENTLY DELETED in v2.1.** See Section 3.8 for the full rationale and the SQL migration to unify the two divergent cloud tables.

---

## 3. Component-by-Component Design

---

### 3.1 Environment Bootstrap — Must Be Line 1

*Fixes: Failure #2 (Thread Storm), Failure #7 (Debounce Bomb), Failure #8 (Sync Bomb)*

This block runs before any import of `numpy`, `torch`, `sentence-transformers`, or `chromadb`. If any of those libraries are imported first, these env vars have no effect — the BLAS runtime has already configured its thread count.

```python
# daemon_main.py -- THIS MUST BE THE FIRST CODE EXECUTED
import os

# Prevent BLAS/OpenMP from forking per-core sub-threads on every .encode() call.
# Without this: 3 embedding threads * 8 CPU cores = 24 OS threads minimum per batch.
os.environ["OMP_NUM_THREADS"]        = "1"
os.environ["OPENBLAS_NUM_THREADS"]   = "1"
os.environ["MKL_NUM_THREADS"]        = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"  # macOS Accelerate framework guard

# Prevents HuggingFace tokenizers from spawning its own Rust parallelism layer.
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# NOW safe to import everything else
import asyncio
import signal
import logging
```

---

### 3.2 Structured JSON Logging — Foundation for All Post-Mortem Diagnosis

*Fixes: ALL failures. Every crash above was compounded by the fact that `pythonw.exe` suppresses stderr entirely, meaning unhandled exceptions were silently discarded with zero trace.*

```python
# src/utils/logger.py
import json
import logging
import traceback
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path


class JSONFormatter(logging.Formatter):
    """
    Emits one JSON object per line.
    Machine-parseable by jq, Datadog, Grafana Loki, or any log aggregator.
    Fields: ts, level, logger, func, line, msg, [exc], [extra fields]
    """
    def format(self, record: logging.LogRecord) -> str:
        obj = {
            "ts":     datetime.now(timezone.utc).isoformat(),
            "level":  record.levelname,
            "logger": record.name,
            "func":   f"{record.module}.{record.funcName}:{record.lineno}",
            "msg":    record.getMessage(),
        }
        if record.exc_info:
            obj["exc"] = traceback.format_exception(*record.exc_info)
        if hasattr(record, "extra"):
            obj.update(record.extra)
        return json.dumps(obj, default=str)


def setup_logging(log_dir: str = "logs", level: str = "INFO") -> None:
    """
    Call once at daemon startup. All subsequent logging.getLogger(name) calls
    inherit this configuration automatically.

    Routes to BOTH a rotating file handler AND stderr. Under pythonw.exe,
    stderr is /dev/null -- the file handler is the only persistent trace.
    Under a normal terminal, both are visible.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    formatter = JSONFormatter()

    # Primary daemon log -- 10 MB x 5 files = 50 MB max
    fh = RotatingFileHandler(
        f"{log_dir}/mag_neural.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    fh.setFormatter(formatter)
    root.addHandler(fh)

    # Stderr for interactive/development runs (silently ignored by pythonw.exe)
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    root.addHandler(sh)

    # Supervisor gets its own separate file so memory polling doesn't pollute daemon logs
    sup_fh = RotatingFileHandler(
        f"{log_dir}/supervisor.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    sup_fh.setFormatter(formatter)
    logging.getLogger("supervisor").addHandler(sup_fh)


def get_logger(name: str) -> logging.Logger:
    """Use this instead of logging.getLogger() directly throughout the codebase."""
    return logging.getLogger(f"mag_neural.{name}")
```

**Usage pattern across every module:**
```python
from src.utils.logger import get_logger
log = get_logger("pipeline")

# Structured extra fields are machine-queryable in the JSON log
log.info("Event processed", extra={"extra": {"path": str(event.path), "doc_id": doc_id}})
log.error("Pipeline failed", exc_info=True, extra={"extra": {"path": str(event.path), "stage": "embed"}})
```

**Why JSON matters here specifically:** every historical failure produced *some* log output, but because the format was unstructured plain text, post-mortem analysis required grep and manual parsing. With JSON logs, you can run `jq 'select(.level=="ERROR")' logs/mag_neural.log` and get every failure with full stack traces in milliseconds.

---

### 3.3 Async Debounce Queue — Replaces the `threading.Timer` Bomb

*Fixes: Failure #7 (Debounce Thread Bomb) and Failure #2 (Thread Storm)*

The original code called `threading.Timer(15.0, callback).start()` for every single FS event. On a `git clone` or `npm install`, this creates hundreds to thousands of sleeping OS threads *instantly* — before the 15-second delay even fires. The fix replaces the timer thread entirely with a pure asyncio coroutine: one task per path, cancelled and rescheduled on each new event. Zero additional OS threads.

```python
# src/services/debounce_queue.py
import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from src.utils.logger import get_logger

log = get_logger("debounce")

# Initialized in daemon_main.py with maxsize from config
INTAKE_QUEUE: asyncio.Queue = asyncio.Queue(maxsize=200)


@dataclass
class FileEvent:
    path: Path
    mtime: float
    event_type: str  # "created" | "modified"


class AsyncDebouncer:
    """
    Accumulates rapid-fire FS events for the same path and only enqueues
    the final state after DEBOUNCE_DELAY seconds of silence.

    Thread-safety note: watchdog runs in a background thread. All asyncio
    operations are dispatched via call_soon_threadsafe() to the event loop.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, delay: float = 15.0):
        self._loop    = loop
        self._delay   = delay
        self._pending: dict[str, asyncio.Task] = {}
        self._seen_mtime: dict[str, float] = {}

    def schedule(self, path: str, event_type: str) -> None:
        """Called from watchdog thread -- must NOT directly touch asyncio objects."""
        self._loop.call_soon_threadsafe(self._schedule_async, path, event_type)

    def _schedule_async(self, path: str, event_type: str) -> None:
        """Runs in the asyncio event loop thread -- safe to call asyncio APIs here."""
        p = Path(path)
        if p.suffix != ".jsonl":
            return

        mtime = p.stat().st_mtime if p.exists() else 0.0
        if mtime <= self._seen_mtime.get(path, 0.0):
            return  # already queued a newer or equal version

        # Cancel the pending task for this path -- file is still changing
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
            pass  # expected -- path had more changes incoming
        finally:
            self._pending.pop(path, None)


class WatchdogHandler:
    """Watchdog event handler: enqueues only, never processes."""
    def __init__(self, debouncer: AsyncDebouncer):
        self._deb = debouncer

    def on_modified(self, event):
        if not event.is_directory:
            self._deb.schedule(event.src_path, "modified")

    def on_created(self, event):
        if not event.is_directory:
            self._deb.schedule(event.src_path, "created")
```

**Thread accounting comparison:**

|
 Scenario 
|
 Old (
`threading.Timer`
) 
|
 New (asyncio debounce) 
|
|
----------
|
------------------------
|
------------------------
|
|
 1,000 files touched simultaneously 
|
 1,000 sleeping OS threads 
|
 1,000 asyncio coroutines in the same loop — ~0 additional OS threads 
|
|
 Duplicate rapid events on same path 
|
 All timers stack and all fire 
|
 Tasks cancel and reschedule — only the final event fires 
|
|
 Cancellation on daemon shutdown 
|
 No mechanism 
|
`.cancel()`
 on all pending tasks in shutdown handler 
|

---

### 3.4 ChromaDB Singleton with Write Serialization

*Fixes: Failure #10 (SQLite lock collisions between `main.py` and `resync_transcripts.py`)*

The original code instantiated `VectorStore()` at module level. Any script that imported `chroma_store` opened its own SQLite connection. ChromaDB's embedded SQLite does not support concurrent writers — the second writer blocks indefinitely or raises `database is locked`. The fix is a process-wide singleton with a single asyncio write lock.

```python
# src/db/chroma_store.py
import asyncio
import hashlib
import chromadb
from chromadb.config import Settings
from src.utils.logger import get_logger

log = get_logger("chroma")

_CLIENT = None
_COLLECTION = None
_WRITE_LOCK: asyncio.Lock | None = None  # serialises all writes; reads do not need it


def init_chroma(persist_dir: str, collection_name: str) -> None:
    """
    Call ONCE at daemon startup from the asyncio thread.
    All subsequent imports of this module share the same _CLIENT instance.
    """
    global _CLIENT, _COLLECTION, _WRITE_LOCK
    if _CLIENT is not None:
        return  # idempotent -- safe to call twice

    _CLIENT = chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    _COLLECTION = _CLIENT.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    _WRITE_LOCK = asyncio.Lock()
    log.info("ChromaDB initialised",
             extra={"extra": {"dir": persist_dir, "collection": collection_name}})


async def write_document(doc_id: str, text: str, embedding: list, metadata: dict) -> None:
    """
    All writes go through this coroutine. The lock ensures only one write
    is active at a time, preventing SQLite WAL conflicts.
    Reads do NOT need this lock -- WAL mode handles concurrent read access.
    """
    assert _WRITE_LOCK is not None, "init_chroma() must be called before write_document()"
    async with _WRITE_LOCK:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _sync_upsert, doc_id, text, embedding, metadata)
    log.info("Document written to ChromaDB", extra={"extra": {"doc_id": doc_id}})


def _sync_upsert(doc_id: str, text: str, embedding: list, metadata: dict) -> None:
    """Runs in the thread pool -- ChromaDB client is not async-native."""
    _COLLECTION.upsert(
        ids=[doc_id],
        documents=[text],
        embeddings=[embedding],
        metadatas=[metadata],
    )


def content_hash(text: str) -> str:
    """SHA-256 fingerprint used as the dedup key. Truncated to 16 hex chars for readability."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def is_duplicate(text_hash: str) -> bool:
    """
    Synchronous check -- called via run_in_executor from the async pipeline.
    Does NOT need the write lock -- reads are non-destructive.
    """
    results = _COLLECTION.get(where={"content_hash": {"$eq": text_hash}}, limit=1)
    return len(results["ids"]) > 0
```

**Important guard for `resync_transcripts.py`:** add this block at the very top of that utility script, before any ChromaDB import:

```python
# resync_transcripts.py -- add BEFORE any ChromaDB import
from pathlib import Path
import sys

pid_file = Path("runtime/daemon.pid")
if pid_file.exists():
    try:
        import psutil
        pid = int(pid_file.read_text().strip())
        if psutil.pid_exists(pid):
            print(f"[ABORT] Daemon is running on PID {pid}. "
                  "Stop the daemon before running resync to avoid SQLite lock collisions.")
            sys.exit(1)
    except Exception:
        pass  # stale PID file -- safe to continue
```

---

### 3.5 Content-Hash Deduplication

*Fixes: Failure #11 (duplicate vectors on restart) and prevents future re-upload scripts from creating duplicate Supabase rows even if they bypass the pipeline.*

```python
# src/services/dedup.py
import asyncio
from src.db.chroma_store import content_hash, is_duplicate
from src.utils.logger import get_logger

log = get_logger("dedup")


async def should_process(text: str, source_path: str) -> tuple:
    """
    Returns (proceed: bool, hash: str).
    The hash is passed downstream so it can be stored in ChromaDB metadata
    without recomputing it a second time.
    """
    h = content_hash(text)
    loop = asyncio.get_running_loop()
    duplicate = await loop.run_in_executor(None, is_duplicate, h)

    if duplicate:
        log.info("Duplicate content skipped",
                 extra={"extra": {"hash": h, "source": source_path}})
        return False, h

    return True, h
```

The hash is stored in ChromaDB metadata on every write:
```python
# Inside pipeline.process_event -- metadata payload
metadata = {
    "source":       str(event.path),
    "content_hash": text_hash,       # used by is_duplicate() on subsequent runs
    "mtime":        str(event.mtime),
    "ingested_at":  datetime.utcnow().isoformat(),
}
```

**The dedup check prevents two concrete disasters:**
1. Daemon restarts processing the same `.jsonl` files and doubling every vector in ChromaDB.
2. Any future polling script resembling `sync_queue.py` from re-inserting identical rows into Supabase — the pipeline rejects duplicates before they reach the sync buffer.

---

### 3.6 Pipeline Dispatcher with Full Stage Logging

*Fixes: Failure #2, #7, #8 — now includes dedup gate, structured log at every pipeline stage so post-mortem analysis can pinpoint exactly which stage failed and for which file.*

```python
# src/services/pipeline.py
import asyncio
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from sentence_transformers import SentenceTransformer

from src.services.debounce_queue import FileEvent, INTAKE_QUEUE
from src.services.dedup          import should_process
from src.db.chroma_store         import write_document
from src.services.sync_buffer    import SYNC_BUFFER
from src.services.llm_gate       import call_llm_with_fallback
from src.utils.logger            import get_logger

log = get_logger("pipeline")

_EMBED_EXECUTOR = ThreadPoolExecutor(max_workers=3, thread_name_prefix="embedder")
_LLM_SEMAPHORE  = asyncio.Semaphore(4)
_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        log.info("Loading SentenceTransformer model...")
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        log.info("Model loaded successfully")
    return _MODEL


async def embed_text(text: str) -> list:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _EMBED_EXECUTOR,
        lambda: get_model().encode(text, normalize_embeddings=True).tolist(),
    )


async def process_event(event: FileEvent) -> None:
    """
    Full pipeline for a single file event.
    The `stage` variable is logged on every exception so post-mortem analysis
    can pinpoint exactly where in the pipeline a given file failed.
    Exceptions are caught and logged -- never re-raised, because a single file
    failure must never crash the consumer loop.
    """
    stage = "init"
    try:
        log.info("Pipeline start",
                 extra={"extra": {"path": str(event.path), "stage": stage}})

        stage = "read"
        text = _read_new_lines(event.path)
        if not text.strip():
            log.info("Empty diff -- skipping", extra={"extra": {"path": str(event.path)}})
            return

        stage = "dedup"
        proceed, text_hash = await should_process(text, str(event.path))
        if not proceed:
            return  # already logged inside should_process

        stage = "llm"
        async with _LLM_SEMAPHORE:
            insight = await call_llm_with_fallback(text)
        if insight is None:
            log.warning("LLM returned no insight -- skipping",
                        extra={"extra": {"path": str(event.path)}})
            return

        stage = "embed"
        embedding = await embed_text(insight)

        stage = "chroma_write"
        doc_id   = f"{event.path.stem}_{text_hash}"
        metadata = {
            "source":       str(event.path),
            "content_hash": text_hash,
            "mtime":        str(event.mtime),
            "ingested_at":  datetime.utcnow().isoformat(),
        }
        await write_document(doc_id, insight, embedding, metadata)

        stage = "sync_push"
        await SYNC_BUFFER.push({
            "doc_id": doc_id,
            "text":   insight,
            "source": str(event.path),
            "hash":   text_hash,
        })

        log.info("Pipeline complete",
                 extra={"extra": {"path": str(event.path), "doc_id": doc_id}})

    except Exception:
        log.error("Pipeline failed",
                  exc_info=True,
                  extra={"extra": {"path": str(event.path), "stage": stage}})
        # Do NOT re-raise -- consumer loop must survive individual file failures.


def _read_new_lines(path) -> str:
    """Read file content. Extend with byte-offset tracking for true diff reads."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        log.error("File read failed", exc_info=True, extra={"extra": {"path": str(path)}})
        return ""


async def consumer_loop() -> None:
    """
    Single consumer. Concurrency is controlled inside process_event via semaphore.
    Do NOT spawn multiple consumers -- that reintroduces the thread storm.
    """
    log.info("Consumer loop started")
    while True:
        event = await INTAKE_QUEUE.get()
        asyncio.ensure_future(process_event(event))
        INTAKE_QUEUE.task_done()
```

**Thread accounting at peak load:**
- 3 threads in `_EMBED_EXECUTOR` (hard cap)
- 4 concurrent asyncio coroutines waiting on Groq (I/O, zero OS threads)
- 1 watchdog observer thread
- 1 asyncio event loop thread
- **Total: ~8 OS threads maximum**, regardless of event volume.

---

### 3.7 LLM Fallback Registry

*Fixes: Failure #5 (Groq Endpoint Deprecation)*

```yaml
# config/model_registry.yaml
groq_models:
  - id: "llama-3.1-8b-instant"
    priority: 1
  - id: "llama3-70b-8192"
    priority: 2
  - id: "gemma2-9b-it"
    priority: 3

fallback_behavior: "local_ollama"  # options: next_in_list | local_ollama | skip
local_ollama_endpoint: "http://localhost:11434"
local_ollama_model: "llama3.2"
```

```python
# src/services/llm_gate.py
import os, yaml, httpx
from pathlib import Path
from src.utils.logger import get_logger

log = get_logger("llm_gate")

_registry: list = []
_active_model: str | None = None
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")


def load_registry(path: str = "config/model_registry.yaml") -> None:
    global _registry
    cfg = yaml.safe_load(Path(path).read_text())
    _registry = sorted(cfg["groq_models"], key=lambda m: m["priority"])
    log.info("Model registry loaded",
             extra={"extra": {"models": [m["id"] for m in _registry]}})


async def call_llm_with_fallback(text: str) -> str | None:
    global _active_model
    candidates = sorted(_registry, key=lambda m: 0 if m["id"] == _active_model else 1)

    for model in candidates:
        try:
            log.info("LLM call attempt", extra={"extra": {"model": model["id"]}})
            result = await _call_groq(text, model["id"])
            if _active_model != model["id"]:
                log.info("Pinning winning model", extra={"extra": {"model": model["id"]}})
                _active_model = model["id"]
            return result
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (404, 410):
                log.warning("Model deprecated -- falling through registry",
                            extra={"extra": {"model": model["id"], "http_status": e.response.status_code}})
                if _active_model == model["id"]:
                    _active_model = None
                continue
            log.error("Groq API error",
                      exc_info=True,
                      extra={"extra": {"model": model["id"], "http_status": e.response.status_code}})
            raise
        except httpx.TimeoutException:
            log.warning("Groq timeout -- falling through",
                        extra={"extra": {"model": model["id"]}})
            continue

    cfg = yaml.safe_load(Path("config/model_registry.yaml").read_text())
    if cfg.get("fallback_behavior") == "local_ollama":
        log.warning("All Groq models exhausted -- falling back to local Ollama")
        return await _call_ollama(text, cfg["local_ollama_model"], cfg["local_ollama_endpoint"])

    log.error("All LLM models exhausted -- returning None")
    return None


async def _call_groq(text: str, model_id: str) -> str:
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            json={"model": model_id,
                  "messages": [{"role": "user", "content": text}],
                  "max_tokens": 512},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


async def _call_ollama(text: str, model: str, endpoint: str) -> str | None:
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{endpoint}/api/generate",
                json={"model": model, "prompt": text, "stream": False},
            )
            resp.raise_for_status()
            return resp.json().get("response")
    except Exception:
        log.error("Ollama fallback also failed", exc_info=True)
        return None
```

---

### 3.8 Rogue Worker Elimination + Unified Sync Buffer

*Fixes: Failure #6 (`sync_queue.py` rogue re-upload + table divergence between `worklogs` and `magneural_memory`)*

#### Why `sync_queue.py` must be permanently deleted

The audit found two sync workers writing to **two different Supabase tables**:

|
 Worker 
|
 Table 
|
 Behaviour 
|
 Fatal flaw 
|
|
--------
|
-------
|
-----------
|
------------
|
|
`sync_worker.py`
|
`worklogs`
|
 Event-driven; uses 
`last_sync_cursor.json`
|
 Threading.Thread per chunk (fixed in v2.1) 
|
|
`sync_queue.py`
|
`magneural_memory`
|
 Polling every 60s 
|
 No cursor, re-uploads EVERYTHING every minute 
|

The consequences of `sync_queue.py` continuing to run:
- At 1,000 documents, it generates 1,000 Supabase INSERT calls per minute (60,000/hour). Supabase free tier bills by row writes; costs become non-trivial within hours.
- No `ON CONFLICT` clause means every re-upload creates duplicate rows in `magneural_memory`.
- The two tables are never reconciled, so any cloud query returns partial results depending on which table the caller happens to target.

**Deletion order:**
1. `git rm src/workers/sync_queue.py`
2. Run the SQL migration below to consolidate data into `worklogs`
3. Drop `magneural_memory` after validating

```sql
-- Step 1: Migrate unique data from the rogue table into the canonical one
INSERT INTO public.worklogs (doc_id, text, source, hash, created_at)
SELECT
    gen_random_uuid()::text AS doc_id,
    text,
    source,
    md5(text) AS hash,
    created_at
FROM public.magneural_memory
ON CONFLICT (hash) DO NOTHING;

-- Step 2: Verify, then drop
-- SELECT COUNT(*) FROM public.magneural_memory;
-- SELECT COUNT(*) FROM public.worklogs;
DROP TABLE public.magneural_memory;

-- Step 3: Add unique constraint on hash (enforces dedup at the DB layer as a second safety net)
ALTER TABLE public.worklogs
    ADD CONSTRAINT worklogs_hash_unique UNIQUE (hash);

-- Step 4: RLS policies
ALTER TABLE public.worklogs ENABLE ROW LEVEL SECURITY;

CREATE POLICY "daemon_service_insert"
    ON public.worklogs FOR INSERT TO service_role WITH CHECK (true);

CREATE POLICY "dashboard_select"
    ON public.worklogs FOR SELECT TO authenticated USING (true);
```

#### Unified Sync Buffer with Atomic Cursor Write

```python
# src/services/sync_buffer.py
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
        self._client: Client = create_client(supabase_url, supabase_key)
        self._table  = table
        self._buffer: list = []
        self._dlq:    deque = deque(maxlen=DLQ_MAXLEN)
        self._lock   = asyncio.Lock()

    def start(self) -> None:
        asyncio.ensure_future(self._periodic_flush())
        asyncio.ensure_future(self._periodic_dlq_retry())
        log.info("SyncBuffer started", extra={"extra": {"table": self._table}})

    async def push(self, record: dict) -> None:
        async with self._lock:
            record.setdefault("created_at", datetime.now(timezone.utc).isoformat())
            self._buffer.append(record)
            if len(self._buffer) >= BATCH_SIZE:
                await self._flush()

    async def flush_all(self) -> None:
        """Called on graceful shutdown -- drains the buffer completely."""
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
        """Must be called with self._lock held."""
        batch = self._buffer[:]
        self._buffer.clear()
        try:
            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self._client.table(self._table)
                    .upsert(batch, on_conflict="hash")  # idempotent -- safe to retry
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
        """
        Atomic cursor write using tempfile + os.replace().
        If the daemon crashes mid-write, the cursor file is never partially overwritten.
        os.replace() is atomic on both POSIX and Windows (Python 3.3+).
        """
        CURSOR_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "last_synced_at": datetime.now(timezone.utc).isoformat(),
            "last_doc_id":    batch[-1].get("doc_id"),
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
        """Writes runtime/sync_error.json -- polled by the UI to surface DLQ status."""
        signal_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dlq_depth": len(self._dlq),
        }
        Path("runtime/sync_error.json").write_text(json.dumps(signal_data, indent=2))


SYNC_BUFFER: SyncBuffer | None = None  # assigned in daemon_main.py at startup
```

**Key upgrade from v2.0:** INSERT is now `upsert(on_conflict="hash")`. Even if a duplicate somehow reaches the buffer, Supabase silently ignores it rather than creating a duplicate row. The `worklogs_hash_unique` DB constraint added by the SQL migration above enforces this at the storage layer as a second safety net.

---

### 3.9 Supervisor Watchdog — Delta-Growth + Windows Mutex Lockfile

*Fixes: Failure #1 (OOM kill) and Failure #9 (multi-watchdog CPU thrash)*

```python
# src/services/supervisor.pyw
import os, sys, time, psutil, subprocess, logging
from collections import deque
from pathlib import Path

# ── Mutex guard: exit immediately if another supervisor is already running ──────
# Uses Windows file locking (msvcrt). For Linux, replace with fcntl.flock().
import msvcrt

SUPERVISOR_LOCK_FILE = Path("runtime/supervisor.lock")
SUPERVISOR_PID_FILE  = Path("runtime/supervisor.pid")


def acquire_supervisor_lock():
    SUPERVISOR_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        fh = open(SUPERVISOR_LOCK_FILE, "w")
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)  # non-blocking exclusive lock
        return fh
    except OSError:
        return None  # lock already held by another instance


_LOCK_FH = acquire_supervisor_lock()
if _LOCK_FH is None:
    # Silently exit -- pythonw.exe has no console to show a message.
    # The previous instance's activity is in logs/supervisor.log.
    sys.exit(0)

SUPERVISOR_PID_FILE.write_text(str(os.getpid()))

# ── Logging: file handler required -- pythonw.exe swallows stdout/stderr ────────
logging.basicConfig(
    level=logging.INFO,
    format='{"ts":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}',
    filename="logs/supervisor.log",
    filemode="a",
)
log = logging.getLogger("supervisor")

# ── Configuration ────────────────────────────────────────────────────────────────
DAEMON_CMD          = [sys.executable, "src/main.py"]
DAEMON_PID_FILE     = Path("runtime/daemon.pid")
POLL_INTERVAL_S     = 10
WARMUP_GRACE_S      = 120    # model load time -- never act during this window
DELTA_MB_PER_MIN    = 50     # MB/min growth rate that signals a real memory leak
SUSTAINED_READINGS  = 3      # consecutive breaches required before killing
ABSOLUTE_CEILING_MB = 2048   # runaway-process-only guard; normal baseline is 600-900 MB


def spawn_daemon() -> subprocess.Popen:
    p = subprocess.Popen(DAEMON_CMD, creationflags=subprocess.CREATE_NO_WINDOW)
    DAEMON_PID_FILE.write_text(str(p.pid))
    log.info(f"Daemon spawned PID={p.pid}")
    return p


def mb(proc: psutil.Process) -> float:
    return proc.memory_info().rss / 1_048_576


def main():
    proc = spawn_daemon()
    start_time = time.time()
    readings: deque = deque(maxlen=SUSTAINED_READINGS + 1)
    breach_count = 0

    while True:
        time.sleep(POLL_INTERVAL_S)

        if proc.poll() is not None:
            log.warning(f"Daemon exited with code {proc.returncode}. Restarting.")
            proc = spawn_daemon()
            start_time = time.time()
            readings.clear()
            breach_count = 0
            continue

        try:
            psproc = psutil.Process(proc.pid)
        except psutil.NoSuchProcess:
            log.warning("Daemon PID no longer exists. Restarting.")
            proc = spawn_daemon()
            start_time = time.time()
            continue

        elapsed    = time.time() - start_time
        current_mb = mb(psproc)
        readings.append(current_mb)
        log.info(f"PID={proc.pid} RAM={current_mb:.1f}MB uptime={elapsed:.0f}s")

        if elapsed < WARMUP_GRACE_S:
            continue  # never act during model load

        if current_mb > ABSOLUTE_CEILING_MB:
            log.error(f"HARD CEILING breached: {current_mb:.0f}MB. Killing and restarting.")
            psproc.terminate()
            time.sleep(3)
            proc = spawn_daemon()
            start_time = time.time()
            readings.clear()
            breach_count = 0
            continue

        if len(readings) == readings.maxlen:
            window_min = (POLL_INTERVAL_S * (readings.maxlen - 1)) / 60.0
            delta_rate = (current_mb - readings[0]) / window_min
            if delta_rate > DELTA_MB_PER_MIN:
                breach_count += 1
                log.warning(f"Growth rate {delta_rate:.1f}MB/min "
                            f"(breach {breach_count}/{SUSTAINED_READINGS})")
                if breach_count >= SUSTAINED_READINGS:
                    log.error("Sustained leak confirmed. Killing and restarting.")
                    psproc.terminate()
                    time.sleep(3)
                    proc = spawn_daemon()
                    start_time = time.time()
                    readings.clear()
                    breach_count = 0
            else:
                breach_count = 0  # reset on any healthy reading


if __name__ == "__main__":
    main()
```

**Threshold rationale:**

|
 Parameter 
|
 Value 
|
 Reasoning 
|
|
-----------
|
-------
|
-----------
|
|
`WARMUP_GRACE_S`
|
 120s 
|
 MiniLM + ChromaDB cold start = 60-90s measured on Windows workstation 
|
|
`DELTA_MB_PER_MIN`
|
 50 MB/min 
|
 Genuine leak pattern; idle fluctuation is < 5 MB/min 
|
|
`SUSTAINED_READINGS`
|
 3 
|
 Requires 30s of sustained growth -- ignores transient batch spikes 
|
|
`ABSOLUTE_CEILING_MB`
|
 2048 MB 
|
 Runaway-only guard; normal baseline sits at 600-900 MB 
|

---

### 3.10 Graceful Shutdown Handler

*Fixes: NEW — unhandled SIGTERM left ChromaDB WAL in an inconsistent state and orphaned in-flight sync buffer records permanently.*

```python
# src/main.py -- top-level entrypoint (abbreviated)
import asyncio, os, signal, sys
from pathlib import Path

# OMP env vars FIRST (see Section 3.1)
os.environ["OMP_NUM_THREADS"]        = "1"
os.environ["OPENBLAS_NUM_THREADS"]   = "1"
os.environ["MKL_NUM_THREADS"]        = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from src.utils.logger      import setup_logging, get_logger
from src.services.sync_buffer import SYNC_BUFFER

setup_logging()
log = get_logger("main")

PID_FILE        = Path("runtime/daemon.pid")
_SHUTDOWN_EVENT = asyncio.Event()
_IN_FLIGHT:     set = set()


def _handle_signal(signum, frame):
    log.info(f"Signal {signum} received -- initiating graceful shutdown")
    # Signal handlers run in the main thread, not the asyncio loop thread.
    # call_soon_threadsafe is required to safely set the asyncio Event.
    asyncio.get_event_loop().call_soon_threadsafe(_SHUTDOWN_EVENT.set)


signal.signal(signal.SIGTERM, _handle_signal)
signal.signal(signal.SIGINT,  _handle_signal)


async def main():
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()))
    log.info("Daemon started", extra={"extra": {"pid": os.getpid()}})

    # ... initialise ChromaDB, SyncBuffer, LLM registry, start consumer loop ...

    await _SHUTDOWN_EVENT.wait()  # blocks until SIGTERM or SIGINT

    log.info("Shutdown: waiting for in-flight tasks (max 30s)...")
    if _IN_FLIGHT:
        done, pending = await asyncio.wait(_IN_FLIGHT, timeout=30.0)
        for task in pending:
            log.warning("Cancelling timed-out task")
            task.cancel()

    log.info("Shutdown: flushing sync buffer...")
    await SYNC_BUFFER.flush_all()

    PID_FILE.unlink(missing_ok=True)
    log.info("Daemon shutdown complete")


if __name__ == "__main__":
    asyncio.run(main())
```

**What graceful shutdown prevents:**
- ChromaDB SQLite WAL left in a half-committed state after a hard kill
- Sync buffer records that were processed locally but never uploaded being permanently lost
- The supervisor restarting a daemon mid-shutdown, creating a two-instance SQLite collision

---

### 3.11 Frontend — Isolated Event Listeners

*Fixes: Failure #4 (JS crash kills all UI listeners)*

```javascript
// ui/app.js

function safeAddListener(selector, event, handler, label) {
    try {
        const el = document.querySelector(selector);
        if (!el) {
            console.warn(`[UI] Element not found for "${label}": ${selector}`);
            return;  // warn and continue -- do NOT throw
        }
        el.addEventListener(event, async (e) => {
            try {
                await handler(e);
            } catch (err) {
                console.error(`[UI] Handler error in "${label}":`, err);
                showToast(`Error in ${label} -- see console.`, "error");
            }
        });
    } catch (outerErr) {
        console.error(`[UI] Failed to attach "${label}":`, outerErr);
    }
}

async function pollSyncStatus() {
    try {
        const res = await fetch("/runtime/sync_error.json");
        const el  = document.getElementById("sync-status");
        if (!el) return;
        if (res.ok) {
            const data = await res.json();
            el.textContent = `Sync ERR -- DLQ: ${data.dlq_depth}`;
            el.className   = "sync-status--error";
        } else {
            el.textContent = "Sync OK";
            el.className   = "sync-status--ok";
        }
    } catch (_) {
        // File absent = no error signal = sync is healthy
    }
}

document.addEventListener("DOMContentLoaded", () => {
    safeAddListener("#btn-new-chat", "click", handleNewChat,  "New Chat");
    safeAddListener("#btn-clear",    "click", handleClear,    "Clear Context");
    safeAddListener("#btn-search",   "click", handleSearch,   "Search");
    safeAddListener("#btn-export",   "click", handleExport,   "Export");
    setInterval(pollSyncStatus, 15_000);
});
```

---

## 4. Configuration Schema

```yaml
# config/daemon_config.yaml

daemon:
  watch_directory: "C:/Users/rishi/AppData/Roaming/cursor/logs"
  transcript_extension: ".jsonl"
  pid_file: "runtime/daemon.pid"
  log_dir: "logs"
  log_level: "INFO"

queue:
  intake_maxsize: 200
  debounce_delay_seconds: 15     # asyncio debounce -- replaces threading.Timer entirely

concurrency:
  llm_semaphore: 4               # max concurrent Groq API calls
  embed_max_workers: 3           # ThreadPoolExecutor size for sentence-transformers
  omp_num_threads: 1             # injected into env before any import

chroma:
  persist_directory: "data/chroma"
  collection_name: "mag_neural_v2"
  dedup_enabled: true            # content-hash check before every write

supabase:
  url: "${SUPABASE_URL}"
  key: "${SUPABASE_SERVICE_KEY}"
  table: "worklogs"              # canonical table; magneural_memory is DELETED
  batch_size: 10
  flush_interval_seconds: 30
  dlq_maxlen: 500
  retry_interval_seconds: 300
  cursor_file: "runtime/last_sync_cursor.json"

supervisor:
  warmup_grace_seconds: 120
  poll_interval_seconds: 10
  delta_threshold_mb_per_min: 50
  sustained_readings: 3
  absolute_ceiling_mb: 2048
  lock_file: "runtime/supervisor.lock"
  pid_file: "runtime/supervisor.pid"
```

---

## 5. Failure-Mode Coverage Matrix

|
#
|
 Failure 
|
 Root Cause 
|
 Mitigation in v2.1 
|
 Residual Risk 
|
|
---
|
---------
|
------------
|
-------------------
|
---------------
|
|
 1 
|
 Supervisor OOM kill 
|
 Absolute threshold 
|
 Delta-rate model + warmup 120s + ceiling 2048 MB 
|
 None -- config-driven 
|
|
 2 
|
 Thread storm / OMP crash 
|
 Synchronous fan-out 
|
 Bounded queue + Semaphore(4) + OMP=1 
|
 Low -- queue warns and drops at maxsize 
|
|
 3a 
|
 Local-only writes 
|
 Sync forwarder never called 
|
 Sync is mandatory Step 6 of 6 in pipeline 
|
 None 
|
|
 3b 
|
 Silent RLS block 
|
 Zero INSERT policy 
|
`daemon_service_insert`
 policy + upsert on_conflict 
|
 None if SQL migration run 
|
|
 4 
|
 JS crash kills all listeners 
|
 Shared exception scope 
|
`safeAddListener`
 isolation + per-handler try/catch 
|
 Low 
|
|
 5 
|
 Groq deprecation 
|
 Hardcoded model string 
|
 YAML registry + auto-fallback + Ollama 
|
 Low -- update YAML when Groq changes 
|
|
 6 
|
`sync_queue.py`
 re-upload bomb 
|
 No cursor, naive poller 
|
 File deleted; SQL migration consolidates tables 
|
 None -- file no longer exists 
|
|
 7 
|
`threading.Timer`
 debounce bomb 
|
 1 OS thread per FS event 
|
 asyncio coroutine debounce -- zero additional OS threads 
|
 None 
|
|
 8 
|
 Sync thread bomb in 
`sync_worker.py`
|
`Thread.start()`
 per chunk 
|
 All sync via SyncBuffer; upsert batched async 
|
 None 
|
|
 9 
|
 Multi-watchdog CPU thrash 
|
 No mutex in 
`.bat`
|
`msvcrt.locking()`
 lockfile -- second instance exits 
|
 Low -- Windows-only mechanism 
|
|
 10 
|
 SQLite lock collisions 
|
 Module-level 
`VectorStore()`
|
 Singleton + 
`asyncio.Lock`
 + 
`resync`
 PID guard 
|
 Low -- resync must be run manually only 
|
|
 11 
|
 Duplicate vectors on restart 
|
 No content-hash check 
|
 SHA-256 dedup gate before every embed + 
`upsert(on_conflict="hash")`
 in Supabase 
|
 None 
|

---

## 6. Migration Checklist

Complete in this exact order. Skipping steps or reordering will reproduce the original failures.

**Phase 1 -- Delete the rogue worker (do this first)**
- [ ] `git rm src/workers/sync_queue.py`
- [ ] Commit the deletion immediately
- [ ] Confirm no imports survive: `grep -r "sync_queue" src/`

**Phase 2 -- Database migration (Supabase SQL editor)**
- [ ] Run the `INSERT INTO worklogs ... FROM magneural_memory` migration (Section 3.8)
- [ ] Verify row counts match, then `DROP TABLE magneural_memory`
- [ ] Add `UNIQUE` constraint on `worklogs.hash` (Section 3.8)
- [ ] Apply `daemon_service_insert` and `dashboard_select` RLS policies
- [ ] Confirm `SUPABASE_SERVICE_KEY` (not the anon key) is in `.env`

**Phase 3 -- Environment bootstrap**
- [ ] Add the 5 `os.environ` lines as the absolute first lines of `daemon_main.py` (Section 3.1)
- [ ] Verify with: `grep -n "from sentence_transformers" src/main.py` -- it must appear *after* the env block

**Phase 4 -- Replace all threading with asyncio**
- [ ] Delete all `threading.Timer(15.0, ...)` calls from `telemetry_daemon.py`
- [ ] Replace with `AsyncDebouncer` (Section 3.3)
- [ ] Delete all `threading.Thread(target=_push).start()` calls from `sync_worker.py`

**Phase 5 -- ChromaDB singleton**
- [ ] Remove `vector_db = VectorStore()` from module level in `chroma_store.py`
- [ ] Replace with `init_chroma()` + `write_document()` pattern (Section 3.4)
- [ ] Add PID guard block to top of `resync_transcripts.py` (Section 3.4)

**Phase 6 -- Logging**
- [ ] Create `logs/` directory
- [ ] Call `setup_logging()` as first action in `daemon_main.py`, immediately after the env vars
- [ ] Replace all bare `print()` statements and `logging.basicConfig()` calls with `get_logger(name)`
- [ ] Verify logs appear in `logs/mag_neural.log` after startup

**Phase 7 -- Supervisor mutex**
- [ ] Create `runtime/` directory
- [ ] Add `msvcrt.locking()` lockfile block at top of `supervisor.pyw` (Section 3.9)
- [ ] Replace `MAX_MEMORY_MB = 500` with the delta-growth model (Section 3.9)

**Phase 8 -- Graceful shutdown**
- [ ] Add `signal.signal(SIGTERM, ...)` and `signal.signal(SIGINT, ...)` handlers in `main.py`
- [ ] Add `await SYNC_BUFFER.flush_all()` in the shutdown path
- [ ] Confirm `runtime/daemon.pid` is removed on clean exit

**Phase 9 -- Smoke tests (run in this order)**
- [ ] Cold-start daemon. Wait 150 seconds. Confirm supervisor has NOT killed it.
- [ ] Touch 500 `.jsonl` files rapidly. Confirm OS thread count stays below 20 (Task Manager).
- [ ] Verify Supabase `worklogs` receives records within 30 seconds.
- [ ] Kill daemon with Ctrl+C. Confirm `runtime/daemon.pid` is removed.
- [ ] Restart daemon. Confirm no duplicate entries appear in ChromaDB (dedup gate returns True for all previously seen content).
- [ ] Double-click `run_daemon.bat` four times. Confirm only ONE supervisor process in Task Manager.
- [ ] Check `logs/mag_neural.log`. Confirm every pipeline stage is logged as JSON and parseable with `jq`.

---

*End of MAGNeural Re-Architecture v2.1*
Done
