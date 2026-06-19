# MAGNeural Brain System - V2.1 Architecture & Developer Guide

## Core Philosophy: System-Level Analysis
When debugging the MAGNeural Brain, **never look at a single script in isolation**. The system is a continuous data pipeline where a failure at the top (e.g., an LLM API timeout) cascades into the storage layer (ChromaDB) and the cloud sync layer (Supabase). 

Before writing code or fixing a specific error, **always run the system diagnostic helper**:
```bash
venv\Scripts\python.exe diagnostic_check.py
```
This helper checks all critical boundaries: memory limits, port 8000 bindings, and cross-references `mag_neural.log` and `supervisor.log` for JSON stack traces.

---

## Critical Path & Data Pipeline (V2.1 Async Architecture)

The system is no longer thread-based. It is a single, non-blocking `asyncio` pipeline heavily fortified against crashes. 

**The Pipeline Flow (The Critical Path):**
1. **File Watcher (`main.py` -> `debounce_queue.py`)**: 
   - Uses `watchdog` to detect changes. 
   - **Failure Mode:** If the watcher crashes, no data enters the system. 
2. **Debouncer (`debounce_queue.py`)**: 
   - Waits 15 seconds to collapse rapid IDE saves into a single event.
   - **Failure Mode:** If the queue fills up (`maxsize=200`), events are dropped to protect RAM.
3. **Pipeline Worker (`pipeline.py`)**:
   - Pops events and orchestrates the workflow. 
   - **Failure Mode:** If this loop crashes, the daemon halts processing entirely but stays alive.
4. **LLM Gate (`llm_gate.py` & `model_registry.yaml`)**:
   - Queries Groq to extract structural semantics.
   - **System Impact:** If Groq returns `400 Bad Request` or times out, the pipeline *gracefully skips* the file. It does not crash the daemon, but you will lose insight generation for that chunk.
5. **ChromaDB Singleton (`chroma_store.py`)**:
   - Vectorizes the insight using a ThreadPool (max 3 workers) and stores it locally under an `asyncio.Lock()`.
   - **System Impact:** If the lock is bypassed or `sentence-transformers` exhausts OpenMP threads, the entire Python runtime will hard-crash (C++ Segmentation Fault).
6. **Cloud Sync Buffer (`sync_buffer.py`)**:
   - Batches insights and pushes them to Supabase `worklogs` every 30s.
   - **System Impact:** If Supabase fails (e.g., RLS policy block), data goes into a local Dead Letter Queue (`DLQ`) and writes to `runtime/sync_error.json`. It will not halt the local daemon.

---

## The Supervisor Mutex (`supervisor.pyw`)
The daemon (`main.py`) operates under the strict watch of the Supervisor.
- **Mutex Lock:** Uses `msvcrt.locking` on `runtime/supervisor.lock` to guarantee only ONE watchdog can exist on the OS.
- **Delta-Growth Tracking:** Instead of a hard ceiling (e.g., 500MB), it monitors the *rate of growth* (`DELTA_MB_PER_MIN`). 
- **System Impact:** If the daemon leaks memory rapidly, the supervisor executes a tactical `taskkill`, cleans the children, and cold-starts a fresh daemon.

---

## Debugging Workflow (How to fix things without breaking the system)

If you encounter an error (e.g., API crash, missing data), follow this systematic approach:

### 1. Check the Helpers First
Always execute `diagnostic_check.py`. It tells you exactly which boundary failed (Watchdog, Daemon, Port, or Pipeline). 

### 2. Read the JSON Logs (Do not use `print()`)
The system outputs machine-parseable JSON to `logs/mag_neural.log`. 
- **Instead of tracing logic blindly**, read the `stage` key in the JSON log. The pipeline emits exactly where it is: `read` -> `dedup` -> `llm` -> `embed` -> `chroma_write` -> `sync_push`.
- If Groq fails, look at the `exc` key for the exact HTTP code. Do not rewrite `pipeline.py`; update `model_registry.yaml` to trigger the local Ollama fallback.

### 3. Respect the Asynchronous Boundaries
- **Never add `time.sleep()` or `threading.Thread()`.** The entire system is built on `asyncio`. Adding a blocking call will freeze the *entire* pipeline, halting ChromaDB writes and Supabase syncs simultaneously.
- **Always use the Semaphore.** The LLM gate is protected by `asyncio.Semaphore(4)`. If you bypass this, you will trigger `429 Too Many Requests` at Groq and cascade failures down to the Sync Buffer.

### 4. Database Migrations
- If you alter the Supabase schema, you MUST update `sync_buffer.py`'s payload schema to match. A mismatch will cause silent accumulation in the DLQ (`runtime/sync_error.json`).
