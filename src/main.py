# MUST BE FIRST
import os
os.environ["OMP_NUM_THREADS"]        = "1"
os.environ["OPENBLAS_NUM_THREADS"]   = "1"
os.environ["MKL_NUM_THREADS"]        = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Hard disable ChromaDB Telemetry before ANY imports happen
os.environ["CHROMA_TELEMETRY_DISABLED"] = "1"

import asyncio
import signal
import sys
from pathlib import Path

# Add project root to sys.path so 'src' imports work
sys.path.insert(0, str(Path(__file__).parent.parent.absolute()))

from dotenv import load_dotenv

load_dotenv()

from src.utils.logger import setup_logging, get_logger
setup_logging(log_dir="logs", level="INFO")
log = get_logger("main")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from src.api.audit_router import router as audit_router
from src.api.chat_router import router as chat_router
from src.api.search_router import router as search_router
from src.api.observations_router import router as obs_router
from src.api.sync_router import router as sync_router

from src.db.chroma_store import init_chroma
from src.services.sync_buffer import SYNC_BUFFER
from src.services.llm_gate import load_registry
from src.services.debounce_queue import AsyncDebouncer, WatchdogHandler, INTAKE_QUEUE
from src.services.pipeline import consumer_loop
from watchdog.observers import Observer

app = FastAPI(title="MAGNeural AI Brain API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(audit_router)
app.include_router(chat_router)
app.include_router(search_router)
app.include_router(obs_router)
app.include_router(sync_router)

PID_FILE = Path("runtime/daemon.pid")
_SHUTDOWN_EVENT = asyncio.Event()

def _handle_signal(signum, frame):
    log.info(f"Signal {signum} received -- initiating graceful shutdown")
    loop = asyncio.get_event_loop()
    loop.call_soon_threadsafe(_SHUTDOWN_EVENT.set)

@app.on_event("startup")
async def startup_event():
    # Initialise components
    init_chroma(persist_dir="data/chroma", collection_name="mag_neural_v2")
    load_registry()
    if SYNC_BUFFER:
        SYNC_BUFFER.start()

    # Start consumer loop in background
    asyncio.create_task(consumer_loop())
    
    # Start filesystem observer
    workspace_dirs = ["..", r"C:\Users\LENOVO\Documents\Codex"]
    loop = asyncio.get_running_loop()
    debouncer = AsyncDebouncer(loop=loop, delay=15.0)
    handler = WatchdogHandler(debouncer)
    
    observer = Observer()
    for path in workspace_dirs:
        if os.path.exists(path):
            log.info(f"Watching workspace path: {path}")
            observer.schedule(handler, path, recursive=True)
            
    brain_dir = r"C:\Users\LENOVO\.gemini\antigravity-ide\brain"
    if os.path.exists(brain_dir):
        log.info(f"Watching IDE Brain directory: {brain_dir}")
        observer.schedule(handler, brain_dir, recursive=True)
        
    observer.start()
    app.state.observer = observer

@app.on_event("shutdown")
async def shutdown_event():
    log.info("API shutting down...")
    app.state.observer.stop()
    app.state.observer.join()
    log.info("Shutdown: flushing sync buffer...")
    if SYNC_BUFFER:
        await SYNC_BUFFER.flush_all()
    PID_FILE.unlink(missing_ok=True)
    log.info("Daemon shutdown complete")


async def main():
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()))
    log.info("Daemon started", extra={"extra": {"pid": os.getpid()}})
    
    # Hand over to uvicorn, which handles signals internally.
    config = uvicorn.Config(app, host="0.0.0.0", port=8000, log_config=None)
    server = uvicorn.Server(config)
    await server.serve()

if __name__ == "__main__":
    asyncio.run(main())
