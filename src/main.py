import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
# pyrefly: ignore [missing-import]
import uvicorn
# pyrefly: ignore [missing-import]
from fastapi import FastAPI
# pyrefly: ignore [missing-import]
from fastapi.middleware.cors import CORSMiddleware
import threading
from dotenv import load_dotenv
load_dotenv()

# Import routers
from src.api.audit_router import router as audit_router
from src.api.chat_router import router as chat_router
from src.api.search_router import router as search_router

# Import daemon
from src.services.telemetry_daemon import start_daemon

app = FastAPI(title="MAGNeural AI Brain API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(audit_router)
app.include_router(chat_router)
app.include_router(search_router)

@app.on_event("startup")
def startup_event():
    # Start the local workspace telemetry daemon in the background
    workspace_dirs = [
        "..", # AI POC project
        r"C:\Users\LENOVO\Documents\Codex" # Daily worklogs
    ]
    daemon_thread = threading.Thread(target=start_daemon, args=(workspace_dirs,), daemon=True)
    daemon_thread.start()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
