from fastapi import APIRouter
from pydantic import BaseModel
from src.services.debounce_queue import INTAKE_QUEUE
from src.services.sync_buffer import SYNC_BUFFER

router = APIRouter()

class SyncStatusResponse(BaseModel):
    queued: int
    buffered: int
    dlq: int

@router.get("/api/sync-status", response_model=SyncStatusResponse)
async def get_sync_status():
    return SyncStatusResponse(
        queued=INTAKE_QUEUE.qsize(),
        buffered=len(SYNC_BUFFER._buffer) if SYNC_BUFFER else 0,
        dlq=len(SYNC_BUFFER._dlq) if SYNC_BUFFER else 0
    )
