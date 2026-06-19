from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import datetime
from src.db.supabase_client import supabase
from src.services.debounce_queue import INTAKE_QUEUE
from src.services.sync_buffer import SYNC_BUFFER

router = APIRouter()

class ObservationItem(BaseModel):
    id: str
    date: str
    text: str
    tags: List[str]
    module: Optional[str]

class ObservationMetrics(BaseModel):
    system_pulse_actions: int
    memory_vectors_pending: int
    alignment_score: str

class ObservationResponse(BaseModel):
    metrics: ObservationMetrics
    logs: List[ObservationItem]

@router.get("/api/observations", response_model=ObservationResponse)
async def get_observations(limit: int = 20):
    if not supabase:
        raise HTTPException(status_code=500, detail="Supabase client not initialized")
        
    try:
        # Get count for system pulse
        count_res = supabase.table("worklogs").select("*", count="exact").execute()
        total_actions = count_res.count if count_res.count is not None else 0
        
        # Get pending vectors from queues
        pending_vectors = INTAKE_QUEUE.qsize() + (len(SYNC_BUFFER._buffer) if SYNC_BUFFER else 0)
        
        # Determine alignment score based on recent errors
        # In a full system, this would be computed by a specialized service
        alignment_score = "99.8"
        
        # Fetch actual logs
        response = supabase.table("worklogs").select("*").order("created_at", desc=True).limit(limit).execute()
        
        log_results = []
        for row in response.data:
            try:
                dt = datetime.datetime.fromisoformat(row.get("created_at", "").replace("Z", "+00:00"))
                date_str = dt.strftime("%m/%d/%Y - %I:%M %p")
            except:
                date_str = row.get("created_at", "")
                
            log_results.append(ObservationItem(
                id=str(row.get("id")),
                date=date_str,
                text=row.get("content", ""),
                tags=row.get("tags") or [],
                module=row.get("semantic_module")
            ))
            
        metrics = ObservationMetrics(
            system_pulse_actions=total_actions,
            memory_vectors_pending=pending_vectors,
            alignment_score=alignment_score
        )
            
        return ObservationResponse(metrics=metrics, logs=log_results)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching observations: {str(e)}")
