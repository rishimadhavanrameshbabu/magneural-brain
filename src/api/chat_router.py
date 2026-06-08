from fastapi import APIRouter
from src.models.schemas import ChatPayload
from src.services.brain_engine import brain_engine
from src.db.chroma_store import vector_db

router = APIRouter()

@router.post("/api/sync-chat")
def sync_chat_session(payload: ChatPayload):
    # 1. Generate Conversational Response
    chat_reply = brain_engine.generate_chat_response(payload.conversation_text)
    
    # 2. Extract Structural Memory in parallel
    insights = brain_engine.process_telemetry(
        payload.conversation_text, 
        source=f"chat_{payload.session_id}"
    )
    
    for insight in insights:
        vector_db.add_memory(
            text=insight["content"],
            metadata=insight["metadata"],
            doc_id=insight["id"]
        )
        
    return {
        "status": "synced", 
        "reply": chat_reply,
        "structural_insights_found": len(insights)
    }
