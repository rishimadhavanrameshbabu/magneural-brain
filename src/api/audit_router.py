from fastapi import APIRouter, UploadFile, File
import os
import shutil
from src.services.call_auditor import call_auditor
from src.db.supabase_client import supabase

router = APIRouter()

@router.post("/api/audit-call")
async def audit_call(file: UploadFile = File(...)):
    if not call_auditor:
        return {"error": "call_auditor module not initialized"}
        
    temp_file_path = f"temp_{file.filename}"
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        transcript = call_auditor.transcribe_audio(temp_file_path)
        if not transcript:
            return {"error": "Failed to transcribe audio"}
            
        evaluation = call_auditor.evaluate_transcript(transcript)
        
        metrics = evaluation.get("metrics", {})
        sentiment = evaluation.get("overall_sentiment", "Neutral")
        
        response_data = None
        if supabase:
            response = supabase.table("call_audits").insert({
                "file_name": file.filename,
                "transcript": transcript,
                "metrics": metrics,
                "overall_sentiment": sentiment
            }).execute()
            response_data = response.data
        
        return {
            "status": "success",
            "file_name": file.filename,
            "evaluation": evaluation,
            "db_response": response_data
        }
    except Exception as e:
        return {"error": str(e)}
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
