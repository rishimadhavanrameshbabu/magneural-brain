from pydantic import BaseModel
from typing import Optional

class QueryRequest(BaseModel):
    query: str
    n_results: int = 5
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    context_type: Optional[str] = None
    module: Optional[str] = None

class ChatPayload(BaseModel):
    conversation_text: str
    session_id: str
