from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from vector_store import vector_db
import uvicorn
import threading
from daemon import start_daemon

app = FastAPI(title="MAGNeural AI Brain API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str
    n_results: int = 5

class ChatPayload(BaseModel):
    conversation_text: str
    session_id: str

@app.on_event("startup")
def startup_event():
    # Start the local workspace telemetry daemon in the background
    workspace_dir = ".." # Monitor parent directory (the whole project)
    daemon_thread = threading.Thread(target=start_daemon, args=(workspace_dir,), daemon=True)
    daemon_thread.start()

@app.post("/api/search")
def search_memory(req: QueryRequest):
    results = vector_db.search(query=req.query, n_results=req.n_results)
    return {"results": results}

@app.get("/api/graph-data")
def get_graph_data():
    data = vector_db.get_all_nodes()
    # Format for D3
    nodes = []
    edges = []
    module_map = {}
    source_map = {}
    
    docs = data.get('documents', [])
    metas = data.get('metadatas', [])
    
    # First Pass: Create distinct semantic module (Core) nodes
    for meta in metas:
        mod_name = meta.get('module', 'Uncategorized')
        if mod_name not in module_map:
            n_id = len(nodes)
            module_map[mod_name] = n_id
            # Core Semantic Nodes
            nodes.append({"id": n_id, "label": mod_name, "group": 1, "radius": 35})
            
    # Second Pass: Create source file nodes connected to their semantic modules
    for meta in metas:
        source = meta.get('source', 'Unknown').split("\\")[-1].split("/")[-1]
        mod_name = meta.get('module', 'Uncategorized')
        
        if source not in source_map:
            s_id = len(nodes)
            source_map[source] = s_id
            nodes.append({"id": s_id, "label": source, "group": 2, "radius": 15})
            # Connect the source file to its primary semantic module
            edges.append({"source": s_id, "target": module_map[mod_name], "value": 2})
            
        # Create tiny chunk nodes that represent the raw vector data
        chunk_id = len(nodes)
        nodes.append({"id": chunk_id, "label": "", "group": 3, "radius": 5})
        edges.append({"source": chunk_id, "target": source_map[source], "value": 1})

    if not nodes:
        # Fallback if empty so the UI doesn't crash visually
        nodes.append({"id": 0, "label": "Brain Empty (Start Coding!)", "group": 1, "radius": 40})
        
    return {"nodes": nodes, "edges": edges}

@app.post("/api/sync-chat")
def sync_chat_session(payload: ChatPayload):
    from core_engine import brain_engine
    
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

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
