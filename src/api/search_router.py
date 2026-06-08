from fastapi import APIRouter
from src.models.schemas import QueryRequest
from src.db.chroma_store import vector_db

router = APIRouter()

@router.post("/api/search")
def search_memory(req: QueryRequest):
    # Build optional where filter from request params
    where = {}
    if req.context_type:
        where["type"] = req.context_type
    if req.module:
        where["module"] = req.module
    
    results = vector_db.hybrid_search(
        query=req.query, 
        n_results=req.n_results,
        where=where if where else None,
        date_from=req.date_from,
        date_to=req.date_to
    )
    return {"results": results}

@router.get("/api/graph-data")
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
