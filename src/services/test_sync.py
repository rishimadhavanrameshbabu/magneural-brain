import os
import json
from dotenv import load_dotenv
from supabase import create_client, Client
from src.db.chroma_store import vector_db

load_dotenv()
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

print("Fetching from ChromaDB...", flush=True)
results = vector_db.get_all_nodes(include_embeddings=False)
ids = results.get("ids", [])
documents = results.get("documents", [])
metadatas = results.get("metadatas", [])

new_records = []
for i in range(len(ids)):
    content = documents[i]
    metadata = metadatas[i] or {}
    record = {
        "content": content,
        "context_type": metadata.get("module", metadata.get("type", "telemetry")),
        "tags": [metadata.get("source", "unknown")]
    }
    new_records.append(record)

print(f"Found {len(new_records)} documents. Inserting into Supabase...", flush=True)
try:
    response = supabase.table("worklogs").insert(new_records).execute()
    print("Success!", flush=True)
except Exception as e:
    print(f"Error: {e}", flush=True)
