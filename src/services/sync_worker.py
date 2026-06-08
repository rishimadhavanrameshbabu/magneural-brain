import time
import os
import json
import datetime
import threading
from dotenv import load_dotenv
from supabase import create_client, Client
from src.db.chroma_store import vector_db

# Load environment variables
load_dotenv()
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if SUPABASE_URL and SUPABASE_KEY:
    supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
else:
    supabase = None

SYNC_CURSOR_FILE = os.path.join(os.path.dirname(__file__), "last_sync_cursor.json")
SWEEP_INTERVAL = 10 * 60  # 10 minutes

# In-memory queue for failed immediate pushes
_failed_queue = set()
_failed_queue_lock = threading.Lock()

def load_synced_ids():
    if os.path.exists(SYNC_CURSOR_FILE):
        try:
            with open(SYNC_CURSOR_FILE, "r") as f:
                return set(json.load(f))
        except:
            return set()
    return set()

def save_synced_ids(synced_ids):
    with open(SYNC_CURSOR_FILE, "w") as f:
        json.dump(list(synced_ids), f)


def _build_supabase_record(chunk_id: str, content: str, metadata: dict, embedding: list):
    """Build a Supabase-ready record dict from a ChromaDB chunk."""
    record = {
        "chunk_id": chunk_id,
        "content": content,
        "embedding": embedding,
        "context_type": metadata.get("type", "telemetry"),
        "semantic_module": metadata.get("module", "Uncategorized"),
        "source_file": metadata.get("source", "unknown"),
        "tags": [metadata.get("source", "unknown")]
    }
    if "file_mtime" in metadata and metadata["file_mtime"]:
        record["created_at"] = metadata["file_mtime"]
    else:
        record["created_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    return record


def push_to_cloud(chunk_id: str, content: str, metadata: dict, embedding: list):
    """
    Immediate, non-blocking push of a single chunk to Supabase.
    Called right after every successful ChromaDB upsert.
    On failure, queues the chunk_id for the fallback sweep.
    """
    if not supabase:
        return
    
    def _push():
        try:
            record = _build_supabase_record(chunk_id, content, metadata, embedding)
            supabase.table("worklogs").upsert(record, on_conflict="chunk_id").execute()
            
            # Mark as synced
            synced_ids = load_synced_ids()
            synced_ids.add(chunk_id)
            save_synced_ids(synced_ids)
            
            print(f"[Sync] Immediate push succeeded: {chunk_id}")
        except Exception as e:
            print(f"[Sync] Immediate push failed for {chunk_id}: {e}")
            with _failed_queue_lock:
                _failed_queue.add(chunk_id)
    
    t = threading.Thread(target=_push, daemon=True)
    t.start()


def sweep_loop():
    """
    Fallback sweep: runs every SWEEP_INTERVAL minutes.
    Catches any ChromaDB entries that failed immediate sync or were missed.
    """
    if not supabase:
        print("[Sweep] Missing Supabase credentials. Sweep disabled.")
        return
        
    print(f"[Sweep] Started. Fallback sweep every {SWEEP_INTERVAL // 60} minutes.")
    
    while True:
        time.sleep(SWEEP_INTERVAL)
        try:
            synced_ids = load_synced_ids()
            
            # Get all IDs from ChromaDB
            all_chroma_ids = vector_db.get_all_ids()
            
            # Find unsynced: either never synced or in the failed queue
            with _failed_queue_lock:
                retry_ids = list(_failed_queue)
                _failed_queue.clear()
            
            unsynced_ids = [cid for cid in all_chroma_ids if cid not in synced_ids]
            # Merge with retry queue, deduplicate
            all_to_sync = list(set(unsynced_ids + retry_ids))
            
            if not all_to_sync:
                continue
            
            print(f"[Sweep] Found {len(all_to_sync)} unsynced records. Catching up...")
            
            # Fetch from ChromaDB with embeddings
            batch_size = 50
            total_synced = 0
            
            for i in range(0, len(all_to_sync), batch_size):
                batch_ids = all_to_sync[i:i + batch_size]
                results = vector_db.get_by_ids(batch_ids, include_embeddings=False)
                
                ids = results.get("ids", [])
                documents = results.get("documents", [])
                metadatas = results.get("metadatas", [])
                embeddings = results.get("embeddings", [])
                
                records = []
                batch_chunk_ids = []
                
                for j in range(len(ids)):
                    doc_id = ids[j]
                    content = documents[j]
                    metadata = metadatas[j] or {}
                    embedding = embeddings[j] if embeddings and j < len(embeddings) else None
                    
                    if embedding is None:
                        # Re-embed if ChromaDB didn't return an embedding
                        embedding = vector_db.embed_text(content)
                    
                    record = _build_supabase_record(doc_id, content, metadata, 
                                                     list(embedding) if not isinstance(embedding, list) else embedding)
                    records.append(record)
                    batch_chunk_ids.append(doc_id)
                
                if records:
                    try:
                        supabase.table("worklogs").upsert(records, on_conflict="chunk_id").execute()
                        synced_ids.update(batch_chunk_ids)
                        total_synced += len(records)
                    except Exception as e:
                        print(f"[Sweep] Batch upsert failed: {e}")
                        # Re-queue the failed IDs
                        with _failed_queue_lock:
                            _failed_queue.update(batch_chunk_ids)
            
            if total_synced > 0:
                save_synced_ids(synced_ids)
                print(f"[Sweep] Successfully caught up {total_synced} records.")
                    
        except Exception as e:
            print(f"[Sweep] Error during sweep: {e}")


def start_sync_worker():
    """Start the fallback sweep loop in a background thread."""
    t = threading.Thread(target=sweep_loop, daemon=True)
    t.start()
    return t

if __name__ == "__main__":
    sweep_loop()
