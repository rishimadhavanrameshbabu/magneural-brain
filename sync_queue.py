import threading
import time
import os
from supabase import create_client, Client
from vector_store import vector_db

class CloudSyncQueue:
    def __init__(self, sync_interval: int = 60):
        self.sync_interval = sync_interval
        self.running = False
        
        # Initialize Supabase client
        self.url = os.environ.get("SUPABASE_URL", "https://zyszddagbcddyksuiouc.supabase.co")
        self.key = os.environ.get("SUPABASE_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Inp5c3pkZGFnYmNkZHlrc3Vpb3VjIiwicm9sZSI6ImFub24iLCJpYXQiOjE3Nzk5NTU4NzAsImV4cCI6MjA5NTUzMTg3MH0.jeuRI62ePyoKzwIVLunaBs4Z2yEyCQQ45unKCGs5k4s")
        try:
            self.supabase: Client = create_client(self.url, self.key)
            self.configured = True
        except Exception as e:
            print("Supabase client not configured correctly:", e)
            self.configured = False
        
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._sync_loop, daemon=True)
        self.thread.start()
        print("Cloud Sync Queue started in background.")

    def _sync_loop(self):
        while self.running:
            time.sleep(self.sync_interval)
            if self.configured:
                self._push_to_supabase()
            
    def _push_to_supabase(self):
        print("[Cloud Sync] Checking for unsynced local vectors...")
        try:
            # Get all nodes from ChromaDB
            data = vector_db.get_all_nodes(include_embeddings=True)
            docs = data.get('documents', [])
            metas = data.get('metadatas', [])
            ids = data.get('ids', [])
            embeddings = data.get('embeddings', [])
            
            if not ids:
                return
                
            # Naive sync: push everything (in production, track a 'synced' boolean)
            for i in range(len(ids)):
                record = {
                    "id": ids[i],
                    "content": docs[i],
                    "metadata": metas[i],
                    "embedding": embeddings[i] if embeddings and i < len(embeddings) else None
                }
                # Insert into supabase
                self.supabase.table('magneural_memory').upsert(record).execute()
            print(f"[Cloud Sync] Synced {len(ids)} records to Supabase pgvector.")
            
        except Exception as e:
            print(f"[Cloud Sync] Failed to sync to Supabase: {e}")

sync_queue = CloudSyncQueue()

if __name__ == "__main__":
    sync_queue.start()
    time.sleep(300)
