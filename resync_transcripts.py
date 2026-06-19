import os
import glob
import json
import datetime
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load env variables so Groq/Supabase works
load_dotenv()

pid_file = Path("runtime/daemon.pid")
if pid_file.exists():
    try:
        import psutil
        pid = int(pid_file.read_text().strip())
        if psutil.pid_exists(pid):
            print(f"[ABORT] Daemon is running on PID {pid}. "
                  "Stop the daemon before running resync to avoid SQLite lock collisions.")
            sys.exit(1)
    except Exception:
        pass

from src.db.chroma_store import vector_db
from src.services.sync_worker import push_to_cloud
from src.services.telemetry_daemon import update_magneural_core

def resync_all_transcripts():
    brain_dir = r"C:\Users\LENOVO\.gemini\antigravity-ide\brain"
    
    # Find all transcript.jsonl files
    pattern = os.path.join(brain_dir, "*", ".system_generated", "logs", "transcript.jsonl")
    transcript_files = glob.glob(pattern)
    
    print(f"Found {len(transcript_files)} transcript files to resync.")
    count = 0
    
    for file_path in transcript_files:
        print(f"\nResyncing: {file_path}")
        batch_queue = []
        
        # Extract conversation ID
        parts = os.path.normpath(file_path).split(os.sep)
        try:
            brain_idx = parts.index("brain")
            conv_id = parts[brain_idx + 1]
        except (ValueError, IndexError):
            conv_id = "unknown"
            
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                        
                    try:
                        data = json.loads(line)
                        t = data.get('type')
                        
                        # Process only USER_INPUT or PLANNER_RESPONSE (the logic in IDETranscriptHandler)
                        if t in ['USER_INPUT', 'PLANNER_RESPONSE'] and 'content' in data:
                            source_label = "Developer" if data.get('source') == "USER_EXPLICIT" else "MAGNeural Assistant"
                            content = data.get('content', '')
                            if content:
                                text_chunk = f"[{source_label}]: {content}"
                                
                                # Deterministic doc_id
                                step_index = data.get('step_index', 0)
                                msg_created_at = data.get('created_at')
                                if not msg_created_at:
                                    msg_created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
                                    
                                doc_id = f"live_transcript_{conv_id}_{step_index}"
                                metadata = {
                                    "source": f"IDE Transcript Session (Live) - {conv_id}",
                                    "type": "structural_insight",
                                    "module": "IDE Conversation Context",
                                    "file_mtime": msg_created_at
                                }
                                
                                # Add to batch queue instead of immediate push
                                batch_queue.append({
                                    "doc_id": doc_id,
                                    "text_chunk": text_chunk,
                                    "metadata": metadata
                                })
                                count += 1
                                
                                # Process in batches of 50
                                if len(batch_queue) >= 50:
                                    try:
                                        print(f"Pushing batch of {len(batch_queue)} chunks...")
                                        for item in batch_queue:
                                            # 1. Upsert local
                                            vector_db.upsert_memory(
                                                text=item["text_chunk"],
                                                metadata=item["metadata"],
                                                doc_id=item["doc_id"]
                                            )
                                            # 2. Upsert cloud
                                            embedding = vector_db.embed_text(item["text_chunk"])
                                            push_to_cloud(
                                                chunk_id=item["doc_id"],
                                                content=item["text_chunk"],
                                                metadata=item["metadata"],
                                                embedding=list(embedding) if not isinstance(embedding, list) else embedding
                                            )
                                            # 3. Update Markdown Pointer map
                                            update_magneural_core("IDE Conversation Context", item["doc_id"], item["text_chunk"])
                                        batch_queue.clear()
                                    except Exception as batch_err:
                                        print(f"\n==========================================")
                                        print(f"[CRITICAL SIGNAL] SYNC BATCH CRASHED!")
                                        print(f"Error Details: {batch_err}")
                                        print(f"==========================================\n")
                                        raise
                    except Exception as e:
                        print(f"Error parsing a line in {file_path}: {e}")
                        
                # Flush remaining batch
                if batch_queue:
                    try:
                        print(f"Pushing final batch of {len(batch_queue)} chunks for this file...")
                        for item in batch_queue:
                            vector_db.upsert_memory(text=item["text_chunk"], metadata=item["metadata"], doc_id=item["doc_id"])
                            embedding = vector_db.embed_text(item["text_chunk"])
                            push_to_cloud(
                                chunk_id=item["doc_id"],
                                content=item["text_chunk"],
                                metadata=item["metadata"],
                                embedding=list(embedding) if not isinstance(embedding, list) else embedding
                            )
                            update_magneural_core("IDE Conversation Context", item["doc_id"], item["text_chunk"])
                        batch_queue.clear()
                    except Exception as batch_err:
                        print(f"\n==========================================")
                        print(f"[CRITICAL SIGNAL] SYNC FINAL BATCH CRASHED!")
                        print(f"Error Details: {batch_err}")
                        print(f"==========================================\n")
                        raise
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            
    print(f"\nResync complete. Total transcript chunks updated: {count}")

if __name__ == "__main__":
    resync_all_transcripts()
