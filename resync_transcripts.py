import os
import glob
import json
import datetime
from dotenv import load_dotenv

# Load env variables so Groq/Supabase works
load_dotenv()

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
                                
                                # 1. Upsert local
                                vector_db.upsert_memory(
                                    text=text_chunk,
                                    metadata=metadata,
                                    doc_id=doc_id
                                )
                                print(f"Resynced IDE Memory: {doc_id} | time: {msg_created_at}")
                                count += 1
                                
                                # 2. Upsert cloud
                                embedding = vector_db.embed_text(text_chunk)
                                push_to_cloud(
                                    chunk_id=doc_id,
                                    content=text_chunk,
                                    metadata=metadata,
                                    embedding=list(embedding) if not isinstance(embedding, list) else embedding
                                )
                                
                                # 3. Update Markdown Pointer map
                                update_magneural_core("IDE Conversation Context", doc_id, text_chunk)
                    except Exception as e:
                        print(f"Error parsing a line in {file_path}: {e}")
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            
    print(f"\nResync complete. Total transcript chunks updated: {count}")

if __name__ == "__main__":
    resync_all_transcripts()
