import time
import os
import json
import datetime
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import threading
from src.services.brain_engine import brain_engine
from src.db.chroma_store import vector_db
from src.services.sync_worker import push_to_cloud, start_sync_worker

# --- Extension Whitelists (single source of truth) ---
TEXT_EXTENSIONS = ('.js', '.py', '.md', '.ts', '.html', '.css', '.ps1', '.bat', '.sh')
BINARY_EXTENSIONS = ('.pptx', '.png', '.jpg', '.jpeg', '.pdf', '.zip', '.xlsx', '.docx')
ALL_SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS + BINARY_EXTENSIONS
IGNORED_PATTERNS = ['node_modules', '.git', 'venv', '__pycache__', '.next']

class WorkspaceTelemetryHandler(FileSystemEventHandler):
    def __init__(self):
        self.debounce_timers = {}
        self.DEBOUNCE_DELAY = 15.0 # Seconds

    def process_file(self, file_path):
        # Normalize path for consistent keying on Windows
        file_path = os.path.normpath(file_path)
        
        # Guard: file may have been deleted between event and debounce firing
        if not os.path.exists(file_path):
            print(f"Skipping (file no longer exists): {file_path}")
            return
        
        print(f"Processing telemetry from {file_path}")
        try:
            file_mtime = os.path.getmtime(file_path)
            dt_str = datetime.datetime.fromtimestamp(file_mtime, datetime.timezone.utc).isoformat()
            
            ext = os.path.splitext(file_path)[1].lower()
            
            # --- Binary file: log metadata only (no text extraction) ---
            if ext in BINARY_EXTENSIONS:
                file_size = os.path.getsize(file_path)
                filename = os.path.basename(file_path)
                parent_dir = os.path.basename(os.path.dirname(file_path))
                
                # Synthetic document content to enable semantic retrieval
                chunk_content = (
                    f"Binary asset detected: {filename}\n"
                    f"Path: {file_path}\n"
                    f"Parent folder: {parent_dir}\n"
                    f"Extension: {ext}\n"
                    f"Size: {file_size} bytes\n"
                    f"Last Modified: {dt_str}"
                )
                
                chunk_id = f"{file_path}_binary"
                metadata = {
                    "source": file_path,
                    "type": "structural_insight",
                    "module": "Asset Index",
                    "file_mtime": dt_str,
                    "file_size": str(file_size),
                    "extension": ext
                }
                
                # 1. Upsert to local ChromaDB
                vector_db.upsert_memory(
                    text=chunk_content,
                    metadata=metadata,
                    doc_id=chunk_id
                )
                print(f"Logged binary asset: {chunk_id}")
                
                # 2. Immediate cloud push
                embedding = vector_db.embed_text(chunk_content)
                push_to_cloud(
                    chunk_id=chunk_id,
                    content=chunk_content,
                    metadata=metadata,
                    embedding=list(embedding) if not isinstance(embedding, list) else embedding
                )
                return
            
            # --- Text file: full content processing via Brain Engine ---
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Send to Core Engine evaluation
            insights = brain_engine.process_telemetry(content, source=file_path)
            
            # Commit valid structural insights to ChromaDB + immediate cloud push
            for insight in insights:
                chunk_id = insight["id"]
                chunk_content = insight["content"]
                metadata = insight["metadata"]
                metadata["file_mtime"] = dt_str
                
                # 1. Upsert to local ChromaDB (primary store)
                vector_db.upsert_memory(
                    text=chunk_content,
                    metadata=metadata,
                    doc_id=chunk_id
                )
                print(f"Stored Structural Insight: {chunk_id}")
                
                # 2. Immediate async push to Supabase (cloud backup)
                embedding = vector_db.embed_text(chunk_content)
                push_to_cloud(
                    chunk_id=chunk_id,
                    content=chunk_content,
                    metadata=metadata,
                    embedding=list(embedding) if not isinstance(embedding, list) else embedding
                )
                
        except Exception as e:
            print(f"Failed to process {file_path}: {e}")

    def on_modified(self, event):
        if event.is_directory or not event.src_path.lower().endswith(ALL_SUPPORTED_EXTENSIONS):
            return
            
        # IGNORE heavy/generated directories to prevent thread exhaustion and API rate limits
        if any(ignored in event.src_path for ignored in IGNORED_PATTERNS):
            return
            
        file_path = event.src_path
        
        # Debounce logic
        if file_path in self.debounce_timers:
            self.debounce_timers[file_path].cancel()
            
        timer = threading.Timer(self.DEBOUNCE_DELAY, self.process_file, args=[file_path])
        timer.start()
        self.debounce_timers[file_path] = timer

def update_magneural_core(module_name, reference_id, preview_text=""):
    core_path = r"C:\Users\LENOVO\Documents\AI POC\magneural_core.md"
    pointers = {}
    
    # Read existing map
    if os.path.exists(core_path):
        with open(core_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            current_module = None
            for line in lines:
                if line.startswith("## @vector_group: "):
                    current_module = line.replace("## @vector_group: ", "").strip()
                    if current_module not in pointers:
                        pointers[current_module] = []
                elif line.startswith("- ") and current_module:
                    pointers[current_module].append(line.replace("- ", "").strip())
                    
    # Add new pointer
    if module_name not in pointers:
        pointers[module_name] = []
        
    preview = preview_text[:60].replace('\n', ' ')
    pointer_entry = f"`{reference_id}` | preview: {preview}..."
    pointers[module_name].append(pointer_entry)
    
    # Prune to keep it small (max 5 items per module)
    for mod in pointers:
        if len(pointers[mod]) > 5:
            pointers[mod] = pointers[mod][-5:]
            
    # Write semantic map
    with open(core_path, 'w', encoding='utf-8') as f:
        f.write("# MAGNeural Core Context (Semantic Pointer Map)\n")
        f.write("> **System Directive:** This is an index of deep memory. If you need context on these topics, execute a RAG query against Supabase using the associated `@vector_group` or `ref_id`.\n\n")
        
        for mod, refs in pointers.items():
            f.write(f"## @vector_group: {mod}\n")
            for r in refs:
                f.write(f"- {r}\n")
            f.write("\n")

class IDETranscriptHandler(FileSystemEventHandler):
    def __init__(self):
        self.cursors = {}

    def on_modified(self, event):
        if event.is_directory or not event.src_path.endswith('transcript.jsonl'):
            return
            
        file_path = event.src_path
        
        # Extract conversation ID from path
        parts = os.path.normpath(file_path).split(os.sep)
        try:
            brain_idx = parts.index("brain")
            conv_id = parts[brain_idx + 1]
        except (ValueError, IndexError):
            conv_id = "unknown"
            
        # Initialize cursor
        if file_path not in self.cursors:
            try:
                size = os.path.getsize(file_path)
                if size < 5000:
                    self.cursors[file_path] = 0
                else:
                    self.cursors[file_path] = size
            except Exception:
                self.cursors[file_path] = 0
                
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                f.seek(self.cursors[file_path])
                while True:
                    line = f.readline()
                    if not line:
                        break
                    
                    try:
                        data = json.loads(line)
                        t = data.get('type')
                        if t in ['USER_INPUT', 'PLANNER_RESPONSE'] and 'content' in data:
                            source_label = "Developer" if data.get('source') == "USER_EXPLICIT" else "MAGNeural Assistant"
                            content = data.get('content', '')
                            if content:
                                text_chunk = f"[{source_label}]: {content}"
                                
                                # Use deterministic doc_id and original message timestamp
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
                                
                                # 1. Upsert to local ChromaDB
                                vector_db.upsert_memory(
                                    text=text_chunk,
                                    metadata=metadata,
                                    doc_id=doc_id
                                )
                                print(f"Live IDE Memory Captured: {doc_id} with time {msg_created_at}")
                                
                                # 2. Immediate cloud push
                                embedding = vector_db.embed_text(text_chunk)
                                push_to_cloud(
                                    chunk_id=doc_id,
                                    content=text_chunk,
                                    metadata=metadata,
                                    embedding=list(embedding) if not isinstance(embedding, list) else embedding
                                )
                                
                                # Push to local MD file so new chats can read it
                                update_magneural_core("IDE Conversation Context", doc_id, text_chunk)
                    except Exception:
                        pass
                # Update cursor
                self.cursors[file_path] = f.tell()
        except Exception as e:
            print("Error tailing transcript:", e)

# --- Startup Backfill Scan ---
STARTUP_SCAN_CAP = 200  # Max files to process on startup to avoid API overload

def run_startup_scan(workspace_paths: list):
    """Walk watched directories and ingest any files that were created/modified
    while the daemon was offline. Compares disk mtime against the latest
    file_mtime stored in ChromaDB to decide what needs processing."""
    print("[Startup Scan] Running baseline scan to catch offline modifications...")
    try:
        # Build a lookup of already-indexed file -> latest mtime from ChromaDB
        all_nodes = vector_db.get_all_nodes(include_embeddings=False)
        indexed_files = {}  # normalized_path -> latest mtime ISO string
        metadatas = all_nodes.get("metadatas") or []
        for meta in metadatas:
            if not meta:
                continue
            source = meta.get("source")
            mtime_str = meta.get("file_mtime")
            if source and mtime_str:
                norm_source = os.path.normpath(source)
                if norm_source not in indexed_files or mtime_str > indexed_files[norm_source]:
                    indexed_files[norm_source] = mtime_str
        
        print(f"[Startup Scan] {len(indexed_files)} files already indexed in ChromaDB.")
        
        handler = WorkspaceTelemetryHandler()
        candidates = []
        
        for path in workspace_paths:
            if not os.path.exists(path):
                continue
            for root, dirs, files in os.walk(path):
                # Prune ignored directories in-place for efficiency
                dirs[:] = [d for d in dirs if not any(ig in d for ig in IGNORED_PATTERNS)]
                for file in files:
                    ext = os.path.splitext(file)[1].lower()
                    if ext not in ALL_SUPPORTED_EXTENSIONS:
                        continue
                    file_path = os.path.normpath(os.path.join(root, file))
                    if any(ig in file_path for ig in IGNORED_PATTERNS):
                        continue
                    candidates.append(file_path)
        
        print(f"[Startup Scan] {len(candidates)} candidate files found on disk.")
        
        updated_count = 0
        for file_path in candidates:
            if updated_count >= STARTUP_SCAN_CAP:
                print(f"[Startup Scan] Reached cap of {STARTUP_SCAN_CAP} files. Remaining will be caught next restart.")
                break
            try:
                file_mtime = os.path.getmtime(file_path)
                dt_str = datetime.datetime.fromtimestamp(file_mtime, datetime.timezone.utc).isoformat()
                
                # Process only if file is new or its mtime has changed
                if file_path not in indexed_files or dt_str != indexed_files[file_path]:
                    print(f"[Startup Scan] New/modified -> {file_path}")
                    handler.process_file(file_path)
                    updated_count += 1
            except Exception as e:
                print(f"[Startup Scan] Error checking {file_path}: {e}")
        
        print(f"[Startup Scan] Complete. Processed {updated_count} new/modified files.")
    except Exception as e:
        print(f"[Startup Scan] Failed: {e}")


def start_daemon(workspace_paths: list):
    print(f"Starting MAGNeural Telemetry Daemon on: {workspace_paths}")
    
    # 1. Run baseline scan to backfill anything missed while offline
    run_startup_scan(workspace_paths)
    
    observer = Observer()
    
    # Watch workspace files
    workspace_handler = WorkspaceTelemetryHandler()
    for path in workspace_paths:
        if os.path.exists(path):
            print(f"Watching workspace path: {path}")
            observer.schedule(workspace_handler, path, recursive=True)
        else:
            print(f"Workspace path not found: {path}")
    
    # Watch IDE transcripts across ALL chats
    brain_dir = r"C:\Users\LENOVO\.gemini\antigravity-ide\brain"
    if os.path.exists(brain_dir):
        print(f"Watching IDE Brain directory for new chats: {brain_dir}")
        transcript_handler = IDETranscriptHandler()
        observer.schedule(transcript_handler, brain_dir, recursive=True)
        # Also watch the brain dir for generated .md artifacts using the workspace handler
        observer.schedule(workspace_handler, brain_dir, recursive=True)
        
    # Start the fallback sweep worker (safety net)
    start_sync_worker()
    
    observer.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

if __name__ == "__main__":
    # Monitor the parent directory by default
    start_daemon(["..", r"C:\Users\LENOVO\Documents\Codex"])
