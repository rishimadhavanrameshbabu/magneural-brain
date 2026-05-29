import time
import os
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import threading
from core_engine import brain_engine
from vector_store import vector_db

class WorkspaceTelemetryHandler(FileSystemEventHandler):
    def __init__(self):
        self.debounce_timers = {}
        self.DEBOUNCE_DELAY = 15.0 # Seconds (shortened from 15m for testing)

    def process_file(self, file_path):
        print(f"Processing telemetry from {file_path}")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Send to Core Engine evaluation
            insights = brain_engine.process_telemetry(content, source=file_path)
            
            # Commit valid structural insights to ChromaDB
            for insight in insights:
                vector_db.add_memory(
                    text=insight["content"],
                    metadata=insight["metadata"],
                    doc_id=insight["id"]
                )
                print(f"Stored Structural Insight: {insight['id']}")
                
        except Exception as e:
            print(f"Failed to process {file_path}: {e}")

    def on_modified(self, event):
        if event.is_directory or not event.src_path.endswith(('.js', '.py', '.md', '.ts', '.html', '.css')):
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
                                doc_id = f"live_transcript_{int(time.time()*1000)}"
                                vector_db.add_memory(
                                    text=text_chunk,
                                    metadata={
                                        "source": "IDE Transcript Session (Live)",
                                        "type": "structural_insight",
                                        "module": "IDE Conversation Context"
                                    },
                                    doc_id=doc_id
                                )
                                print(f"Live IDE Memory Captured from chat log: {doc_id}")
                                # Push to local MD file so new chats can read it
                                update_magneural_core("IDE Conversation Context", doc_id, text_chunk)
                    except Exception:
                        pass
                # Update cursor
                self.cursors[file_path] = f.tell()
        except Exception as e:
            print("Error tailing transcript:", e)

def start_daemon(workspace_path: str):
    print(f"Starting MAGNeural Telemetry Daemon on: {workspace_path}")
    
    observer = Observer()
    
    # Watch workspace files
    workspace_handler = WorkspaceTelemetryHandler()
    observer.schedule(workspace_handler, workspace_path, recursive=True)
    
    # Watch IDE transcripts across ALL chats
    brain_dir = r"C:\Users\LENOVO\.gemini\antigravity-ide\brain"
    if os.path.exists(brain_dir):
        print(f"Watching IDE Brain directory for new chats: {brain_dir}")
        transcript_handler = IDETranscriptHandler()
        observer.schedule(transcript_handler, brain_dir, recursive=True)
        
    observer.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

if __name__ == "__main__":
    # Monitor the parent directory by default
    start_daemon("..")
