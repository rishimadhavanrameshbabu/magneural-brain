import json
import os
# pyrefly: ignore [missing-import]
from langchain.text_splitter import RecursiveCharacterTextSplitter
from src.db.chroma_store import vector_db

transcript_path = r"C:\Users\LENOVO\.gemini\antigravity-ide\brain\2a0b02f1-ea3e-4ac2-b9b0-b6f52785368b\.system_generated\logs\transcript.jsonl"

def parse_transcript():
    conversation_text = ""
    if not os.path.exists(transcript_path):
        print(f"Transcript not found at {transcript_path}")
        return ""
        
    with open(transcript_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
                t = data.get('type')
                if t in ['USER_INPUT', 'PLANNER_RESPONSE'] and 'content' in data:
                    source_label = "Developer" if data.get('source') == "USER_EXPLICIT" else "MAGNeural Assistant"
                    content = data.get('content', '')
                    if content:
                        conversation_text += f"[{source_label}]: {content}\n\n"
            except Exception as e:
                pass
    return conversation_text

def ingest():
    text = parse_transcript()
    if not text:
        print("No transcript data found.")
        return
        
    print(f"Loaded {len(text)} characters from our IDE transcript.")
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)
    
    print(f"Split into {len(chunks)} chunks. Ingesting into Brain...")
    
    # We bypass the Groq gatekeeper here because you explicitly requested 
    # the entire IDE conversation to be injected directly into the Brain map.
    for i, chunk in enumerate(chunks):
        vector_db.add_memory(
            text=chunk,
            metadata={
                "source": "IDE Transcript Session",
                "type": "structural_insight",
                "module": "IDE Conversation Context"
            },
            doc_id=f"ide_transcript_v1_{i}"
        )
    print("Successfully ingested the entire IDE conversation transcript into ChromaDB!")

if __name__ == "__main__":
    ingest()
