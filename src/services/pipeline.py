import os
import json
import asyncio
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from sentence_transformers import SentenceTransformer

from src.services.debounce_queue import FileEvent, INTAKE_QUEUE
from src.services.dedup          import should_process
from src.db.chroma_store         import write_document
from src.services.sync_buffer    import SYNC_BUFFER
from src.services.llm_gate       import call_llm_with_fallback
from src.utils.logger            import get_logger

log = get_logger("pipeline")

_EMBED_EXECUTOR = ThreadPoolExecutor(max_workers=3, thread_name_prefix="embedder")
_LLM_SEMAPHORE  = asyncio.Semaphore(4)
_MODEL = None
FILE_OFFSETS_PATH = Path("runtime/file_offsets.json")
SYNC_CURSOR_PATH = Path("src/services/last_sync_cursor.json")


def get_model():
    global _MODEL
    if _MODEL is None:
        log.info("Loading SentenceTransformer model...")
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        log.info("Model loaded successfully")
    return _MODEL


async def embed_text(text: str) -> list:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _EMBED_EXECUTOR,
        lambda: get_model().encode(text, normalize_embeddings=True).tolist(),
    )


def _get_file_offset(filepath: str) -> int:
    if not FILE_OFFSETS_PATH.exists():
        return 0
    try:
        data = json.loads(FILE_OFFSETS_PATH.read_text())
        return data.get(filepath, 0)
    except Exception:
        return 0


def _save_file_offset(filepath: str, offset: int) -> None:
    data = {}
    if FILE_OFFSETS_PATH.exists():
        try:
            data = json.loads(FILE_OFFSETS_PATH.read_text())
        except Exception:
            pass
    data[filepath] = offset
    FILE_OFFSETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FILE_OFFSETS_PATH.write_text(json.dumps(data))


def _read_new_lines_with_cursor(path: Path) -> str:
    path_str = str(path)
    if path.suffix not in [".jsonl", ".log"]:
        # Standard behavior for source code
        try:
            size = path.stat().st_size
            tail_bytes = 100000
            with open(path, "rb") as f:
                if size > tail_bytes:
                    f.seek(-tail_bytes, 2)
                return f.read().decode("utf-8", errors="replace")
        except Exception:
            log.error("File read failed", exc_info=True, extra={"extra": {"path": path_str}})
            return ""

    # Append-only behavior
    try:
        current_size = path.stat().st_size
        offset = _get_file_offset(path_str)

        if current_size < offset:
            offset = 0

        with open(path, "rb") as f:
            f.seek(offset)
            text = f.read().decode("utf-8", errors="replace")
            _save_file_offset(path_str, f.tell())
            return text
    except Exception:
        log.error("File read failed", exc_info=True, extra={"extra": {"path": path_str}})
        return ""


async def _process_single_chunk(event: FileEvent, text: str, is_transcript: bool) -> None:
    stage = "parse"
    doc_id = None
    text_hash = ""

    if is_transcript:
        try:
            data = json.loads(text)
            t = data.get("type")
            if t not in ["USER_INPUT", "PLANNER_RESPONSE"] or "content" not in data:
                return
            
            parts = os.path.normpath(str(event.path)).split(os.sep)
            try:
                brain_idx = parts.index("brain")
                conv_id = parts[brain_idx + 1]
            except ValueError:
                conv_id = "unknown"
            
            step_index = data.get("step_index", 0)
            doc_id = f"live_transcript_{conv_id}_{step_index}"

            if SYNC_CURSOR_PATH.exists():
                try:
                    synced_docs = json.loads(SYNC_CURSOR_PATH.read_text())
                    if doc_id in synced_docs:
                        log.info("Already synced metadata -- skipping", extra={"extra": {"doc_id": doc_id}})
                        return
                except Exception:
                    pass

            source_label = "Developer" if data.get('source') == "USER_EXPLICIT" else "MAGNeural Assistant"
            content = data.get('content', '')
            text = f"[{source_label}]: {content}"
        except Exception:
            return

    stage = "dedup"
    proceed, text_hash = await should_process(text, str(event.path))
    if not proceed:
        return  

    stage = "llm"
    async with _LLM_SEMAPHORE:
        insight = await call_llm_with_fallback(text)
    if insight is None:
        log.warning("LLM returned no insight -- skipping",
                    extra={"extra": {"path": str(event.path)}})
        return

    stage = "embed"
    embedding = await embed_text(insight)

    stage = "chroma_write"
    if not doc_id:
        doc_id = f"{event.path.stem}_{text_hash}"
    
    metadata = {
        "source":       str(event.path),
        "content_hash": text_hash,
        "mtime":        str(event.mtime),
        "ingested_at":  datetime.utcnow().isoformat(),
    }
    await write_document(doc_id, insight, embedding, metadata)

    stage = "sync_push"
    await SYNC_BUFFER.push({
        "chunk_id": doc_id,
        "content":   insight,
        "source_file": str(event.path),
        "hash":   text_hash,
    })

    log.info("Pipeline complete",
             extra={"extra": {"path": str(event.path), "doc_id": doc_id}})


async def process_event(event: FileEvent) -> None:
    stage = "init"
    try:
        log.info("Pipeline start",
                 extra={"extra": {"path": str(event.path), "stage": stage}})

        stage = "read"
        text = _read_new_lines_with_cursor(event.path)
        if not text.strip():
            log.info("Empty diff -- skipping", extra={"extra": {"path": str(event.path)}})
            return

        if event.path.suffix == ".jsonl":
            lines = [l for l in text.split("\n") if l.strip()]
            for line in lines:
                await _process_single_chunk(event, line, is_transcript=True)
        else:
            await _process_single_chunk(event, text, is_transcript=False)

    except Exception:
        log.error("Pipeline failed",
                  exc_info=True,
                  extra={"extra": {"path": str(event.path), "stage": stage}})


async def consumer_loop() -> None:
    log.info("Consumer loop started")
    while True:
        event = await INTAKE_QUEUE.get()
        asyncio.ensure_future(process_event(event))
        INTAKE_QUEUE.task_done()
