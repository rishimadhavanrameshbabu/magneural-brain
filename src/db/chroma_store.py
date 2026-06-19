import asyncio
import hashlib
import chromadb
from chromadb.config import Settings
from src.utils.logger import get_logger

log = get_logger("chroma")

_CLIENT = None
_COLLECTION = None
_WRITE_LOCK: asyncio.Lock | None = None

def init_chroma(persist_dir: str, collection_name: str) -> None:
    global _CLIENT, _COLLECTION, _WRITE_LOCK
    if _CLIENT is not None:
        return

    _CLIENT = chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    _COLLECTION = _CLIENT.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    _WRITE_LOCK = asyncio.Lock()
    log.info("ChromaDB initialised",
             extra={"extra": {"dir": persist_dir, "collection": collection_name}})

async def write_document(doc_id: str, text: str, embedding: list, metadata: dict) -> None:
    assert _WRITE_LOCK is not None, "init_chroma() must be called before write_document()"
    async with _WRITE_LOCK:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _sync_upsert, doc_id, text, embedding, metadata)
    log.info("Document written to ChromaDB", extra={"extra": {"doc_id": doc_id}})

def _sync_upsert(doc_id: str, text: str, embedding: list, metadata: dict) -> None:
    _COLLECTION.upsert(
        ids=[doc_id],
        documents=[text],
        embeddings=[embedding],
        metadatas=[metadata],
    )

def content_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]

def is_duplicate(text_hash: str) -> bool:
    results = _COLLECTION.get(where={"content_hash": {"$eq": text_hash}}, limit=1)
    return len(results["ids"]) > 0

# For backwards compatibility with API routers that expect vector_db
class VectorStoreFacade:
    def hybrid_search(self, query: str, n_results: int = 5, date_from: str = None, date_to: str = None):
        conditions = []
        if date_from:
            conditions.append({"mtime": {"$gte": date_from}})
        if date_to:
            conditions.append({"mtime": {"$lte": date_to}})
            
        final_where = None
        if len(conditions) == 1:
            final_where = conditions[0]
        elif len(conditions) > 1:
            final_where = {"$and": conditions}
            
        kwargs = {"query_texts": [query], "n_results": n_results}
        if final_where:
            kwargs["where"] = final_where
            
        try:
            return _COLLECTION.query(**kwargs)
        except Exception:
            return _COLLECTION.query(query_texts=[query], n_results=n_results)
            
    def get_all_nodes(self, include_embeddings=False):
        includes = ['metadatas', 'documents']
        if include_embeddings:
            includes.append('embeddings')
        return _COLLECTION.get(include=includes)

vector_db = VectorStoreFacade()
