import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
import chromadb
from chromadb.utils import embedding_functions

class VectorStore:
    def __init__(self, persist_directory="./chroma_db"):
        self.persist_directory = persist_directory
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        
        self.collection = self.client.get_or_create_collection(
            name="magneural_memory",
            embedding_function=self.embedding_fn
        )

    def upsert_memory(self, text: str, metadata: dict, doc_id: str):
        """Upsert a memory chunk. Safe to call on existing IDs (updates instead of crashing)."""
        self.collection.upsert(
            documents=[text],
            metadatas=[metadata],
            ids=[doc_id]
        )

    # Keep legacy add_memory as an alias for backward compat during migration
    def add_memory(self, text: str, metadata: dict, doc_id: str):
        self.upsert_memory(text, metadata, doc_id)

    def embed_text(self, text: str) -> list:
        """Generate an embedding vector for the given text. Returns a list of floats (384-dim)."""
        return self.embedding_fn([text])[0]

    def hybrid_search(self, query: str, n_results: int = 5, where: dict = None, 
                      date_from: str = None, date_to: str = None):
        """
        Hybrid search: vector similarity + metadata filters.
        
        Args:
            query: The search text (will be embedded automatically by ChromaDB)
            n_results: Max results to return
            where: ChromaDB metadata filter dict, e.g. {"module": "Call Audit Engine"}
            date_from: ISO date string for file_mtime lower bound (inclusive)
            date_to: ISO date string for file_mtime upper bound (inclusive)
        
        Returns:
            ChromaDB query results dict with documents, metadatas, distances, ids
        """
        # Build compound where filter
        conditions = []
        
        if where:
            # If caller passed a simple dict like {"module": "X"}, convert to conditions
            for key, value in where.items():
                conditions.append({key: {"$eq": value}})
        
        if date_from:
            conditions.append({"file_mtime": {"$gte": date_from}})
        
        if date_to:
            conditions.append({"file_mtime": {"$lte": date_to}})
        
        # Build the final where clause
        final_where = None
        if len(conditions) == 1:
            final_where = conditions[0]
        elif len(conditions) > 1:
            final_where = {"$and": conditions}
        
        kwargs = {
            "query_texts": [query],
            "n_results": n_results
        }
        if final_where:
            kwargs["where"] = final_where
            
        try:
            return self.collection.query(**kwargs)
        except Exception as e:
            # If the filtered search fails (e.g., no matching metadata keys yet),
            # fall back to pure semantic search
            print(f"[ChromaDB] Filtered search failed ({e}), falling back to pure semantic search")
            return self.collection.query(query_texts=[query], n_results=n_results)

    def search(self, query: str, n_results: int = 5, where: dict = None):
        """Legacy search method — delegates to hybrid_search for backward compat."""
        return self.hybrid_search(query=query, n_results=n_results, where=where)
        
    def get_all_nodes(self, include_embeddings=False):
        includes = ['metadatas', 'documents']
        if include_embeddings:
            includes.append('embeddings')
        return self.collection.get(include=includes)

    def get_all_ids(self) -> list:
        """Return all document IDs in the collection."""
        result = self.collection.get(include=[])
        return result.get("ids", [])

    def get_by_ids(self, ids: list, include_embeddings=True):
        """Fetch specific documents by their IDs, optionally with embeddings."""
        includes = ['metadatas', 'documents']
        if include_embeddings:
            includes.append('embeddings')
        return self.collection.get(ids=ids, include=includes)

vector_db = VectorStore()
