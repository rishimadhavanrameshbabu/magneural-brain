import os
import chromadb
from chromadb.utils import embedding_functions

class VectorStore:
    def __init__(self, persist_directory="./chroma_db"):
        self.persist_directory = persist_directory
        # Initialize local ChromaDB client
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        
        # Use local all-MiniLM-L6-v2 embeddings (384 dimensions)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        
        # Create or get collection
        self.collection = self.client.get_or_create_collection(
            name="magneural_memory",
            embedding_function=self.embedding_fn
        )

    def add_memory(self, text: str, metadata: dict, doc_id: str):
        self.collection.add(
            documents=[text],
            metadatas=[metadata],
            ids=[doc_id]
        )

    def search(self, query: str, n_results: int = 5):
        return self.collection.query(
            query_texts=[query],
            n_results=n_results
        )
        
    def get_all_nodes(self, include_embeddings=False):
        includes = ['metadatas', 'documents']
        if include_embeddings:
            includes.append('embeddings')
        return self.collection.get(include=includes)

vector_db = VectorStore()
