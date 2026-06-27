# vector_store.py
import uuid
from typing import List, Dict, Any
import chromadb
from sentence_transformers import SentenceTransformer

class VectorStoreManager:
    def __init__(self, collection_name: str = "document_rag_collection"):
        """
        Initializes the local sentence-transformer model and an in-memory ChromaDB client.
        """
        # Load the embedding model locally (maps sentences to a 384-dimensional space)
        print("Loading local embedding model (all-MiniLM-L6-v2)...")
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Initialize an ephemeral (in-memory) Chroma client
        self.chroma_client = chromadb.EphemeralClient()
        
        # Create or get the collection
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # Explicitly use Cosine Similarity
        )
        print(f"ChromaDB collection '{collection_name}' initialized successfully.")

    def add_documents(self, chunks: List[str], filename: str) -> None:
        """
        Generates embeddings for text chunks and stores them in ChromaDB.
        """
        if not chunks:
            return

        # Generate embeddings locally using sentence-transformers
        # .encode() returns a numpy array, which we convert to a standard list of floats
        embeddings = self.embedding_model.encode(chunks).tolist()
        
        # Generate unique identifiers and metadata entries for each chunk
        ids = [f"{filename}_{uuid.uuid4()}" for _ in range(len(chunks))]
        metadatas = [{"source": filename} for _ in range(len(chunks))]

        # Store text, embeddings, and metadata into ChromaDB
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas
        )
        print(f"Successfully indexed {len(chunks)} chunks from file: {filename}")

    def search_similar_chunks(self, query: str, top_k: int = 3) -> List[str]:
        """
        Embeds the incoming user query and searches ChromaDB for the top-k most similar chunks.
        """
        # Verify if any documents have been indexed yet
        if self.collection.count() == 0:
            raise ValueError("No documents have been indexed yet.")

        # Embed the query text using the exact same embedding model
        query_embedding = self.embedding_model.encode([query]).tolist()[0]

        # Query the vector database
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        # Extract and flatten the raw text chunks from the results payload
        retrieved_chunks = []
        if results and "documents" in results and results["documents"]:
            # ChromaDB returns a nested list: [[doc1, doc2, doc3]]
            retrieved_chunks = results["documents"][0]

        return retrieved_chunks