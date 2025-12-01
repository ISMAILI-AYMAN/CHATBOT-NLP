"""
Vector store management using ChromaDB.
"""

import chromadb
from chromadb.config import Settings
from langchain_core.documents import Document
from typing import List, Optional
import config
import embeddings


class VectorStore:
    """Manages vector storage and retrieval using ChromaDB."""
    
    def __init__(self, collection_name: str = None, persist_directory: str = None):
        """
        Initialize the vector store.
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the database
        """
        self.collection_name = collection_name or config.COLLECTION_NAME
        self.persist_directory = persist_directory or config.VECTOR_STORE_PATH
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_documents(self, documents: List[Document], embedding_model: str = None):
        """
        Add documents to the vector store.
        
        Args:
            documents: List of Document objects
            embedding_model: Model to use for embeddings
        """
        if not documents:
            return
        
        # Extract texts and metadata
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        
        # Generate embeddings
        print(f"Generating embeddings for {len(texts)} chunks...")
        embedding_list = embeddings.generate_embeddings_batch(texts, embedding_model)
        
        # Create IDs
        ids = [f"chunk_{i}" for i in range(len(texts))]
        
        # Add to collection
        self.collection.add(
            embeddings=embedding_list,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"Added {len(texts)} documents to vector store.")
    
    def search(self, query: str, k: int = None, embedding_model: str = None) -> List[Document]:
        """
        Search for similar documents.
        
        Args:
            query: Search query text
            k: Number of results to return
            embedding_model: Model to use for query embedding
            
        Returns:
            List of Document objects
        """
        if k is None:
            k = config.TOP_K
        
        # Generate query embedding
        query_embedding = embeddings.generate_embedding(query, embedding_model)
        
        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )
        
        # Convert to Document objects
        documents = []
        if results['documents'] and len(results['documents'][0]) > 0:
            for i in range(len(results['documents'][0])):
                doc = Document(
                    page_content=results['documents'][0][i],
                    metadata=results['metadatas'][0][i] if results['metadatas'] else {}
                )
                documents.append(doc)
        
        return documents
    
    def clear(self):
        """Clear all documents from the collection."""
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print("Vector store cleared.")
        except Exception as e:
            print(f"Error clearing vector store: {e}")
    
    def count(self) -> int:
        """Get the number of documents in the collection."""
        return self.collection.count()


if __name__ == "__main__":
    # Test vector store
    from document_loader import load_data_file
    
    print("Loading documents...")
    chunks = load_data_file()
    
    print("Initializing vector store...")
    vs = VectorStore()
    
    print("Adding documents to vector store...")
    vs.add_documents(chunks)
    
    print(f"Vector store contains {vs.count()} documents.")
    
    # Test search
    print("\nTesting search...")
    results = vs.search("What is the hybrid work policy?")
    print(f"Found {len(results)} results")
    if results:
        print(f"First result: {results[0].page_content[:200]}...")

