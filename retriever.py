"""
Retrieval system for finding relevant document chunks.
"""

from vector_store import VectorStore
from langchain_core.documents import Document
from typing import List
import config


class Retriever:
    """Handles retrieval of relevant document chunks."""
    
    def __init__(self, vector_store: VectorStore):
        """
        Initialize the retriever.
        
        Args:
            vector_store: VectorStore instance
        """
        self.vector_store = vector_store
    
    def retrieve(self, query: str, k: int = None, embedding_model: str = None) -> List[Document]:
        """
        Retrieve relevant chunks for a query.
        
        Args:
            query: User query
            k: Number of chunks to retrieve
            embedding_model: Embedding model to use
            
        Returns:
            List of relevant Document chunks
        """
        if k is None:
            k = config.TOP_K
        
        results = self.vector_store.search(query, k=k, embedding_model=embedding_model)
        return results
    
    def format_context(self, documents: List[Document]) -> str:
        """
        Format retrieved documents into context string.
        
        Args:
            documents: List of retrieved Document objects
            
        Returns:
            Formatted context string
        """
        if not documents:
            return "No relevant context found."
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            context_parts.append(f"[Context {i}]\n{doc.page_content}")
            if doc.metadata.get('section'):
                context_parts[-1] += f"\n(Source: {doc.metadata.get('section')})"
        
        return "\n\n".join(context_parts)


if __name__ == "__main__":
    # Test retriever
    from vector_store import VectorStore
    
    vs = VectorStore()
    retriever = Retriever(vs)
    
    test_queries = [
        "What is the hybrid work policy?",
        "How many PTO days do I get?",
        "What is the dress code?"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        results = retriever.retrieve(query)
        print(f"Retrieved {len(results)} chunks")
        if results:
            print(f"First chunk preview: {results[0].page_content[:150]}...")

