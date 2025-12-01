"""
RAG chain implementation with streaming support.
"""

import ollama
from typing import Iterator, Optional
import config
from retriever import Retriever
from memory import ConversationMemory


class RAGChain:
    """Orchestrates the RAG pipeline with retrieval and generation."""
    
    def __init__(self, retriever: Retriever, memory: ConversationMemory = None):
        """
        Initialize RAG chain.
        
        Args:
            retriever: Retriever instance
            memory: ConversationMemory instance (optional)
        """
        self.retriever = retriever
        self.memory = memory or ConversationMemory()
    
    def _build_prompt(self, query: str, context: str, history: str = None) -> str:
        """
        Build the RAG prompt.
        
        Args:
            query: User query
            context: Retrieved context chunks
            history: Conversation history (optional)
            
        Returns:
            Formatted prompt
        """
        history_text = history or self.memory.format_history()
        
        prompt = config.RAG_PROMPT_TEMPLATE.format(
            context=context,
            history=history_text,
            question=query
        )
        
        return prompt
    
    def generate(self, query: str, model: str = None, embedding_model: str = None, 
                 stream: bool = False) -> str:
        """
        Generate a response using RAG.
        
        Args:
            query: User query
            model: LLM model name
            embedding_model: Embedding model name
            stream: Whether to stream the response
            
        Returns:
            Generated response (if not streaming)
        """
        if model is None:
            model = config.DEFAULT_LLM_MODEL
        
        # Retrieve relevant context
        retrieved_docs = self.retriever.retrieve(query, embedding_model=embedding_model)
        context = self.retriever.format_context(retrieved_docs)
        
        # Get conversation history
        history = self.memory.format_history()
        
        # Build prompt
        prompt = self._build_prompt(query, context, history)
        
        if stream:
            # Return generator for streaming
            return self._generate_stream(prompt, model)
        else:
            # Generate response
            try:
                response = ollama.generate(model=model, prompt=prompt)
                answer = response['response']
                
                # Add to memory
                self.memory.add_exchange(query, answer)
                
                return answer
            except Exception as e:
                return f"Error generating response: {e}"
    
    def _generate_stream(self, prompt: str, model: str) -> Iterator[str]:
        """
        Generate streaming response.
        
        Args:
            prompt: Full prompt
            model: LLM model name
            
        Yields:
            Response tokens
        """
        try:
            stream = ollama.generate(model=model, prompt=prompt, stream=True)
            
            full_response = ""
            for chunk in stream:
                if 'response' in chunk:
                    token = chunk['response']
                    full_response += token
                    yield token
            
            # Note: We'll add to memory after streaming completes
            # This requires tracking the full response
        except Exception as e:
            yield f"Error: {e}"
    
    def generate_stream(self, query: str, model: str = None, embedding_model: str = None) -> Iterator[str]:
        """
        Generate streaming response with proper memory management.
        
        Args:
            query: User query
            model: LLM model name
            embedding_model: Embedding model name
            
        Yields:
            Response tokens
        """
        if model is None:
            model = config.DEFAULT_LLM_MODEL
        
        # Retrieve relevant context
        retrieved_docs = self.retriever.retrieve(query, embedding_model=embedding_model)
        context = self.retriever.format_context(retrieved_docs)
        
        # Get conversation history
        history = self.memory.format_history()
        
        # Build prompt
        prompt = self._build_prompt(query, context, history)
        
        # Stream response
        full_response = ""
        try:
            stream = ollama.generate(model=model, prompt=prompt, stream=True)
            
            for chunk in stream:
                if 'response' in chunk:
                    token = chunk['response']
                    full_response += token
                    yield token
            
            # Add to memory after streaming completes
            self.memory.add_exchange(query, full_response)
            
        except Exception as e:
            error_msg = f"Error generating response: {e}"
            yield error_msg
    
    def clear_memory(self):
        """Clear conversation memory."""
        self.memory.clear()


if __name__ == "__main__":
    # Test RAG chain
    from vector_store import VectorStore
    
    print("Initializing components...")
    vs = VectorStore()
    retriever = Retriever(vs)
    memory = ConversationMemory()
    rag = RAGChain(retriever, memory)
    
    print("Testing RAG chain...")
    query = "What is the hybrid work policy?"
    
    print(f"\nQuery: {query}")
    print("\nGenerating response (non-streaming)...")
    response = rag.generate(query, stream=False)
    print(f"Response: {response}")
    
    print("\nGenerating response (streaming)...")
    for token in rag.generate_stream(query):
        print(token, end="", flush=True)
    print()

