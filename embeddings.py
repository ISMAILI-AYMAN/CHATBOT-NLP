"""
Embedding generation using Ollama.
"""

import ollama
from typing import List
import config


def generate_embedding(text: str, model: str = None) -> List[float]:
    """
    Generate embedding for a single text using Ollama.
    
    Args:
        text: Text to embed
        model: Embedding model name (defaults to config)
        
    Returns:
        List of float values representing the embedding
    """
    if model is None:
        model = config.DEFAULT_EMBEDDING_MODEL
    
    try:
        response = ollama.embeddings(model=model, prompt=text)
        return response['embedding']
    except Exception as e:
        raise Exception(f"Error generating embedding: {e}")


def generate_embeddings_batch(texts: List[str], model: str = None) -> List[List[float]]:
    """
    Generate embeddings for multiple texts.
    
    Args:
        texts: List of texts to embed
        model: Embedding model name (defaults to config)
        
    Returns:
        List of embeddings
    """
    if model is None:
        model = config.DEFAULT_EMBEDDING_MODEL
    
    embeddings = []
    for text in texts:
        embedding = generate_embedding(text, model)
        embeddings.append(embedding)
    
    return embeddings


if __name__ == "__main__":
    # Test embedding generation
    test_text = "This is a test document chunk."
    embedding = generate_embedding(test_text)
    print(f"Generated embedding of dimension: {len(embedding)}")
    print(f"First 5 values: {embedding[:5]}")

