"""
Configuration settings for the RAG chatbot pipeline.
"""

# Model Configuration
DEFAULT_LLM_MODEL = "phi3:mini"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"

# Available models
AVAILABLE_LLM_MODELS = [
    "llama3.2:1b",
    "phi3:mini",
    "tinyllama"
]

AVAILABLE_EMBEDDING_MODELS = [
    "nomic-embed-text",
    "mxbai-embed-large"
]

# Document Processing
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
DATA_FILE = "data.txt"

# Vector Store
VECTOR_STORE_PATH = "./chroma_db"
COLLECTION_NAME = "employee_handbook"

# Retrieval
TOP_K = 3  # Number of chunks to retrieve

# Conversation Memory
MAX_HISTORY_MESSAGES = 10

# Ollama Configuration
OLLAMA_BASE_URL = "http://localhost:11434"

# RAG Prompt Template
RAG_PROMPT_TEMPLATE = """Context from Employee Handbook:
{context}

Conversation History:
{history}

Question: {question}

Answer based on the handbook:"""

