# Local RAG Chatbot Pipeline with Ollama

## Architecture Overview

A fully local RAG (Retrieval Augmented Generation) pipeline using:
- **Ollama** for LLM inference (small models: llama3.2:1b, phi3:mini, or tinyllama)
- **Local embedding model** via Ollama (nomic-embed-text or mxbai-embed-large)
- **ChromaDB** for local vector storage
- **data.txt** as the primary knowledge base (Employee Handbook)
- **Streamlit** for web UI
- **LangChain** for orchestration (optional, can use direct Ollama API)

## Pipeline Components

### 1. Document Processing

- Load `data.txt` (Employee Handbook) as primary knowledge base
- Support additional documents (PDF, TXT, MD) via upload
- Text splitting with overlap (chunk_size=500, chunk_overlap=50)
- Metadata extraction (section numbers, topics)

### 2. Embedding Generation

- Use Ollama's embedding API with small models:
  - `nomic-embed-text` (137M params, fast) - Recommended
  - `mxbai-embed-large` (335M params, better quality)
- Generate embeddings for all document chunks from data.txt
- Batch processing for efficiency

### 3. Vector Store

- **ChromaDB**: Persistent, local-first vector database
- Store embeddings with metadata (section, line numbers)
- Collection name: "employee_handbook"
- Persistent storage in `./chroma_db/` directory

### 4. Retrieval System

- Similarity search using cosine distance
- Top-k retrieval (k=3-5 chunks)
- Context window management
- Filter by section metadata if needed

### 5. LLM Integration

- **Ollama models** (small, fast):
  - `llama3.2:1b` - Fastest, ~1GB RAM
  - `phi3:mini` - Best quality/size, ~2.4GB RAM (Recommended)
  - `tinyllama` - Ultra-small, ~700MB RAM
- Use Ollama's Python client (`ollama` package)
- Prompt engineering for RAG context injection
- **Streaming support** for real-time token generation

### 6. Conversation Memory

- Session-based conversation history
- Store chat history in memory (per-session) or SQLite for persistence
- Context window management (keep last N messages)
- Support for multi-turn conversations
- Clear conversation functionality

### 7. RAG Chain

- Combine retrieved context from data.txt + user query + conversation history
- Prompt template:
  ```
  Context from Employee Handbook:
  {retrieved_chunks}
  
  Conversation History:
  {chat_history}
  
  Question: {user_query}
  
  Answer based on the handbook:
  ```
- Generate answer using local LLM
- Stream responses token-by-token for better UX

### 8. User Interface (Streamlit)

- Chat interface with message history display
- Model selection in sidebar (llama3.2:1b, phi3:mini, tinyllama)
- Embedding model selection in sidebar
- Streaming response display
- Clear conversation button
- Expandable section to view retrieved context chunks
- Vector store information display

### 9. Evaluation & Testing

- RAG evaluation metrics:
  - Retrieval accuracy (precision/recall on test queries)
  - Answer relevance scoring
  - Response time metrics
- Test dataset: QA pairs based on data.txt content
- Logging for debugging and monitoring
- Example test questions:
  - "What is the hybrid work policy?"
  - "How many PTO days do I get?"
  - "What is the dress code?"

## Data Flow

1. **Initialization**: Load data.txt → Split into chunks → Generate embeddings → Store in ChromaDB
2. **Query Processing**: User question → Retrieve relevant chunks (top-k) → Get conversation history → Build prompt with context → Stream LLM response
3. **Memory Update**: Store Q&A pair in conversation memory for context in subsequent queries

## Model Recommendations

### LLM Models (in order of recommendation):
1. **phi3:mini** - Best balance of quality and speed (~2.4GB RAM)
2. **llama3.2:1b** - Fastest option, minimal RAM (~1GB)
3. **tinyllama** - Ultra-lightweight fallback (~700MB)

### Embedding Models:
1. **nomic-embed-text** - Recommended for speed (137M params)
2. **mxbai-embed-large** - Better quality but slower (335M params)

## Configuration Defaults

- Chunk size: 500 characters
- Chunk overlap: 50 characters
- Top-k retrieval: 3-5 chunks
- Max conversation history: 10 messages
- Default LLM model: phi3:mini
- Default embedding model: nomic-embed-text

## Setup Instructions

1. Install Ollama from https://ollama.ai
2. Pull required models:
   ```bash
   ollama pull llama3.2:1b
   ollama pull phi3:mini
   ollama pull nomic-embed-text
   ```
3. Install Python dependencies: `pip install -r requirements.txt`
4. Initialize vector store with data.txt (automatic on first run)
5. Run the application: `python main.py`

## Implementation Files

- `config.py` - Configuration settings
- `document_loader.py` - Load and split data.txt
- `embeddings.py` - Generate embeddings via Ollama
- `vector_store.py` - ChromaDB management
- `retriever.py` - Similarity search and retrieval
- `memory.py` - Conversation history management
- `rag_chain.py` - RAG orchestration with streaming
- `ui.py` - Gradio web interface
- `evaluation.py` - Testing and metrics
- `main.py` - Application entry point

