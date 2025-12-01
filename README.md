# Local RAG Chatbot with Ollama

A fully local RAG (Retrieval Augmented Generation) chatbot that answers questions about the Employee Handbook using Ollama models. All processing happens locally - no API calls required.

## Features

- **Fully Local**: All processing done on your machine using Ollama
- **Small Models**: Optimized for efficiency with lightweight models
- **RAG Pipeline**: Retrieves relevant context from documents before generating answers
- **Streaming Responses**: Real-time token streaming for better UX
- **Conversation Memory**: Maintains context across multiple turns
- **Web UI**: User-friendly Gradio interface
- **Evaluation Tools**: Built-in testing and metrics

## Prerequisites

1. **Python 3.8+**
2. **Ollama** installed and running

## Installation

### Step 1: Install Ollama

Download and install Ollama from: https://ollama.ai

For Windows:
- Download the installer from the website
- Run the installer
- Ollama will start automatically

For Linux/Mac:
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

### Step 2: Pull Required Models

Open a terminal and run:

```bash
# Pull LLM models (choose one or more)
ollama pull llama3.2:1b      # Fastest, ~1GB RAM
ollama pull phi3:mini        # Recommended, ~2.4GB RAM
ollama pull tinyllama        # Ultra-small, ~700MB RAM

# Pull embedding model
ollama pull nomic-embed-text # Recommended embedding model
```

**Note**: You only need to pull the models you plan to use. `phi3:mini` and `nomic-embed-text` are recommended defaults.

### Step 3: Install Python Dependencies

```bash
# Activate virtual environment (if using one)
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 4: Verify Setup

Ensure `data.txt` exists in the project directory (it should contain the Employee Handbook).

## Usage

### Start the Application

```bash
streamlit run ui.py
```

Or alternatively:

```bash
python -m streamlit run ui.py
```

The application will:
1. Load and process `data.txt` (if vector store is empty)
2. Generate embeddings and store in ChromaDB
3. Launch a web interface in your default browser (usually at `http://localhost:8501`)

### Using the Interface

1. **Ask Questions**: Type questions about the employee handbook in the chat input at the bottom
2. **Select Models**: Choose different LLM and embedding models from the sidebar dropdowns
3. **View Context**: Expand "View Retrieved Context" to see what documents were retrieved for the last query
4. **Clear Conversation**: Click "Clear Conversation" button in the sidebar to reset the conversation history
5. **Streaming**: Responses stream in real-time as they're generated
6. **Vector Store Info**: See the number of documents in the vector store in the sidebar

### Example Questions

- "What is the hybrid work policy?"
- "How many PTO days do I get?"
- "What is the dress code?"
- "How do I report harassment?"
- "What are the standard business hours?"

## Running Evaluation

Test the pipeline with built-in evaluation:

```bash
python evaluation.py
```

This will run a suite of test queries and display performance metrics.

## Configuration

Edit `config.py` to customize:

- Default models
- Chunk size and overlap
- Number of retrieved chunks (top-k)
- Conversation history length
- Vector store settings

## Project Structure

```
chatbot/
├── data.txt              # Employee Handbook (knowledge base)
├── config.py            # Configuration settings
├── document_loader.py   # Load and split documents
├── embeddings.py        # Generate embeddings via Ollama
├── vector_store.py      # ChromaDB management
├── retriever.py         # Similarity search
├── memory.py            # Conversation history
├── rag_chain.py         # RAG orchestration
├── ui.py                # Streamlit interface
├── evaluation.py        # Testing and metrics
├── main.py              # Application entry point
├── requirements.txt     # Python dependencies
├── pipeline.md          # Architecture documentation
└── README.md            # This file
```

## Troubleshooting

### Ollama Not Found

- Ensure Ollama is installed and running
- Check that `ollama serve` is running (usually automatic)
- Verify models are pulled: `ollama list`

### Models Not Found

If you get errors about missing models:
```bash
ollama pull phi3:mini
ollama pull nomic-embed-text
```

### Vector Store Issues

If the vector store seems corrupted:
- Delete the `chroma_db/` directory
- Restart the application (it will rebuild)

### Memory Issues

If you run out of memory:
- Use smaller models (`tinyllama` instead of `phi3:mini`)
- Reduce `TOP_K` in `config.py` (fewer chunks retrieved)
- Reduce `MAX_HISTORY_MESSAGES` in `config.py`

## Model Recommendations

### For Speed (Minimal RAM)
- LLM: `llama3.2:1b` or `tinyllama`
- Embedding: `nomic-embed-text`

### For Quality (Recommended)
- LLM: `phi3:mini`
- Embedding: `nomic-embed-text`

### For Best Quality (More RAM)
- LLM: `phi3:mini`
- Embedding: `mxbai-embed-large`

## License

This project is for educational purposes.

