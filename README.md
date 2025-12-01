# Local RAG Chatbot with Ollama

A fully local RAG (Retrieval Augmented Generation) chatbot that answers questions about documents using Ollama models. All processing happens locally - no API calls required, ensuring complete data privacy and zero cloud dependencies.

## Features

- **Fully Local**: All processing done on your machine using Ollama - no external API calls
- **Small Models**: Optimized for efficiency with lightweight models (phi3:mini, llama3.2:1b, tinyllama)
- **RAG Pipeline**: Retrieves relevant context from documents before generating answers
- **Streaming Responses**: Real-time token streaming for better user experience
- **Conversation Memory**: Maintains context across multiple turns of conversation
- **Web UI**: User-friendly Streamlit interface with document upload support
- **Multi-Format Support**: Process TXT, PDF, and Markdown files
- **Evaluation Tools**: Built-in testing and metrics for performance evaluation
- **Persistent Storage**: ChromaDB vector store persists across sessions

## Quick Start

```bash
# 1. Install Ollama (if not already installed)
curl -fsSL https://ollama.ai/install.sh | sh  # Linux/Mac
# Or download from https://ollama.ai for Windows

# 2. Pull required models
ollama pull phi3:mini
ollama pull nomic-embed-text

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Run the application
streamlit run ui.py
```

The application will automatically initialize the vector store with `data.txt` on first run.

## Prerequisites

1. **Python 3.8+**
2. **Ollama** installed and running
3. **~3GB RAM** minimum (for phi3:mini + nomic-embed-text)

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

1. **Ask Questions**: Type questions about your documents in the chat input at the bottom
2. **Select Models**: Choose different LLM and embedding models from the sidebar dropdowns
3. **Upload Documents**: Use the file uploader in the sidebar to add new PDF, TXT, or MD files to the knowledge base
4. **View Context**: Expand "View Retrieved Context" to see what documents were retrieved for the last query
5. **Clear Conversation**: Click "Clear Conversation" button in the sidebar to reset the conversation history
6. **Streaming**: Responses stream in real-time as they're generated
7. **Vector Store Info**: See the number of documents in the vector store in the sidebar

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

This will run a suite of test queries and display performance metrics including:
- Retrieval accuracy
- Answer relevance
- Response time
- Test coverage

Test data is located in the `tests/` directory.

## Configuration

Edit `config.py` to customize:

- Default models
- Chunk size and overlap
- Number of retrieved chunks (top-k)
- Conversation history length
- Vector store settings

## Project Structure

```
.
├── data.txt                 # Primary knowledge base (Employee Handbook)
├── config.py               # Configuration settings
├── document_loader.py      # Load and split documents
├── embeddings.py           # Generate embeddings via Ollama
├── vector_store.py         # ChromaDB management
├── retriever.py            # Similarity search and retrieval
├── memory.py               # Conversation history management
├── rag_chain.py            # RAG orchestration with streaming
├── ui.py                   # Streamlit web interface
├── evaluation.py           # Testing and metrics
├── main.py                 # Application entry point
├── requirements.txt        # Python dependencies
├── pipeline.md             # Architecture documentation
├── PROJECT_DESCRIPTION.md  # Detailed project overview
├── tests/                  # Test files
│   ├── test_qa_pairs.json  # Test question-answer pairs
│   └── test_queries.txt    # Test queries
├── Notebooks/              # Jupyter notebooks
└── README.md               # This file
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

## Architecture

The system follows a standard RAG (Retrieval Augmented Generation) architecture:

1. **Document Processing**: Documents are loaded, split into chunks with overlap, and metadata is extracted
2. **Embedding Generation**: Chunks are converted to vectors using local embedding models via Ollama
3. **Vector Storage**: Embeddings are stored in ChromaDB for fast similarity search
4. **Retrieval**: User queries are embedded and matched against stored vectors using cosine similarity
5. **Generation**: Retrieved context is combined with the query and conversation history, then sent to the LLM
6. **Response**: The LLM generates an answer based on the retrieved context, streaming tokens in real-time

For detailed architecture information, see [pipeline.md](pipeline.md).

## Development

### Running Tests

```bash
python evaluation.py
```

### Adding New Documents

You can add documents in two ways:
1. **Via UI**: Use the file uploader in the Streamlit interface sidebar
2. **Manually**: Replace or append to `data.txt` and restart the application

## Contributing

This project is designed for local deployment and customization. Feel free to:
- Modify `config.py` to adjust chunk sizes, retrieval parameters, or models
- Extend `document_loader.py` to support additional file formats
- Customize `rag_chain.py` to change the prompt template or RAG logic
- Enhance `ui.py` to add new features to the interface

## License

This project is for educational purposes.

