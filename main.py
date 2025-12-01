"""
Main entry point for the RAG chatbot application.
Streamlit apps are run with: streamlit run main.py
"""

import os
import sys
from vector_store import VectorStore
from document_loader import load_data_file
import config


def initialize_vector_store():
    """
    Initialize vector store with data.txt if not already populated.
    
    Returns:
        VectorStore instance
    """
    vs = VectorStore()
    
    # Check if vector store is empty
    if vs.count() == 0:
        print(f"Vector store is empty. Loading {config.DATA_FILE}...")
        
        if not os.path.exists(config.DATA_FILE):
            raise FileNotFoundError(
                f"Data file '{config.DATA_FILE}' not found. "
                "Please ensure data.txt exists in the project directory."
            )
        
        # Load and process documents
        chunks = load_data_file()
        print(f"Loaded {len(chunks)} chunks from {config.DATA_FILE}")
        
        # Add to vector store
        vs.add_documents(chunks, config.DEFAULT_EMBEDDING_MODEL)
        print(f"Vector store initialized with {vs.count()} documents.")
    else:
        print(f"Vector store already contains {vs.count()} documents.")
    
    return vs


def main():
    """Main application entry point."""
    print("="*60)
    print("Local RAG Chatbot with Ollama")
    print("="*60)
    print("\nInitializing...")
    
    try:
        # Initialize vector store
        vector_store = initialize_vector_store()
        
        print("\n" + "="*60)
        print("Application ready!")
        print("="*60)
        print("\nTo launch the Streamlit interface, run:")
        print("  streamlit run ui.py")
        print("\nOr use:")
        print("  python -m streamlit run ui.py")
        print("\nThe interface will open in your browser automatically.")
        print("Press Ctrl+C to stop the server.\n")
        
        # Note: Streamlit apps are run differently - we import and run ui.py
        # For direct execution, we'll import the ui module
        if len(sys.argv) > 1 and sys.argv[1] == "--run":
            from ui import main as ui_main
            ui_main(vector_store)
        else:
            print("Run 'streamlit run ui.py' to start the application.")
        
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nPlease ensure:")
        print("1. data.txt exists in the project directory")
        print("2. Ollama is installed and running")
        print("3. Required models are pulled (phi3:mini, nomic-embed-text)")
        
    except Exception as e:
        print(f"\nError initializing application: {e}")
        print("\nTroubleshooting:")
        print("1. Check that Ollama is running: ollama serve")
        print("2. Verify models are installed: ollama list")
        print("3. Check Python dependencies: pip install -r requirements.txt")


if __name__ == "__main__":
    main()
