"""
Streamlit web interface for the RAG chatbot.
"""

import streamlit as st
import config
from vector_store import VectorStore
from retriever import Retriever
from memory import ConversationMemory
from rag_chain import RAGChain
from document_loader import process_uploaded_file


def initialize_session_state(vector_store: VectorStore):
    """Initialize session state variables."""
    if 'retriever' not in st.session_state:
        st.session_state.retriever = Retriever(vector_store)
    
    if 'memory' not in st.session_state:
        st.session_state.memory = ConversationMemory()
    
    if 'rag_chain' not in st.session_state:
        st.session_state.rag_chain = RAGChain(
            st.session_state.retriever,
            st.session_state.memory
        )
    
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    if 'llm_model' not in st.session_state:
        st.session_state.llm_model = config.DEFAULT_LLM_MODEL
    
    if 'embedding_model' not in st.session_state:
        st.session_state.embedding_model = config.DEFAULT_EMBEDDING_MODEL
    
    if 'confirm_clear' not in st.session_state:
        st.session_state.confirm_clear = False


def main(vector_store: VectorStore):
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Local RAG Chatbot",
        page_icon="🤖",
        layout="wide"
    )
    
    # Initialize session state
    initialize_session_state(vector_store)
    
    # Header
    st.title("🤖 Local RAG Chatbot with Ollama")
    st.markdown("Ask questions about the Employee Handbook. All processing is done locally using Ollama.")
    
    # Sidebar for settings
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Model selection
        llm_model = st.selectbox(
            "LLM Model",
            options=config.AVAILABLE_LLM_MODELS,
            index=config.AVAILABLE_LLM_MODELS.index(st.session_state.llm_model),
            help="Select the language model for generating responses"
        )
        
        embedding_model = st.selectbox(
            "Embedding Model",
            options=config.AVAILABLE_EMBEDDING_MODELS,
            index=config.AVAILABLE_EMBEDDING_MODELS.index(st.session_state.embedding_model),
            help="Select the embedding model for document retrieval"
        )
        
        # Update session state if models changed
        if llm_model != st.session_state.llm_model:
            st.session_state.llm_model = llm_model
        if embedding_model != st.session_state.embedding_model:
            st.session_state.embedding_model = embedding_model
        
        st.divider()
        
        # Document Upload Section
        st.subheader("📄 Add Documents")
        st.markdown("Upload PDF, TXT, or MD files to add to the knowledge base.")
        
        uploaded_files = st.file_uploader(
            "Choose files to upload",
            type=['pdf', 'txt', 'md'],
            accept_multiple_files=True,
            help="Select one or more PDF, TXT, or MD files"
        )
        
        if uploaded_files:
            if st.button("📤 Process and Add Documents", use_container_width=True, type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                total_files = len(uploaded_files)
                total_chunks = 0
                
                for idx, uploaded_file in enumerate(uploaded_files):
                    try:
                        status_text.text(f"Processing {uploaded_file.name} ({idx + 1}/{total_files})...")
                        progress_bar.progress((idx + 1) / total_files)
                        
                        # Process the uploaded file
                        chunks = process_uploaded_file(uploaded_file)
                        
                        # Add to vector store
                        vector_store.add_documents(chunks, st.session_state.embedding_model)
                        total_chunks += len(chunks)
                        
                        # Update retriever to use the updated vector store
                        st.session_state.retriever = Retriever(vector_store)
                        st.session_state.rag_chain = RAGChain(
                            st.session_state.retriever,
                            st.session_state.memory
                        )
                        
                    except Exception as e:
                        st.error(f"Error processing {uploaded_file.name}: {e}")
                
                progress_bar.empty()
                status_text.empty()
                
                if total_chunks > 0:
                    st.success(f"✅ Successfully added {total_chunks} chunks from {total_files} file(s)!")
                    st.rerun()
        
        st.divider()
        
        # Vector store info
        st.subheader("📊 Vector Store Info")
        doc_count = vector_store.count()
        st.metric("Documents in Store", doc_count)
        
        if doc_count > 0:
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🗑️ Clear Vector Store", use_container_width=True, type="secondary"):
                    st.session_state.confirm_clear = True
                    st.rerun()
            
            if st.session_state.get('confirm_clear', False):
                with col2:
                    if st.button("✅ Confirm Clear", use_container_width=True, type="primary"):
                        vector_store.clear()
                        st.session_state.retriever = Retriever(vector_store)
                        st.session_state.rag_chain = RAGChain(
                            st.session_state.retriever,
                            st.session_state.memory
                        )
                        st.session_state.confirm_clear = False
                        st.session_state.messages = []  # Clear chat history too
                        st.success("Vector store cleared!")
                        st.rerun()
                st.warning("⚠️ Click 'Confirm Clear' to permanently delete all documents from the vector store.")
        
        st.divider()
        
        # Clear conversation button
        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.rag_chain.clear_memory()
            st.rerun()
    
    # Main chat area
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about the employee handbook..."):
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate and display assistant response
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            
            # Stream the response
            try:
                for token in st.session_state.rag_chain.generate_stream(
                    prompt,
                    st.session_state.llm_model,
                    st.session_state.embedding_model
                ):
                    full_response += token
                    message_placeholder.markdown(full_response + "▌")
                
                message_placeholder.markdown(full_response)
            except Exception as e:
                error_msg = f"Error generating response: {e}"
                message_placeholder.error(error_msg)
                full_response = error_msg
        
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": full_response})
    
    # Show retrieved context in expander
    if st.session_state.messages:
        with st.expander("🔍 View Retrieved Context for Last Query", expanded=False):
            if st.session_state.messages:
                last_user_message = None
                for msg in reversed(st.session_state.messages):
                    if msg["role"] == "user":
                        last_user_message = msg["content"]
                        break
                
                if last_user_message:
                    try:
                        docs = st.session_state.retriever.retrieve(
                            last_user_message,
                            embedding_model=st.session_state.embedding_model
                        )
                        context = st.session_state.retriever.format_context(docs)
                        st.text_area(
                            "Retrieved Context",
                            value=context,
                            height=200,
                            label_visibility="collapsed"
                        )
                    except Exception as e:
                        st.error(f"Error retrieving context: {e}")
                else:
                    st.info("No user query found.")


if __name__ == "__main__":
    # Initialize vector store
    from document_loader import load_data_file
    import os
    
    vs = VectorStore()
    
    if vs.count() == 0:
        if os.path.exists(config.DATA_FILE):
            chunks = load_data_file()
            vs.add_documents(chunks, config.DEFAULT_EMBEDDING_MODEL)
    
    main(vs)
