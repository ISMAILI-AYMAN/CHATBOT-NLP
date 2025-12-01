"""
Document loading and text splitting functionality.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List, Union
import config
import io


def load_text_file(file_path: str) -> str:
    """Load text content from a file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def extract_metadata(text: str, chunk_index: int, source: str = None) -> dict:
    """Extract metadata from text chunk."""
    metadata = {
        "chunk_index": chunk_index,
        "source": source or config.DATA_FILE
    }
    
    # Try to extract section information
    lines = text.split('\n')
    for line in lines[:5]:  # Check first 5 lines
        if line.startswith('SECTION') or line.startswith('Section'):
            metadata["section"] = line.strip()
        elif line.startswith(('1.', '2.', '3.', '4.', '5.', '6.', '7.')):
            metadata["subsection"] = line.strip()[:50]
    
    return metadata


def split_document(text: str, source: str = None) -> List[Document]:
    """
    Split document into chunks with overlap.
    
    Args:
        text: The text content to split
        source: Source file name for metadata
        
    Returns:
        List of Document objects with metadata
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len,
        is_separator_regex=False,
    )
    
    # Create initial document
    source_name = source or config.DATA_FILE
    raw_documents = [Document(page_content=text, metadata={"source": source_name})]
    
    # Split into chunks
    chunks = text_splitter.split_documents(raw_documents)
    
    # Add enhanced metadata to each chunk
    for i, chunk in enumerate(chunks):
        chunk.metadata.update(extract_metadata(chunk.page_content, i, source_name))
    
    return chunks


def load_pdf_file(file_bytes: bytes) -> str:
    """Load text content from a PDF file."""
    try:
        from pypdf import PdfReader
        pdf_file = io.BytesIO(file_bytes)
        reader = PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    except ImportError:
        raise ImportError("pypdf is required for PDF processing. Install it with: pip install pypdf")
    except Exception as e:
        raise Exception(f"Error reading PDF: {e}")


def load_uploaded_file(uploaded_file) -> str:
    """
    Load text content from an uploaded file.
    
    Args:
        uploaded_file: Streamlit UploadedFile object
        
    Returns:
        Text content of the file
    """
    file_type = uploaded_file.name.split('.')[-1].lower()
    
    if file_type == 'pdf':
        file_bytes = uploaded_file.read()
        return load_pdf_file(file_bytes)
    elif file_type in ['txt', 'md', 'text']:
        # Read as text - reset file pointer first
        uploaded_file.seek(0)
        try:
            # Try UTF-8 first
            return str(uploaded_file.read(), "utf-8")
        except UnicodeDecodeError:
            # Fallback to latin-1 if UTF-8 fails
            uploaded_file.seek(0)
            return str(uploaded_file.read(), "latin-1")
    else:
        raise ValueError(f"Unsupported file type: {file_type}. Supported types: PDF, TXT, MD")


def process_uploaded_file(uploaded_file) -> List[Document]:
    """
    Process an uploaded file and return document chunks.
    
    Args:
        uploaded_file: Streamlit UploadedFile object
        
    Returns:
        List of Document chunks
    """
    text = load_uploaded_file(uploaded_file)
    return split_document(text, source=uploaded_file.name)


def load_data_file() -> List[Document]:
    """
    Load and split the data.txt file.
    
    Returns:
        List of Document chunks
    """
    text = load_text_file(config.DATA_FILE)
    return split_document(text)


if __name__ == "__main__":
    # Test the document loader
    chunks = load_data_file()
    print(f"Loaded {len(chunks)} chunks from {config.DATA_FILE}")
    print(f"\nFirst chunk preview:")
    print(f"Metadata: {chunks[0].metadata}")
    print(f"Content (first 200 chars): {chunks[0].page_content[:200]}...")

