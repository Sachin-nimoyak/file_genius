# ingestion.py - UPDATED

import os
import re
import logging
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from qdrant_client.models import PointStruct
from models import get_embedding_model, get_qdrant_client, initialize_collection
from utils import (
    extract_metadata_with_llm,
    clean_text,
    remove_header_section,
    generate_document_id,
    get_timestamp
)

load_dotenv()
logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_path):
    """Extract text from PDF file"""
    try:
        logger.info(f"Extracting text from: {pdf_path}")
        reader = PdfReader(pdf_path)
        
        text = ""
        page_texts = []
        
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
                page_texts.append({
                    "page_num": page_num + 1,
                    "text": page_text
                })
        
        logger.info(f"Extracted {len(page_texts)} pages, {len(text)} characters")
        return text, page_texts
        
    except Exception as e:
        logger.error(f"Error extracting PDF text: {e}")
        raise


def chunk_text(text, chunk_size=1200, chunk_overlap=250):
    """
    Split text into chunks with overlap
    Respects sentence boundaries (simple version without LangChain)
    """
    try:
        # Split by sentences first
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            # If adding this sentence exceeds chunk_size
            if current_size + sentence_size > chunk_size and current_chunk:
                # Save current chunk
                chunk_text = ' '.join(current_chunk)
                chunks.append(chunk_text)
                
                # Start new chunk with overlap
                # Keep last few sentences for overlap
                overlap_text = chunk_text[-chunk_overlap:] if len(chunk_text) > chunk_overlap else chunk_text
                overlap_sentences = re.split(r'(?<=[.!?])\s+', overlap_text)
                
                current_chunk = overlap_sentences
                current_size = len(overlap_text)
            
            # Add sentence to current chunk
            current_chunk.append(sentence)
            current_size += sentence_size + 1  # +1 for space
        
        # Don't forget the last chunk
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        logger.info(f"Created {len(chunks)} chunks")
        return chunks
        
    except Exception as e:
        logger.error(f"Error chunking text: {e}")
        raise


def embed_chunks(chunks, prefix="search_document:"):
    """
    Generate embeddings for chunks using nomic-embed
    Adds prefix for better retrieval
    """
    try:
        embedding_model = get_embedding_model()
        
        # Add prefix to each chunk
        prefixed_chunks = [f"{prefix} {chunk}" for chunk in chunks]
        
        logger.info(f"Generating embeddings for {len(chunks)} chunks...")
        embeddings = embedding_model.encode(
            prefixed_chunks,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        logger.info(f"Generated {len(embeddings)} embeddings")
        return embeddings.tolist()
        
    except Exception as e:
        logger.error(f"Error generating embeddings: {e}")
        raise


# ingestion.py - UPDATED store_in_qdrant function

def store_in_qdrant(doc_id, chunks, embeddings, metadata, filename):
    """
    Store chunks and embeddings in Qdrant
    """
    try:
        client = get_qdrant_client()
        collection_name = os.getenv('QDRANT_COLLECTION_NAME')
        
        points = []
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            # Generate proper UUID for each chunk
            import uuid
            point_id = str(uuid.uuid4())  # Pure UUID, not concatenated
            
            point = PointStruct(
                id=point_id,  # <-- FIX: Use pure UUID
                vector=embedding,
                payload={
                    # Document metadata
                    "doc_id": doc_id,
                    "filename": filename,
                    "title": metadata.get("title", "Unknown"),
                    "author": metadata.get("author", "Unknown"),
                    "date": metadata.get("date", "Unknown"),
                    "document_type": metadata.get("document_type", "other"),
                    
                    # Chunk metadata
                    "chunk_index": idx,
                    "chunk_text": chunk,
                    "chunk_size": len(chunk),
                    
                    # Timestamps
                    "ingested_at": get_timestamp()
                }
            )
            points.append(point)
        
        # Batch upsert
        client.upsert(
            collection_name=collection_name,
            points=points
        )
        
        logger.info(f"Stored {len(points)} points in Qdrant")
        return len(points)
        
    except Exception as e:
        logger.error(f"Error storing in Qdrant: {e}")
        raise


def ingest_document(pdf_path, filename):
    """
    Main ingestion pipeline
    
    Steps:
    1. Extract text from PDF
    2. Extract metadata using LLM (if enabled)
    3. Remove header/metadata section
    4. Chunk text with overlap
    5. Generate embeddings
    6. Store in Qdrant
    """
    try:
        logger.info(f"Starting ingestion for: {filename}")
        
        # Step 1: Extract text
        full_text, page_texts = extract_text_from_pdf(pdf_path)
        
        if not full_text.strip():
            raise ValueError("No text extracted from PDF")
        
        # Step 2: Extract metadata (using first 1000 chars)
        metadata = extract_metadata_with_llm(full_text)
        
        # Step 3: Clean and remove header
        cleaned_text = clean_text(full_text)
        content_text = remove_header_section(cleaned_text, metadata)
        
        # Step 4: Chunk text
        chunk_size = int(os.getenv('CHUNK_SIZE', '1200'))
        chunk_overlap = int(os.getenv('CHUNK_OVERLAP', '250'))
        chunks = chunk_text(content_text, chunk_size, chunk_overlap)
        
        if not chunks:
            raise ValueError("No chunks created from text")
        
        # Step 5: Generate embeddings
        prefix = os.getenv('EMBEDDING_PREFIX_DOC', 'search_document:')
        embeddings = embed_chunks(chunks, prefix)
        
        # Step 6: Store in Qdrant
        doc_id = generate_document_id()
        num_stored = store_in_qdrant(doc_id, chunks, embeddings, metadata, filename)
        
        result = {
            "status": "success",
            "doc_id": doc_id,
            "filename": filename,
            "metadata": metadata,
            "num_pages": len(page_texts),
            "num_chunks": len(chunks),
            "num_stored": num_stored,
            "total_chars": len(full_text),
            "ingested_at": get_timestamp()
        }
        
        logger.info(f"Ingestion completed: {result}")
        return result
        
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        return {
            "status": "error",
            "filename": filename,
            "error": str(e)
        }


def ingest_multiple_documents(pdf_paths):
    """
    Ingest multiple PDFs in batch
    """
    results = []
    
    for pdf_path in pdf_paths:
        filename = os.path.basename(pdf_path)
        result = ingest_document(pdf_path, filename)
        results.append(result)
    
    # Summary
    successful = sum(1 for r in results if r["status"] == "success")
    failed = len(results) - successful
    
    summary = {
        "total": len(results),
        "successful": successful,
        "failed": failed,
        "results": results
    }
    
    return summary
