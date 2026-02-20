# models.py
import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import logging

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model instances (lazy loading)
_embedding_model = None
_reranker_model = None
_qdrant_client = None


def get_embedding_model():
    """Initialize and return embedding model (singleton)"""
    global _embedding_model
    if _embedding_model is None:
        model_name = os.getenv('EMBEDDING_MODEL')
        logger.info(f"Loading embedding model: {model_name}")
        _embedding_model = SentenceTransformer(model_name, trust_remote_code=True)
        logger.info("Embedding model loaded successfully")
    return _embedding_model


def get_reranker_model():
    """Initialize and return reranker model (singleton)"""
    global _reranker_model
    if _reranker_model is None:
        model_name = os.getenv('RERANKER_MODEL')
        logger.info(f"Loading reranker model: {model_name}")
        _reranker_model = CrossEncoder(model_name)
        logger.info("Reranker model loaded successfully")
    return _reranker_model


def get_qdrant_client():
    """Initialize and return Qdrant client (singleton)"""
    global _qdrant_client
    if _qdrant_client is None:
        host = os.getenv('QDRANT_HOST')
        port = int(os.getenv('QDRANT_PORT'))
        logger.info(f"Connecting to Qdrant at {host}:{port}")
        _qdrant_client = QdrantClient(host=host, port=port)
        logger.info("Qdrant client connected successfully")
    return _qdrant_client


def initialize_collection():
    """Create Qdrant collection if it doesn't exist"""
    client = get_qdrant_client()
    collection_name = os.getenv('QDRANT_COLLECTION_NAME')
    dimension = int(os.getenv('EMBEDDING_DIMENSION', '768'))
    
    # Check if collection exists
    collections = client.get_collections().collections
    collection_exists = any(c.name == collection_name for c in collections)
    
    if not collection_exists:
        logger.info(f"Creating collection: {collection_name}")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=dimension,
                distance=Distance.COSINE
            )
        )
        logger.info("Collection created successfully")
    else:
        logger.info(f"Collection {collection_name} already exists")
    
    return collection_name
