# main.py
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
import logging

from models import initialize_collection
from ingestion import ingest_document, ingest_multiple_documents
from retrieval import retrieve


load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask
app = Flask(__name__)
CORS(app)

# Configuration
app.config['UPLOAD_FOLDER'] = os.getenv('UPLOAD_FOLDER', './uploads')
app.config['MAX_CONTENT_LENGTH'] = int(os.getenv('MAX_UPLOAD_SIZE', '50')) * 1024 * 1024  # MB to bytes

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize Qdrant collection on startup
try:
    collection_name = initialize_collection()
    logger.info(f"Qdrant collection '{collection_name}' ready")
except Exception as e:
    logger.error(f"Failed to initialize Qdrant: {e}")


def allowed_file(filename):
    """Check if file is PDF"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() == 'pdf'


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "service": "RAG Ingestion API",
        "qdrant_host": os.getenv('QDRANT_HOST'),
        "qdrant_port": os.getenv('QDRANT_PORT')
    })


@app.route('/ingest', methods=['POST'])
def ingest_single():
    """
    Ingest a single PDF file
    
    Body: multipart/form-data with 'file' field
    """
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        if not allowed_file(file.filename):
            return jsonify({"error": "Only PDF files allowed"}), 400
        
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        logger.info(f"File saved: {filepath}")
        
        # Ingest document
        result = ingest_document(filepath, filename)
        
        # Clean up file after ingestion
        if os.path.exists(filepath):
            os.remove(filepath)
        
        if result["status"] == "success":
            return jsonify(result), 200
        else:
            return jsonify(result), 500
            
    except Exception as e:
        logger.error(f"Error in /ingest endpoint: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/ingest/batch', methods=['POST'])
def ingest_batch():
    """
    Ingest multiple PDF files
    
    Body: multipart/form-data with multiple 'files' fields
    """
    try:
        # Check if files are present
        if 'files' not in request.files:
            return jsonify({"error": "No files provided"}), 400
        
        files = request.files.getlist('files')
        
        if not files:
            return jsonify({"error": "No files selected"}), 400
        
        # Save all files
        filepaths = []
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                filepaths.append(filepath)
                logger.info(f"File saved: {filepath}")
        
        if not filepaths:
            return jsonify({"error": "No valid PDF files"}), 400
        
        # Ingest all documents
        summary = ingest_multiple_documents(filepaths)
        
        # Clean up files
        for filepath in filepaths:
            if os.path.exists(filepath):
                os.remove(filepath)
        
        return jsonify(summary), 200
        
    except Exception as e:
        logger.error(f"Error in /ingest/batch endpoint: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/collection/info', methods=['GET'])
def collection_info():
    """Get information about Qdrant collection"""
    try:
        from models import get_qdrant_client
        
        client = get_qdrant_client()
        collection_name = os.getenv('QDRANT_COLLECTION_NAME')
        
        info = client.get_collection(collection_name)
        
        return jsonify({
            "collection_name": collection_name,
            "vectors_count": info.vectors_count,
            "points_count": info.points_count,
            "status": info.status
        }), 200
        
    except Exception as e:
        logger.error(f"Error getting collection info: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/search', methods=['POST'])
def search():
    """
    Semantic search with query decomposition and reranking
    
    Body: {"query": "your question here"}
    """
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({"error": "Missing 'query' in request body"}), 400
        
        query = data['query']
        
        if not query.strip():
            return jsonify({"error": "Query cannot be empty"}), 400
        
        logger.info(f"Search query: {query}")
        
        # Run retrieval pipeline
        results = retrieve(query)
        
        return jsonify(results), 200
        
    except Exception as e:
        logger.error(f"Error in search: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/search/simple', methods=['POST'])
def search_simple():
    """
    Simple semantic search without query decomposition
    Faster but less intelligent
    
    Body: {"query": "your question here"}
    """
    try:
        from retrieval import hybrid_search, rerank_results
        
        data = request.get_json()
        query = data.get('query', '')
        
        if not query:
            return jsonify({"error": "Missing query"}), 400
        
        # Just hybrid search + reranking
        results = hybrid_search(query, top_k=20)
        reranked = rerank_results(query, results, top_k=5)
        
        formatted = []
        for chunk in reranked:
            formatted.append({
                "chunk_text": chunk.payload['chunk_text'],
                "score": getattr(chunk, 'rerank_score', 0),
                "filename": chunk.payload['filename'],
                "title": chunk.payload.get('title')
            })
        
        return jsonify({
            "query": query,
            "num_results": len(formatted),
            "results": formatted
        }), 200
        
    except Exception as e:
        logger.error(f"Error in simple search: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    host = os.getenv('API_HOST', '0.0.0.0')
    port = int(os.getenv('API_PORT', '12005'))
    
    logger.info(f"Starting RAG Ingestion API on {host}:{port}")
    app.run(host=host, port=port, debug=True)
