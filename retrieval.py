# retrieval.py - Complete Advanced Query & Retrieval System with Answer Generation

import os
import re
import logging
from dotenv import load_dotenv
from models import get_embedding_model, get_reranker_model, get_qdrant_client
from utils import get_llm_model
import numpy as np

load_dotenv()
logger = logging.getLogger(__name__)


# ==================== QUERY DECOMPOSITION ====================

def decompose_query_with_llm(query):
    """
    Use LLM to understand user intent and decompose complex queries
    """
    model, tokenizer = get_llm_model()
    if model is None:
        logger.warning("LLM not available, using original query")
        return {
            "original_query": query,
            "intent": "search",
            "sub_queries": [query],
            "keywords": extract_keywords(query)
        }
    
    prompt = f"""Analyze this user query and break it down for better document search.

User Query: "{query}"

Return ONLY valid JSON with:
{{
    "intent": "factual/comparison/explanation/definition/list",
    "main_topic": "primary subject",
    "sub_queries": ["query1", "query2"],
    "keywords": ["key1", "key2", "key3"],
    "focus": "what the user wants to know"
}}

JSON:"""
    
    try:
        import torch
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=300,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response[len(prompt):].strip()
        
        # Extract JSON
        import json
        json_match = re.search(r'\{[^}]+\}', response, re.DOTALL)
        if json_match:
            analysis = json.loads(json_match.group(0))
            analysis['original_query'] = query
            logger.info(f"Query analysis: {analysis}")
            return analysis
        else:
            logger.warning("No JSON in LLM response")
            return default_query_analysis(query)
            
    except Exception as e:
        logger.error(f"Error in query decomposition: {e}")
        return default_query_analysis(query)


def default_query_analysis(query):
    """Fallback query analysis without LLM"""
    return {
        "original_query": query,
        "intent": "search",
        "main_topic": query,
        "sub_queries": [query],
        "keywords": extract_keywords(query),
        "focus": query
    }


def extract_keywords(text):
    """Simple keyword extraction"""
    # Remove common stop words
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'is', 'was', 'are', 'were', 'what', 'how', 'why', 'when', 'where', 'who'}
    words = re.findall(r'\b\w+\b', text.lower())
    keywords = [w for w in words if w not in stop_words and len(w) > 2]
    return keywords[:5]  # Top 5 keywords


# ==================== DENSE RETRIEVAL ====================

def dense_retrieval(query, top_k=50):
    """
    Semantic search using nomic-embed embeddings
    """
    try:
        embedding_model = get_embedding_model()
        client = get_qdrant_client()
        collection_name = os.getenv('QDRANT_COLLECTION_NAME')
        
        # Add query prefix
        prefix = os.getenv('EMBEDDING_PREFIX_QUERY', 'search_query:')
        prefixed_query = f"{prefix} {query}"
        
        # Generate query embedding
        logger.info(f"Dense retrieval for: {query}")
        query_vector = embedding_model.encode(prefixed_query, convert_to_numpy=True)
        
        # Search in Qdrant
        results = client.search(
            collection_name=collection_name,
            query_vector=query_vector.tolist(),
            limit=top_k,
            with_payload=True
        )
        
        logger.info(f"Dense retrieval found {len(results)} results")
        return results
        
    except Exception as e:
        logger.error(f"Error in dense retrieval: {e}")
        return []


# ==================== SPARSE RETRIEVAL (BM25) ====================

def sparse_retrieval(query, top_k=50):
    """
    Keyword-based search using BM25 algorithm
    """
    try:
        client = get_qdrant_client()
        collection_name = os.getenv('QDRANT_COLLECTION_NAME')
        
        # Get all documents (for small collections)
        # For large collections, you'd use a dedicated BM25 index
        points, _ = client.scroll(
            collection_name=collection_name,
            limit=1000,
            with_payload=True,
            with_vectors=False
        )
        
        if not points:
            return []
        
        # Simple BM25 scoring
        from rank_bm25 import BM25Okapi
        
        # Tokenize all documents
        corpus = [p.payload['chunk_text'].lower().split() for p in points]
        
        # Create BM25 index
        bm25 = BM25Okapi(corpus)
        
        # Tokenize query
        query_tokens = query.lower().split()
        
        # Get BM25 scores
        scores = bm25.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # Return top results with scores
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only return relevant results
                point = points[idx]
                point.score = float(scores[idx])
                results.append(point)
        
        logger.info(f"Sparse retrieval found {len(results)} results")
        return results
        
    except Exception as e:
        logger.error(f"Error in sparse retrieval: {e}")
        return []


# ==================== HYBRID RETRIEVAL ====================

def reciprocal_rank_fusion(results_lists, k=60):
    """
    Merge multiple ranked lists using Reciprocal Rank Fusion
    """
    scores = {}
    
    for results in results_lists:
        for rank, result in enumerate(results, 1):
            # Use point ID as key
            point_id = result.id
            
            if point_id not in scores:
                scores[point_id] = {
                    "result": result,
                    "score": 0
                }
            
            # RRF formula: 1 / (k + rank)
            scores[point_id]["score"] += 1 / (k + rank)
    
    # Sort by fused score
    sorted_results = sorted(
        scores.values(),
        key=lambda x: x["score"],
        reverse=True
    )
    
    # Update scores in results
    for item in sorted_results:
        item["result"].score = item["score"]
    
    return [item["result"] for item in sorted_results]


def hybrid_search(query, top_k=50):
    """
    Combine dense and sparse retrieval with RRF
    """
    logger.info(f"Hybrid search for: {query}")
    
    # Get both types of results
    dense_results = dense_retrieval(query, top_k=top_k)
    sparse_results = sparse_retrieval(query, top_k=top_k)
    
    # Fuse results
    fused_results = reciprocal_rank_fusion(
        [dense_results, sparse_results],
        k=60
    )
    
    logger.info(f"Hybrid search fused to {len(fused_results)} results")
    return fused_results[:top_k]


# ==================== CONTEXT EXPANSION ====================

def expand_context(chunks, window=1):
    """
    Fetch neighboring chunks for better context
    """
    try:
        client = get_qdrant_client()
        collection_name = os.getenv('QDRANT_COLLECTION_NAME')
        
        expanded = []
        seen = set()
        
        for chunk in chunks:
            doc_id = chunk.payload['doc_id']
            chunk_idx = chunk.payload['chunk_index']
            
            # Fetch neighbors: chunk-1, chunk, chunk+1
            for offset in range(-window, window + 1):
                neighbor_idx = chunk_idx + offset
                key = f"{doc_id}_{neighbor_idx}"
                
                if key not in seen:
                    # Search for this specific chunk
                    neighbors, _ = client.scroll(
                        collection_name=collection_name,
                        scroll_filter={
                            "must": [
                                {"key": "doc_id", "match": {"value": doc_id}},
                                {"key": "chunk_index", "match": {"value": neighbor_idx}}
                            ]
                        },
                        limit=1,
                        with_payload=True
                    )
                    
                    if neighbors:
                        expanded.append(neighbors[0])
                        seen.add(key)
        
        logger.info(f"Context expansion: {len(chunks)} → {len(expanded)} chunks")
        return expanded
        
    except Exception as e:
        logger.error(f"Error in context expansion: {e}")
        return chunks


# ==================== RERANKING ====================

def rerank_results(query, chunks, top_k=10):
    """
    Rerank using cross-encoder for better relevance
    Returns list of dicts: [{'chunk': Record, 'rerank_score': float}, ...]
    """
    try:
        reranker = get_reranker_model()
        
        # Prepare pairs for cross-encoder
        pairs = [[query, chunk.payload['chunk_text']] for chunk in chunks]
        
        logger.info(f"Reranking {len(pairs)} chunks...")
        
        # Get relevance scores
        scores = reranker.predict(pairs)
        
        # Sort by score
        ranked_indices = np.argsort(scores)[::-1]
        
        # Create reranked results with scores stored in a dict
        reranked = []
        for idx in ranked_indices[:top_k]:
            chunk = chunks[idx]
            chunk_data = {
                'chunk': chunk,
                'rerank_score': float(scores[idx])
            }
            reranked.append(chunk_data)
        
        logger.info(f"Reranking complete, top {len(reranked)} selected")
        return reranked
        
    except Exception as e:
        logger.error(f"Error in reranking: {e}")
        # Return chunks wrapped in dict format
        return [{'chunk': c, 'rerank_score': 0.0} for c in chunks[:top_k]]


# ==================== DEDUPLICATION & MERGING ====================

def deduplicate_and_merge(chunk_data_list, max_final=5):
    """
    Remove duplicates and merge consecutive chunks from same document
    
    Args:
        chunk_data_list: list of {'chunk': Record, 'rerank_score': float}
        max_final: maximum number of final results
    
    Returns:
        list of {'chunk': Record, 'rerank_score': float, 'merged_text': str (optional)}
    """
    # Group by document
    by_doc = {}
    for chunk_data in chunk_data_list:
        chunk = chunk_data['chunk']
        doc_id = chunk.payload['doc_id']
        if doc_id not in by_doc:
            by_doc[doc_id] = []
        by_doc[doc_id].append(chunk_data)
    
    # Sort each document's chunks by index
    for doc_id in by_doc:
        by_doc[doc_id].sort(key=lambda x: x['chunk'].payload['chunk_index'])
    
    # Merge consecutive chunks
    merged = []
    for doc_id, doc_chunk_data in by_doc.items():
        current_group = [doc_chunk_data[0]]
        
        for i in range(1, len(doc_chunk_data)):
            prev_idx = doc_chunk_data[i-1]['chunk'].payload['chunk_index']
            curr_idx = doc_chunk_data[i]['chunk'].payload['chunk_index']
            
            # If consecutive, add to group
            if curr_idx == prev_idx + 1:
                current_group.append(doc_chunk_data[i])
            else:
                # Save group and start new
                merged.append(merge_chunk_group(current_group))
                current_group = [doc_chunk_data[i]]
        
        # Don't forget last group
        merged.append(merge_chunk_group(current_group))
    
    # Sort by rerank score
    merged.sort(key=lambda x: x['rerank_score'], reverse=True)
    
    logger.info(f"Merged to {len(merged)} final chunks")
    return merged[:max_final]


def merge_chunk_group(chunk_data_list):
    """
    Merge consecutive chunks into one
    
    Args:
        chunk_data_list: list of {'chunk': Record, 'rerank_score': float}
    
    Returns:
        dict with merged data
    """
    if len(chunk_data_list) == 1:
        return chunk_data_list[0]
    
    # Combine text from all chunks
    merged_text = " ".join([cd['chunk'].payload['chunk_text'] for cd in chunk_data_list])
    
    # Use best rerank score
    best_score = max([cd['rerank_score'] for cd in chunk_data_list])
    
    # Use first chunk as base
    first_chunk = chunk_data_list[0]['chunk']
    
    # Create merged result
    merged_data = {
        'chunk': first_chunk,
        'rerank_score': best_score,
        'merged_text': merged_text,
        'merged_from': [cd['chunk'].payload['chunk_index'] for cd in chunk_data_list]
    }
    
    return merged_data


# ==================== ANSWER GENERATION ====================

def generate_answer(query, retrieved_results):
    """
    Generate a natural language answer using LLM based on retrieved chunks
    """
    model, tokenizer = get_llm_model()
    
    if model is None or not retrieved_results:
        logger.warning("LLM not available or no results for answer generation")
        return None
    
    # Prepare context from top chunks
    max_tokens = int(os.getenv('MAX_TOKENS_TO_LLM', '1500'))
    context_parts = []
    total_length = 0
    
    for i, result in enumerate(retrieved_results[:3], 1):  # Use top 3 chunks
        text = result['chunk_text']
        # Rough token estimate: 1 token ≈ 4 chars
        if total_length + len(text) < max_tokens * 4:
            title = result['metadata'].get('title', 'Document')
            context_parts.append(f"[Source {i} - {title}]:\n{text}")
            total_length += len(text)
    
    context = "\n\n".join(context_parts)
    
#     # FIXED: 3-layer structured prompt
    prompt = f"""You are a helpful assistant. Answer the user's question using only the provided sources.

User Question: {query}

Sources:
{context}

Instructions:
1. Structure your answer in THREE clear sections using Markdown headers:
   ## Introduction
   ## Detailed Answer  
   ## Summary
   
   
2. ## Introduction: 1-2 sentences giving the core answer upfront.
3. ## Detailed Answer: 10-12 sentences with key facts, examples, and explanations. Make it as detail as possible
4. ## Summary: 1-2 sentences recapping the most important points.
5. Begin each section naturally (e.g., "The retrieval pipeline processes queries through...")
6. Use only information from the sources above - do not add external knowledge.
7. Write naturally and professionally in complete sentences.
8. If sources lack the answer, state in Introduction: "The provided documents do not contain this information." and keep other sections brief.

Your Answer:"""


    
    try:
        import torch
        
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=int(os.getenv('ANSWER_MAX_TOKENS', '4096')),  # INCREASED
                temperature=float(os.getenv('ANSWER_TEMPERATURE', '0.3')),
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # FIXED: Extract FULL structured answer
        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the answer part AFTER the prompt
        if "Your Answer:" in full_response:
            answer = full_response.split("Your Answer:")[-1].strip()
        else:
            answer = full_response[len(prompt):].strip()
        
        # FIXED: Preserve COMPLETE 3-section structure - NO truncation!
        # Only clean excessive whitespace, keep all Markdown sections
        answer = re.sub(r'^\s+|\s+$', '', answer, flags=re.MULTILINE)
        
        # Ensure proper formatting (capitalize if no header)
        if answer and not answer.strip().startswith('## '):
            if answer and not answer[0].isupper():
                answer = answer[0].upper() + answer[1:]
        
        # ENHANCED logging to verify full structure
        logger.info(f"Generated answer length: {len(answer)} chars")
        logger.info(f"Answer preview: {answer[:300]}...")
        
        return answer
        
    except Exception as e:
        logger.error(f"Error generating answer: {e}")
        return None

# ==================== COMPLETE RETRIEVAL PIPELINE ====================

def retrieve(query):
    """
    Complete retrieval pipeline with query decomposition and answer generation
    
    Steps:
    1. Query decomposition (understand intent)
    2. Hybrid search (dense + sparse)
    3. Context expansion (get neighbors)
    4. Reranking (cross-encoder)
    5. Deduplication & merging
    6. Answer generation (LLM)
    
    Returns:
        dict with status, answer, query_analysis, and formatted sources
    """
    logger.info(f"Starting retrieval for query: {query}")
    
    # Step 1: Analyze query
    query_analysis = decompose_query_with_llm(query)
    
    # Step 2: Hybrid search (use original query for now)
    top_k_hybrid = int(os.getenv('HYBRID_TOP_K', '50'))
    hybrid_results = hybrid_search(query, top_k=top_k_hybrid)
    
    if not hybrid_results:
        return {
            "status": "no_results",
            "query": query,
            "answer": "I couldn't find any relevant documents for your query.",
            "query_analysis": query_analysis,
            "num_results": 0,
            "sources": []
        }
    
    # Step 3: Context expansion
    context_window = int(os.getenv('CONTEXT_WINDOW', '1'))
    expanded_results = expand_context(hybrid_results, window=context_window)
    
    # Step 4: Reranking (returns list of dicts with chunk and score)
    reranker_top_k = int(os.getenv('RERANKER_TOP_K', '10'))
    reranked_results = rerank_results(query, expanded_results, top_k=reranker_top_k)
    
    # Step 5: Deduplication & merging
    final_chunks_count = int(os.getenv('FINAL_CHUNKS_TO_LLM', '5'))
    final_results = deduplicate_and_merge(reranked_results, max_final=final_chunks_count)
    
    # Format results
    formatted_results = []
    for chunk_data in final_results:
        chunk = chunk_data['chunk']
        # Use merged_text if available, otherwise use original
        text = chunk_data.get('merged_text', chunk.payload['chunk_text'])
        
        formatted_results.append({
            "chunk_text": text,
            "rerank_score": chunk_data['rerank_score'],
            "metadata": {
                "doc_id": chunk.payload['doc_id'],
                "filename": chunk.payload['filename'],
                "title": chunk.payload.get('title', 'Unknown'),
                "author": chunk.payload.get('author', 'Unknown'),
                "chunk_index": chunk.payload['chunk_index'],
                "merged_from": chunk_data.get('merged_from', [chunk.payload['chunk_index']])
            }
        })
    
    # Step 6: Generate natural language answer
    answer = generate_answer(query, formatted_results)
    
    # If answer generation failed, provide a default
    if not answer:
        answer = "Based on the documents, I found relevant information but couldn't generate a concise answer. Please check the sources below."
    
    return {
        "status": "success",
        "query": query,
        "answer": answer,
        "query_analysis": query_analysis,
        "num_results": len(formatted_results),
        "sources": formatted_results
    }
