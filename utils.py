# utils.py - UPDATED with direct LLM loading

import os
import re
import uuid
import json
from datetime import datetime
from dotenv import load_dotenv
import logging

load_dotenv()
logger = logging.getLogger(__name__)

# Global LLM instance
_llm_model = None
_llm_tokenizer = None


def get_llm_model():
    """Load LLM model directly (singleton)"""
    global _llm_model, _llm_tokenizer
    
    llm_enabled = os.getenv('LLM_ENABLED', 'false').lower() == 'true'
    if not llm_enabled:
        return None, None
    
    if _llm_model is None:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        
        model_name = os.getenv('LLM_MODEL', 'meta-llama/Llama-3.2-3B-Instruct')
        logger.info(f"Loading LLM model: {model_name}")
        
        _llm_tokenizer = AutoTokenizer.from_pretrained(model_name)
        _llm_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True
        )
        
        logger.info("LLM model loaded successfully")
    
    return _llm_model, _llm_tokenizer


def extract_metadata_with_llm(text):
    """
    Extract metadata from document header using LLM (direct)
    """
    llm_enabled = os.getenv('LLM_ENABLED', 'false').lower() == 'true'
    
    if not llm_enabled:
        logger.info("LLM metadata extraction disabled, using defaults")
        return generate_default_metadata()
    
    # Get LLM
    model, tokenizer = get_llm_model()
    if model is None:
        return generate_default_metadata()
    
    # Limit text to first N characters
    max_chars = int(os.getenv('METADATA_PROMPT_MAX_CHARS', '1000'))
    header_text = text[:max_chars]
    
    # Prompt for LLM
    prompt = f"""Extract metadata from this document header. Return ONLY valid JSON.

Document header:
{header_text}

Required JSON format:
{{
    "title": "document title or 'Unknown'",
    "author": "author name or 'Unknown'",
    "date": "date or 'Unknown'",
    "document_type": "report/paper/manual/financial/other",
    "has_metadata": true/false
}}

If NO metadata exists, return:
{{
    "title": "Unknown",
    "author": "Unknown",
    "date": "Unknown",
    "document_type": "other",
    "has_metadata": false
}}

JSON:"""
    
    try:
        import torch
        
        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=int(os.getenv('LLM_MAX_TOKENS', '512')),
                temperature=float(os.getenv('LLM_TEMPERATURE', '0.1')),
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract JSON from response (remove prompt)
        response = response[len(prompt):].strip()
        
        # Find JSON in response
        json_match = re.search(r'\{[^}]+\}', response, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            metadata = json.loads(json_str)
            logger.info(f"Extracted metadata: {metadata}")
            return metadata
        else:
            logger.warning("No JSON found in LLM response")
            return generate_default_metadata()
            
    except Exception as e:
        logger.error(f"Error extracting metadata with LLM: {e}")
        return generate_default_metadata()


def generate_default_metadata():
    """Generate default metadata when LLM is disabled or fails"""
    return {
        "title": "Unknown",
        "author": "Unknown",
        "date": "Unknown",
        "document_type": "other",
        "has_metadata": False
    }


def clean_text(text):
    """Clean extracted text"""
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters but keep punctuation
    text = re.sub(r'[^\w\s.,;:!?()\-"]', '', text)
    return text.strip()


def remove_header_section(text, metadata):
    """
    Remove metadata/header section from document if detected
    """
    if not metadata.get('has_metadata', False):
        logger.info("No metadata detected, keeping full text")
        return text
    
    logger.info("Metadata detected, attempting to remove header section")
    
    lines = text.split('\n')
    
    # Heuristic detection
    content_start = 0
    
    for i, line in enumerate(lines[:20]):  # Check first 20 lines
        line = line.strip()
        
        # Skip empty lines
        if not line:
            continue
        
        # Check if line looks like metadata (Key: Value)
        if ':' in line and len(line) < 150:
            parts = line.split(':', 1)
            if len(parts) == 2 and len(parts[0].split()) <= 3:
                # Looks like metadata
                content_start = i + 1
                continue
        
        # If we see a substantial line without ":", content has started
        if len(line) > 50 and ':' not in line:
            break
    
    if content_start > 0:
        logger.info(f"Removing first {content_start} lines (heuristic)")
        return '\n'.join(lines[content_start:])
    
    # Fallback: return original text
    logger.info("Could not determine header end, keeping full text")
    return text


def generate_document_id():
    """Generate unique document ID"""
    return str(uuid.uuid4())


def estimate_tokens(text):
    """Rough token estimation"""
    return int(len(text.split()) * 1.3)


def get_timestamp():
    """Get current timestamp"""
    return datetime.now().isoformat()
