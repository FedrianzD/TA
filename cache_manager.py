import os
import json
import hashlib

# Import your image captioning functions from your util file
from util import generate_image_captions_for_evidence, generate_image_captions_for_claim

# ---------------------------------------------------------------------------
# Caching System Configuration
# ---------------------------------------------------------------------------
CLAIM_CACHE_FILE = "data/claim_caption_cache.json"
EVIDENCE_CACHE_FILE = "data/evidence_caption_cache.json"

def load_cache(filepath: str) -> dict:
    """Loads a JSON cache file from disk if it exists."""
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def save_cache(filepath: str, cache_dict: dict):
    """Saves a dictionary to a JSON cache file, creating directories if needed."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(cache_dict, f, indent=4, ensure_ascii=False)

# Initialize the caches in memory when this module is imported
claim_cache = load_cache(CLAIM_CACHE_FILE)
evidence_cache = load_cache(EVIDENCE_CACHE_FILE)

# ---------------------------------------------------------------------------
# Main Cache Access Functions
# ---------------------------------------------------------------------------
def get_cached_claim_caption(image_path: str, claim_text: str) -> str:
    """
    Checks the cache for a claim image caption. 
    If not found, calls the API and saves the result to the cache.
    """
    cache_key = str(image_path)
    
    if cache_key in claim_cache:
        return claim_cache[cache_key]
    
    print(f"[API CALL] Generating Claim Caption for {image_path}...")
    caption = generate_image_captions_for_claim(image_path, claim_text)
    
    claim_cache[cache_key] = caption
    save_cache(CLAIM_CACHE_FILE, claim_cache)
    
    return caption

def get_cached_evidence_caption(image_path: str, optional_context: str) -> str:
    """
    Checks the cache for an evidence image caption using a hashed context. 
    If not found, calls the API and saves the result to the cache.
    """
    # Hash the context so we can store it cleanly as a dictionary key
    context_hash = hashlib.md5(optional_context.encode('utf-8')).hexdigest()
    cache_key = f"{image_path}_{context_hash}"
    
    if cache_key in evidence_cache:
        return evidence_cache[cache_key]
        
    print(f"[API CALL] Generating Evidence Caption for {image_path}...")
    caption = generate_image_captions_for_evidence(
        evidence_image_path=image_path, 
        optional_context=optional_context
    )
    
    evidence_cache[cache_key] = caption
    save_cache(EVIDENCE_CACHE_FILE, evidence_cache)
    
    return caption