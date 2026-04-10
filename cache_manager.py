import os
import json
import hashlib
import asyncio
# Import your image captioning functions from your util file
from util import generate_image_captions_for_evidence_async, generate_image_captions_for_claim_async

# ---------------------------------------------------------------------------
# Caching System Configuration
# ---------------------------------------------------------------------------
claim_lock = asyncio.Lock()
evidence_lock = asyncio.Lock()
CLAIM_CACHE_FILE = f"data/claim_caption_cache_Qwen3.5-35B-A3B-GPTQ-Int4.json"
EVIDENCE_CACHE_FILE = f"data/evidence_caption_cache_Qwen3.5-35B-A3B-GPTQ-Int4.json"

def load_cache(filepath: str) -> dict:
    """Loads a JSON cache file from disk if it exists."""
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    # print(f"[Cache Manager] No cache found at {filepath}. Starting with an empty cache.")
    return {}

def save_cache(filepath: str, cache_dict: dict):
    temp_file = filepath + ".tmp"
    with open(temp_file, 'w', encoding='utf-8') as f:
        json.dump(cache_dict, f, indent=4, ensure_ascii=False)
    os.replace(temp_file, filepath)

# Initialize the caches in memory when this module is imported
# print("[Cache Manager] Loading caches...")
# print(f" - Claim Cache: {CLAIM_CACHE_FILE}")
# print(f" - Evidence Cache: {EVIDENCE_CACHE_FILE}")
claim_cache = load_cache(CLAIM_CACHE_FILE)
evidence_cache = load_cache(EVIDENCE_CACHE_FILE)

# ---------------------------------------------------------------------------
# Main Cache Access Functions
# ---------------------------------------------------------------------------
async def get_cached_claim_caption_async(image_path: str, claim_text: str) -> str:
    """
    Checks the cache for a claim image caption. 
    If not found, calls the API and saves the result to the cache.
    """
    cache_key = str(image_path)
    async with claim_lock: # Antre buat ngecek/nulis file
        if cache_key in claim_cache:
            return claim_cache[cache_key]
            
    caption = await generate_image_captions_for_claim_async(image_path, claim_text)
    
    async with claim_lock: # Antre lagi buat simpan
        claim_cache[cache_key] = caption
        save_cache(CLAIM_CACHE_FILE, claim_cache)
    return caption

async def get_cached_evidence_caption_async(image_path: str, optional_context: str) -> str:
    """
    Checks the cache for an evidence image caption using a hashed context. 
    If not found, calls the API and saves the result to the cache.
    """
    context_hash = hashlib.md5(optional_context.encode('utf-8')).hexdigest()
    cache_key = f"{image_path}_{context_hash}"
    
    async with evidence_lock:
        if cache_key in evidence_cache:
            return evidence_cache[cache_key]
        
    print(f"[API CALL] Generating Evidence Caption for {image_path}...")
    caption = await generate_image_captions_for_evidence_async(
        evidence_image_path=image_path, 
        optional_context=optional_context
    )

    async with evidence_lock:
        if cache_key not in evidence_cache:
            evidence_cache[cache_key] = caption
            save_cache(EVIDENCE_CACHE_FILE, evidence_cache)
    
    return caption