import os
import json
import hashlib
import asyncio
from util import generate_image_captions_for_evidence_async, generate_image_captions_for_claim_async

class ImageCacheManager:
    def __init__(self, claim_cache_file: str, evidence_cache_file: str):
        """Initialize the cache manager with specific file paths."""
        self.CLAIM_CACHE_FILE = claim_cache_file
        self.EVIDENCE_CACHE_FILE = evidence_cache_file
        
        # Each instance gets its own async locks
        self.claim_lock = asyncio.Lock()
        self.evidence_lock = asyncio.Lock()
        
        # Load caches into memory upon instantiation
        self.claim_cache = self._load_cache(self.CLAIM_CACHE_FILE)
        self.evidence_cache = self._load_cache(self.EVIDENCE_CACHE_FILE)

        self.use_cache = True

    def _load_cache(self, filepath: str) -> dict:
        """Loads a JSON cache file from disk if it exists."""
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    def _save_cache(self, filepath: str, cache_dict: dict):
        """Safely saves the JSON cache file."""
        temp_file = filepath + ".tmp"
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(cache_dict, f, indent=4, ensure_ascii=False)
        os.replace(temp_file, filepath)

    async def get_cached_claim_caption_async(self, image_path: str, claim_text: str = None) -> str:
        cache_key = str(image_path)
        
        if self.use_cache:
            async with self.claim_lock: 
                if cache_key in self.claim_cache:
                    return self.claim_cache[cache_key]
        print(f"[API CALL] Generating Claim Caption for {image_path}...")        
        caption = await generate_image_captions_for_claim_async(image_path, claim_text)
        
        if self.use_cache:
            async with self.claim_lock: 
                self.claim_cache[cache_key] = caption
                self._save_cache(self.CLAIM_CACHE_FILE, self.claim_cache)
            
        return caption

    async def get_cached_evidence_caption_async(self, image_path: str, optional_context: str = None) -> str:
        # context_hash = hashlib.md5(optional_context.encode('utf-8')).hexdigest()
        cache_key = f"{image_path}"
        if self.use_cache:
            async with self.evidence_lock:
                if cache_key in self.evidence_cache:
                    return self.evidence_cache[cache_key]
            
        print(f"[API CALL] Generating Evidence Caption for {image_path}...")
        caption = await generate_image_captions_for_evidence_async(
            evidence_image_path=image_path, 
            optional_context=optional_context
        )

        if self.use_cache:
            async with self.evidence_lock:
                if cache_key not in self.evidence_cache:
                    self.evidence_cache[cache_key] = caption
                    self._save_cache(self.EVIDENCE_CACHE_FILE, self.evidence_cache)
        
        return caption