import json
import os
import re

def filter_and_count_cached_data(claim_json_path, evidence_json_path, banned_keywords):
    # 1. Load kedua file JSON cache
    with open(claim_json_path, 'r', encoding='utf-8') as f:
        claims_cache = json.load(f)
        
    with open(evidence_json_path, 'r', encoding='utf-8') as f:
        evidence_cache = json.load(f)

    # Convert keywords ke lowercase untuk case-insensitive matching
    banned_keywords = [word.lower() for word in banned_keywords]

    def extract_id(path_key):
        """Mengekstrak numeric ID dari nama file (misal '1827' dari '1827_picture2.png')"""
        filename = os.path.basename(path_key)
        match = re.match(r'^(\d+)_', filename)
        return match.group(1) if match else None

    def contains_banned(text):
        """Mengecek apakah ada banned keyword di dalam text value"""
        if not isinstance(text, str):
            return False
        text_lower = text.lower()
        return any(word in text_lower for word in banned_keywords)

    # Set untuk tracking data masing-masing
    all_claim_ids = set()
    all_evidence_ids = set()
    banned_claim_ids = set()
    banned_evidence_ids = set()

    # 2. Parse Claims Cache
    for path, value in claims_cache.items():
        item_id = extract_id(path)
        if item_id:
            all_claim_ids.add(item_id)
            if contains_banned(value):
                banned_claim_ids.add(item_id)

    # 3. Parse Evidence Cache
    for path, value in evidence_cache.items():
        item_id = extract_id(path)
        if item_id:
            all_evidence_ids.add(item_id)
            if contains_banned(value):
                banned_evidence_ids.add(item_id)

    # 4. Kalkulasi statistik jumlah masing-masing
    # Gabungan semua ID unik yang melanggar aturan (di claim ATAU di evidence)
    total_invalid_ids = banned_claim_ids | banned_evidence_ids
    
    # ID yang ada di kedua file cache (irisan/intersection)
    common_ids = all_claim_ids & all_evidence_ids
    
    # ID final yang ada di kedua file dan bersih dari banned keywords
    valid_ids = sorted(list(common_ids - total_invalid_ids))
    
    # 5. Cetak Ringkasan Jumlah Masing-Masing Kategori
    print("================ STATISTIK DATA ================")
    print(f"Total ID unik di claim-cache.json      : {len(all_claim_ids)}")
    print(f"Total ID unik di evidence-cache.json   : {len(all_evidence_ids)}")
    print(f"Total ID yang ada di kedua file        : {len(common_ids)}")
    print("-" * 48)
    print(f"ID mengandung banned word di Claim     : {len(banned_claim_ids)}")
    print(f"ID mengandung banned word di Evidence  : {len(banned_evidence_ids)}")
    print(f"Total ID unik yang di-blacklist (total): {len(total_invalid_ids)}")
    print("-" * 48)
    print(f"JUMLAH ID AKHIR YANG VALID             : {len(valid_ids)}")
    print("================================================")
    
    return valid_ids

# --- Contoh Penggunaan ---
if __name__ == "__main__":
    # Tentukan kata-kata terlarang di sini
    BANNED_WORDS = ["hoax", "hoaks"]
    
    # Jalankan fungsi filter dan cetak hasilnya
    clean_ids = filter_and_count_cached_data('data/claim_cache.json', 'data/evidence_cache.json', BANNED_WORDS)
    
    print("\nList ID yang Valid:")
    print(clean_ids)