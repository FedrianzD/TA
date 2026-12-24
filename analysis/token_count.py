import os
import sys
import requests

# This script lives in analysis/ but imports pipeline modules from ../src
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from util import resolve_image_path
from vector_store import vector_store

def get_ollama_token_count(text: str, model_name: str = "qwen3.5:35b") -> int:
    # Use the official Ollama port 11434
    url = "http://localhost:11435/api/generate" 
    
    payload = {
        "model": model_name,
        "prompt": text,
        "stream": False,  # Ensures we get the complete json response with metrics
        "options": {
            "num_predict": 1  # Minimizes output tokens to save processing time
        }
    }
    
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        
        response_data = response.json()
        
        # From Ollama docs: prompt_eval_count is how many input tokens were processed
        token_count = response_data.get("prompt_eval_count", 0)
        return token_count
        
    except requests.exceptions.RequestException as e:
        print(f"Error connecting to Ollama: {e}")
        return 0

# --- Test ---
text_claim = """pancasila diterjemahkan ke dalam bahasa mandarin.,"tidak hanya mandarin, total ada lima bahasa asing yang diajarkan, yaitu inggris, prancis, arab, jepang, dan mandarin. narasi pak jokowi yang mulia bisa menjelaskan bahwa tidak ada masalah dengan kapolri di indonesia. kenapa pancasila diubah menjadi bahasa cina? saya tidak ikhlas, pak. yang mendirikan pancasila itu para ulama. kenapa jadi berubah menjadi bahasa asing? ini sangat miris, pak, didengarnya. jadi, seolah-olah menjadi antek asing. sangat vulgar. coba tunjukkan bahasa lainnya, seperti arab, inggris, atau prancis. mungkin saya salah, tetapi saya yakin jika berbahasa arab, pasti sudah dibilang radikal. cadar dan celana cingkrang saja bermasalah, apalagi jika menggunakan bahasa arab."""
query = f"Instruct: Retrieve evidence helpful to verify the claim.\n\nQuery:\n{text_claim}"
docs = vector_store.similarity_search(query, k=7)

docs_by_key = {}
for doc in docs:
    original_id = doc.metadata.get("original_id")
    evidence_id = doc.metadata.get("evidence_id")
    picture2_path = doc.metadata.get("picture2_path", []) 
    evidence_caption = doc.metadata.get("picture2_caption", None)

    # The Composite Key: Group only if both match
    key = (original_id, evidence_id)
    
    if key not in docs_by_key:
        docs_by_key[key] = {
            "chunks": [],
            "picture2_path": picture2_path,
            "picture2_caption": evidence_caption
        }
    
    # Store both the text and its original chunk_id from metadata
    docs_by_key[key]["chunks"].append({
        "chunk_id": doc.metadata.get("chunk_id"),
        "text": doc.page_content
    })

evidence_sections = []
evidence_sections_json = []
evidence_counter = 1 

# --- EVIDENCE PROCESSING ---
for (original_id, evidence_id), data in docs_by_key.items():
    chunks_data = data["chunks"]
    picture2_path = data["picture2_path"]
    evidence_caption = data["picture2_caption"]

    # Initialize JSON log for this specific evidence unit
    evidence_json = {
        "evidence_index": evidence_counter,
        "original_id": original_id,
        "evidence_id": evidence_id, # Added to log
        "resolved_image_path": None,
        "image_caption": None,
        "chunks": []
    }

    section_parts = [f"=== BUKTI {evidence_counter} ==="]

    # Image Captioning
    pic_path = resolve_image_path(picture2_path, "picture-2")
    evidence_json["resolved_image_path"] = pic_path   
    formatted_caption = f"Deskripsi Visual Gambar Bukti {evidence_counter}: {evidence_caption}"
    section_parts.append(formatted_caption)
    evidence_json["image_caption"] = evidence_caption

    # Text Chunks
    section_parts.append(f"Potongan Teks Bukti {evidence_counter}:")
    for chunk_item in chunks_data:
        # We use the internal chunk_id for the sub-index
        display_id = f"{evidence_counter}.{chunk_item['chunk_id']}"
        section_parts.append(f"[{display_id}] {chunk_item['text']}")
        
        evidence_json["chunks"].append({
            "chunk_id": display_id,
            "text_content": chunk_item['text']
        })
        
    evidence_sections.append("\n".join(section_parts))
    evidence_sections_json.append(evidence_json) 
    evidence_counter += 1

evidence_combined = "\n\n".join(evidence_sections)
context_length = get_ollama_token_count(evidence_combined)

print(f"Context Length: {context_length} tokens")