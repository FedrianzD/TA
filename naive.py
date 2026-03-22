import os
import json
import time
import hashlib
import pandas as pd
import torch
import groq as groq_sdk
from typing import Literal
from pydantic import BaseModel
from tqdm.auto import tqdm
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from util import generate_image_captions_for_evidence, generate_image_captions_for_claim, safe_parse

load_dotenv()
os.environ.pop('SSL_CERT_FILE', None)

def resolve_image_path(path_val, pic_dir):
    """Parse a stringified list picture path and resolve to the actual file."""
    parsed = safe_parse(path_val)
    filenames = parsed if isinstance(parsed, list) else ([str(path_val)] if path_val else [])
    for fname in filenames:
        fname = str(fname).strip()
        if not fname:
            continue
        full = os.path.join("images", pic_dir, fname)
        if os.path.exists(full):
            return full
    return None

# --- Configuration Matrix based on User Screenshot ---
def get_scenario_config(scenario: int) -> dict:
    """Returns the config for Claim Cap, Retrieval, and Evidence Cap Context."""
    config = {
        "use_claim_cap": False,
        "retrieval_mode": "text_only",  # 'text_only' or 'multimodal'
        "ev_cap_context": "off"         # 'off', 'text_only', or 'rich'
    }
    
    if scenario == 8:
        pass # Pure text baseline (Defaults apply)
    elif scenario == 5:
        config["use_claim_cap"] = True
    elif scenario == 6:
        config["ev_cap_context"] = "text_only"
    elif scenario == 1:
        config["use_claim_cap"] = True
        config["ev_cap_context"] = "text_only"
    elif scenario == 3:
        config["use_claim_cap"] = True
        config["ev_cap_context"] = "rich"
    elif scenario == 9:
        config["use_claim_cap"] = True
        config["retrieval_mode"] = "multimodal"
        config["ev_cap_context"] = "text_only"
    elif scenario == 11:
        config["use_claim_cap"] = True
        config["retrieval_mode"] = "multimodal"
        config["ev_cap_context"] = "rich"
    elif scenario == 14:
        config["use_claim_cap"] = True
        config["retrieval_mode"] = "parallel"
        config["ev_cap_context"] = "rich"
    elif scenario == 15:
        config["use_claim_cap"] = True
        config["retrieval_mode"] = "parallel"
        config["ev_cap_context"] = "text_only"
    else:
        raise ValueError(f"Scenario {scenario} is not defined in the matrix.")
        
    return config

# ---------------------------------------------------------------------------
# Caching System
# ---------------------------------------------------------------------------
CLAIM_CACHE_FILE = "data/claim_caption_cache.json"
EVIDENCE_CACHE_FILE = "data/evidence_caption_cache.json"

def load_cache(filepath):
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            return json.load(f)
    return {}

def save_cache(filepath, cache_dict):
    with open(filepath, 'w') as f:
        json.dump(cache_dict, f, indent=4)

claim_cache = load_cache(CLAIM_CACHE_FILE)
evidence_cache = load_cache(EVIDENCE_CACHE_FILE)

def get_cached_claim_caption(image_path, claim_text):
    cache_key = str(image_path)
    if cache_key in claim_cache:
        return claim_cache[cache_key]
    
    print(f"[API CALL] Generating Claim Caption for {image_path}...")
    caption = generate_image_captions_for_claim(image_path, claim_text)
    
    claim_cache[cache_key] = caption
    save_cache(CLAIM_CACHE_FILE, claim_cache)
    return caption

def get_cached_evidence_caption(image_path, optional_context):
    context_hash = hashlib.md5(optional_context.encode('utf-8')).hexdigest()
    cache_key = f"{image_path}_{context_hash}"
    
    if cache_key in evidence_cache:
        return evidence_cache[cache_key]
        
    print(f"[API CALL] Generating Evidence Caption for {image_path}...")
    caption = generate_image_captions_for_evidence(evidence_image_path=image_path, optional_context=optional_context)
    
    evidence_cache[cache_key] = caption
    save_cache(EVIDENCE_CACHE_FILE, evidence_cache)
    return caption


# --- Structured output schema ---
class VerificationResult(BaseModel):
    label: Literal["Supported", "Refuted", "Not Enough Information"]
    explanation: str

# --- LLM ---
_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API"),
    temperature=0.1,
)
llm = _llm.with_structured_output(VerificationResult, method="json_schema")

# --- Embeddings & Vector Store ---
_encode_kwargs = {'normalize_embeddings': True, 'batch_size': 32}
_model_kwargs = {'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
embeddings = HuggingFaceEmbeddings(
    model_name='intfloat/multilingual-e5-large-instruct',
    model_kwargs=_model_kwargs,
    encode_kwargs=_encode_kwargs,
    cache_folder="hf_cache",
)
vector_store = Chroma(
    persist_directory="./vector_store_chroma",
    embedding_function=embeddings,
)


# ---------------------------------------------------------------------------
# Naive RAG
# ---------------------------------------------------------------------------

def naive_rag(text_claim: str, claim_image_caption: str, date: str, scenario: int, evidence_lookup: dict = None, top_k: int = 5) -> dict:
    
    config = get_scenario_config(scenario)

    # 1. RETRIEVAL STRATEGY
    if config["retrieval_mode"] == "parallel":
        query_text = f"Instruct: Retrieve evidence helpful to verify the claim.\n\nQuery:\n{text_claim}"
        query_img = f"Instruct: Retrieve evidence helpful to verify the claim.\n\nQuery:\n{claim_image_caption}"
        
        # Fetch the FULL budget for both to account for potential duplicates
        docs_text = vector_store.similarity_search(query_text, k=top_k)
        docs_img = vector_store.similarity_search(query_img, k=top_k)
        
        docs = []
        seen_content = set()
        
        # Interleave them: 1 Text, 1 Image, 1 Text... until we hit top_k
        # Using zip ensures we pull from the highest ranked docs first
        for doc_t, doc_i in zip(docs_text, docs_img):
            if len(docs) >= top_k: break
            if doc_t.page_content not in seen_content:
                docs.append(doc_t)
                seen_content.add(doc_t.page_content)
                
            if len(docs) >= top_k: break
            if doc_i.page_content not in seen_content:
                docs.append(doc_i)
                seen_content.add(doc_i.page_content)

    elif config["retrieval_mode"] == "multimodal":
        search_target = f"{text_claim}\nImage Captioning: {claim_image_caption}".strip()
        query = f"Instruct: Retrieve evidence helpful to verify the claim.\n\nQuery:\n{search_target}"
        docs = vector_store.similarity_search(query, k=top_k)
        
    else: # text_only
        query = f"Instruct: Retrieve evidence helpful to verify the claim.\n\nQuery:\n{text_claim}"
        docs = vector_store.similarity_search(query, k=top_k)

    # Group docs by original_id
    docs_by_id = {}
    for doc in docs:
        eid = doc.metadata.get("original_id")
        if eid not in docs_by_id:
            docs_by_id[eid] = []
        docs_by_id[eid].append(doc.page_content)

    evidence_ids = set(docs_by_id.keys())
    evidence_claim_image_captions = []
    evidence_sections = []
    evidence_text_only_parts = [] 
    
    evidence_counter = 1 
    
    for eid, chunks in docs_by_id.items():
        section_parts = []
        section_parts.append(f"=== BUKTI {evidence_counter} ===")
        text_only_section = [f"=== TEKS BUKTI {evidence_counter} (ID: {eid}) ==="]
        
        # 2. EVIDENCE CAPTIONING STRATEGY
        if evidence_lookup and config["ev_cap_context"] != "off":
            pics = evidence_lookup.get(eid, {})
            pic_path = resolve_image_path(pics.get("picture2_path"), "picture-2")
            
            if pic_path:
                if config["ev_cap_context"] == "rich":
                    ev_context = f"{text_claim}\n{claim_image_caption}".strip()
                else:
                    ev_context = text_claim
                    
                # --> FIX: NOW USING THE CACHED FUNCTION <--
                caption = get_cached_evidence_caption(image_path=pic_path, optional_context=ev_context)
                
                if caption:
                    formatted_caption = f"Deskripsi Visual Gambar Bukti {evidence_counter}: {caption}"
                    evidence_claim_image_captions.append(formatted_caption)
                    section_parts.append(formatted_caption)
        
        # Add text chunks
        section_parts.append(f"Potongan Teks Bukti {evidence_counter}:")
        for j, chunk in enumerate(chunks, 1):
            section_parts.append(f"[{evidence_counter}.{j}] {chunk}")
            text_only_section.append(f"[{evidence_counter}.{j}] {chunk}")
            
        evidence_sections.append("\n".join(section_parts))
        evidence_text_only_parts.append("\n".join(text_only_section))
        evidence_counter += 1

    evidence_combined = "\n\n".join(evidence_sections)
    evidence_image_info = "\n".join(evidence_claim_image_captions) if evidence_claim_image_captions else "Tidak ada gambar bukti."
    evidence_text_formatted = "\n\n---\n\n".join(evidence_text_only_parts) if evidence_text_only_parts else "Tidak ada teks bukti."

    date_info = f"Klaim dibuat sebelum tanggal: {date}\n" if date else ""
    
    prompt = (
        f"Anda adalah seorang pemeriksa fakta profesional. Tugas Anda adalah memverifikasi klaim dengan membandingkan input klaim terhadap bukti yang tersedia.\n\n"
        f"{date_info}"
        f"--- DATA KLAIM ---\n"
        f"Teks Klaim: {text_claim}\n"
        f"{claim_image_caption}\n\n"
        f"--- DATA BUKTI ---\n"
        f"{evidence_combined}\n\n"
        "--- INSTRUKSI ---\n"
        "1. Jika teks klaim dan deskripsi visual klaim tidak relevan, gunakan label 'Refuted'.\n"
        "2. Jika bukti mendukung klaim, gunakan label 'Supported'. Jika bukti menolak klaim, gunakan label 'Refuted'.\n"
        "3. Jika tidak cukup informasi untuk memverifikasi klaim, gunakan label 'Not Enough Information'.\n"
        "4. Berikan penjelasan (explanation) yang logis berdasarkan poin-poin bukti yang disediakan. Penjelasan harus mengacu pada informasi yang tersedia.\n"
        "5. Respond ONLY with a JSON object with keys 'label' (one of: Supported, Refuted, Not Enough Information) and 'explanation'."
    )
    result: VerificationResult = llm.invoke(prompt)
    return {
        "text_claim":          text_claim,
        "claim_image_caption":       claim_image_caption,
        "evidence_image_info": evidence_image_info,
        "evidences":           docs_by_id,
        "evidences_formatted": evidence_text_formatted,
        "evidence_ids":        evidence_ids,
        "evidence_combined":   evidence_combined,
        "label":               result.label,
        "explanation":         result.explanation,
    }


# ---------------------------------------------------------------------------
# Run over dataset
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # --- CHANGE THIS TO TEST DIFFERENT SCENARIOS (1, 3, 5, 6, 8, 9, 11) ---
    SCENARIO = 1
    
    config = get_scenario_config(SCENARIO)
    
    INPUT_CSV  = "data/dev_set.csv"
    TOP_K = 1
    OUTPUT_CSV = f"data/scenario/dev_scenario_{SCENARIO}_top_{TOP_K}.csv"
    LIMIT = 50  

    df = pd.read_csv(INPUT_CSV)
    evidence_lookup = df.set_index("id")[["picture1_path", "picture2_path"]].to_dict("index")

    if os.path.exists(OUTPUT_CSV):
        done_ids = set(pd.read_csv(OUTPUT_CSV)["id"].tolist())
        print(f"[Resume] Found {len(done_ids)} already-processed rows for Scenario {SCENARIO}. Skipping them.")
    else:
        done_ids = set()

    pending = df[~df["id"].isin(done_ids)]
    if LIMIT is not None:
        pending = pending.head(LIMIT)
    print(f"[Info] Processing {len(pending)} rows this run for Scenario {SCENARIO}.")

    processed = 0
    stop_processing = False

    for i, row in enumerate(tqdm(pending.itertuples(), total=len(pending), desc=f"Naive RAG (Scen {SCENARIO})")):
        claim = str(row.title) + str(row.content)
        date = str(row.date)
        claim_image_caption_path = resolve_image_path(row.picture1_path, "picture-1")
        
        # 3. CLAIM CAPTIONING STRATEGY (Determined before RAG execution)
        if config["use_claim_cap"] and claim_image_caption_path:
            # --> FIX: NOW USING THE CACHED FUNCTION <--
            claim_image_caption = get_cached_claim_caption(claim_image_caption_path, claim)
            claim_visual_section = f"Deskripsi Visual Klaim: {claim_image_caption}\n"
        else:
            claim_visual_section = ""

        while True:
            try:
                out = naive_rag(claim, claim_visual_section, date, scenario=SCENARIO, evidence_lookup=evidence_lookup, top_k=TOP_K)
                result_row = {
                    "id":                  row.id,
                    "date":                getattr(row, "date", None),
                    "true_label":          getattr(row, "label", None),
                    "binary_label":        getattr(row, "binary_label", None),
                    "text_claim":          out["text_claim"],
                    "claim_image_caption": out["claim_image_caption"],
                    "evidence_image_info": out["evidence_image_info"],
                    "evidences":           json.dumps(out["evidences"], ensure_ascii=False),
                    "evidence_text_only":  out["evidences_formatted"],
                    "evidence_ids":        json.dumps(list(out["evidence_ids"]), ensure_ascii=False),
                    "evidence_combined":   out["evidence_combined"],
                    "pred_label":          out["label"],
                    "explanation":         out["explanation"],
                }
                
                pd.DataFrame([result_row]).to_csv(
                    OUTPUT_CSV,
                    mode="a",
                    header=not os.path.exists(OUTPUT_CSV) or processed == 0 and len(done_ids) == 0,
                    index=False,
                )
                processed += 1
                break
                
            except groq_sdk.RateLimitError as e:
                retry_after = 60
                try:
                    retry_after = int(float(e.response.headers.get("retry-after", 60)))
                except Exception:
                    pass
                if retry_after > 300:
                    tqdm.write(f"[Rate limit] Row {i} — retry-after {retry_after}s exceeds 5 minutes. Stopping.")
                    stop_processing = True
                    break
                tqdm.write(f"[Rate limit] Row {i} — retry-after {retry_after}s. Sleeping...")
                time.sleep(retry_after + 1)
                
            except Exception as e:
                err_str = str(e)
                if "failed_generation" in err_str:
                    import re
                    tqdm.write(f"[JSON Recovery] Row {i} - Mencoba ekstrak dari error...")
                    raw_gen = getattr(e, "failed_generation", None)
                    if raw_gen is None:
                        fg_match = re.search(r'"failed_generation":\s*"((?:[^"\\]|\\.)*)"', err_str)
                        if fg_match:
                            raw_gen = fg_match.group(1).replace("\\'", "'").replace('\\"', '"')
                    if raw_gen:
                        try:
                            recovered = json.loads(raw_gen)
                            label = recovered.get("label", "Failed")
                            if label not in ("Supported", "Refuted", "Failed"):
                                label = "Failed"
                            explanation = recovered.get("explanation", "")
                            result_row = {
                                "id":                  row.id,
                                "date":                getattr(row, "date", None),
                                "true_label":          getattr(row, "label", None),
                                "text_claim":          claim,
                                "claim_image_caption": claim_visual_section,
                                "evidence_image_info": "",
                                "evidences":           "",
                                "evidence_text_only":  "",
                                "evidence_ids":        "",
                                "evidence_combined":   "",
                                "pred_label":          label,
                                "explanation":         explanation,
                            }
                            pd.DataFrame([result_row]).to_csv(
                                OUTPUT_CSV,
                                mode="a",
                                header=not os.path.exists(OUTPUT_CSV) or processed == 0 and len(done_ids) == 0,
                                index=False,
                            )
                            processed += 1
                            tqdm.write(f"[JSON Recovery] Row {i} (id={row.id}) berhasil dipulihkan. Label: {label}")
                            break
                        except Exception as parse_err:
                            tqdm.write(f"[JSON Recovery] Row {i} (id={row.id}) gagal parse JSON: {parse_err}")
                    else:
                        tqdm.write(f"[JSON Recovery] Row {i} (id={row.id}) failed_generation tidak ditemukan dalam error.")
                tqdm.write(f"[Error] Row {i} (id={row.id}) skipped: {type(e).__name__}: {e}")
                break
        if stop_processing:
            break  # This breaks the OUTER for loop, safely stopping the script
    print(f"\nDone. Processed {processed} new rows this run. Output: {OUTPUT_CSV}")