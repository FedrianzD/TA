import os
import json
import asyncio
import pandas as pd
from tqdm.auto import tqdm
from vector_store import vector_store
from robust_llm_handler import FatalRateLimitError, VeracityLLMHandler, VerificationResult
from util import resolve_image_path, get_scenario_config
from cache_manager import get_cached_claim_caption_async, get_cached_evidence_caption_async


llm = VeracityLLMHandler()
async def naive_rag(text_claim: str, claim_image_caption: str, date: str, scenario: int, evidence_lookup: dict = None, top_k: int = 5) -> dict:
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
                caption = await get_cached_evidence_caption_async(image_path=pic_path, optional_context=ev_context)
                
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

    # This includes both text and any generated captions for evidence
    evidence_combined = "\n\n".join(evidence_sections) 
    
    # This is only the evidence image captions (if any) or a note that there are none
    evidence_image_info = "\n".join(evidence_claim_image_captions) if evidence_claim_image_captions else "Tidak ada gambar bukti."

    # This is only the text chunks from evidence, separated by --- if multiple, or a note that there are none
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
        "4. Berikan explanation singkat berdasarkan poin-poin bukti yang disediakan. Penjelasan harus mengacu pada bukti yang diberikan.\n"
        "5. Respond ONLY with a JSON object with keys 'label' (one of: Supported, Refuted, Not Enough Information) and 'explanation'."
    )
    result: VerificationResult = await llm.ainvoke(prompt)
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
async def main():
    # --- CHANGE THIS TO TEST DIFFERENT SCENARIOS (1, 3, 5, 6, 8, 9, 11) ---
    SCENARIO = 8
    
    config = get_scenario_config(SCENARIO)
    
    INPUT_CSV  = "data/dev_set.csv"
    TOP_K = 5
    OUTPUT_CSV = f"data/scenario/dev_scenario_{SCENARIO}_top_{TOP_K}.csv"
    LIMIT = 100  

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

        try:
            # 3. CLAIM CAPTIONING STRATEGY (Determined before RAG execution)
            if config["use_claim_cap"] and claim_image_caption_path:
                # --> FIX: NOW USING THE CACHED FUNCTION <--
                claim_image_caption = await get_cached_claim_caption_async(claim_image_caption_path, claim)
                claim_visual_section = f"Deskripsi Visual Klaim: {claim_image_caption}\n"
            else:
                claim_visual_section = ""
            out = await naive_rag(claim, claim_visual_section, date, scenario=SCENARIO, evidence_lookup=evidence_lookup, top_k=TOP_K)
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
                header=not os.path.exists(OUTPUT_CSV) or (processed == 0 and len(done_ids) == 0),
                index=False,
            )
            processed += 1
            
        except FatalRateLimitError:
            # Stop the whole script gracefully if rate limits are extreme
            break
            
        except Exception as e:
            tqdm.write(f"[Error] Row {row.id} - {type(e).__name__}: {e}")
            tqdm.write(f"[Skipping Row] Row {row.id} skipped due to unrecoverable error.")
            continue
    print(f"\nDone. Processed {processed} new rows this run. Output: {OUTPUT_CSV}")

if __name__ == "__main__":
    asyncio.run(main())