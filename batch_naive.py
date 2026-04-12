import os
import json
import pandas as pd
import asyncio
from tqdm.auto import tqdm
from vector_store import vector_store
from robust_llm_handler import VeracityLLMHandler, VerificationResult
from util import resolve_image_path, get_scenario_config, save_row_artifacts
from cache_manager import get_cached_claim_caption_async, get_cached_evidence_caption_async

# --- 1. UBAH NAIVE_RAG JADI ASYNC ---
llm = VeracityLLMHandler() 

async def naive_rag_async(text_claim: str, claim_image_caption: str, date: str, scenario: int, evidence_lookup: dict = None, top_k: int = 5) -> dict:
    config = get_scenario_config(scenario)

    # --- RETRIEVAL STRATEGY (Tetap Sync karena vector_store biasanya cepat) ---
    if config["retrieval_mode"] == "parallel":
        query_text = f"Instruct: Retrieve evidence helpful to verify the claim.\n\nQuery:\n{text_claim}"
        query_img = f"Instruct: Retrieve evidence helpful to verify the claim.\n\nQuery:\n{claim_image_caption}"
        docs_text = vector_store.similarity_search(query_text, k=top_k)
        docs_img = vector_store.similarity_search(query_img, k=top_k)
        
        docs = []
        seen_content = set()
        for doc_t, doc_i in zip(docs_text, docs_img):
            if len(docs) >= top_k: 
                break
            if doc_t.page_content not in seen_content:
                docs.append(doc_t); seen_content.add(doc_t.page_content)
            if len(docs) >= top_k: 
                break
            if doc_i.page_content not in seen_content:
                docs.append(doc_i); seen_content.add(doc_i.page_content)
    elif config["retrieval_mode"] == "multimodal":
        search_target = f"{text_claim}\nImage Captioning: {claim_image_caption}".strip()
        query = f"Instruct: Retrieve evidence helpful to verify the claim.\n\nQuery:\n{search_target}"
        docs = vector_store.similarity_search(query, k=top_k)
    else:
        query = f"Instruct: Retrieve evidence helpful to verify the claim.\n\nQuery:\n{text_claim}"
        docs = vector_store.similarity_search(query, k=top_k)

    docs_by_id = {}
    for doc in docs:
        eid = doc.metadata.get("original_id")
        if eid not in docs_by_id: docs_by_id[eid] = []
        docs_by_id[eid].append(doc.page_content)

    evidence_ids = set(docs_by_id.keys())
    evidence_claim_image_captions = []
    evidence_sections = []
    evidence_text_only_parts = [] 
    evidence_counter = 1 
    
    # --- EVIDENCE CAPTIONING ---
    for eid, chunks in docs_by_id.items():
        section_parts = [f"=== BUKTI {evidence_counter} ==="]
        text_only_section = [f"=== TEKS BUKTI {evidence_counter} (ID: {eid}) ==="]
        
        if evidence_lookup and config["ev_cap_context"] != "off":
            pics = evidence_lookup.get(eid, {})
            pic_path = resolve_image_path(pics.get("picture2_path"), "picture-2")
            
            if pic_path:
                ev_context = f"{text_claim}\n{claim_image_caption}".strip() if config["ev_cap_context"] == "rich" else text_claim
                # PAKAI AWAIT DI SINI
                caption = await get_cached_evidence_caption_async(image_path=pic_path, optional_context=ev_context)
                
                if caption:
                    formatted_caption = f"Deskripsi Visual Gambar Bukti {evidence_counter}: {caption}"
                    evidence_claim_image_captions.append(formatted_caption)
                    section_parts.append(formatted_caption)
        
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
    
    # prompt = (
    #     f"Anda adalah seorang pemeriksa fakta profesional. Tugas Anda adalah memverifikasi klaim dengan membandingkan input klaim terhadap bukti yang tersedia.\n\n"
    #     f"{date_info}"
    #     f"--- DATA KLAIM ---\n"
    #     f"Teks Klaim: {text_claim}\n"
    #     f"{claim_image_caption}\n\n"
    #     f"--- DATA BUKTI ---\n"
    #     f"{evidence_combined}\n\n"
    #     "--- INSTRUKSI ---\n"
    #     "1. Jika teks klaim dan deskripsi visual klaim tidak relevan, gunakan label 'Refuted'.\n"
    #     "2. Jika bukti mendukung klaim, gunakan label 'Supported'. Jika bukti menolak klaim, gunakan label 'Refuted'.\n"
    #     "3. Jika tidak cukup informasi untuk memverifikasi klaim, gunakan label 'Not Enough Information'.\n"
    #     "4. Berikan explanation singkat berdasarkan poin-poin bukti yang disediakan. Penjelasan harus mengacu pada bukti yang diberikan.\n"
    #     "5. Respond ONLY with a JSON object with keys 'label' (one of: Supported, Refuted, Not Enough Information) and 'explanation'."
    # )
    prompt = (
        "You are a professional fact-checker tasked with verifying a claim against provided evidence.\n\n"
        f"{date_info}"
        f"--- DATA KLAIM ---\n"
        f"Teks Klaim: {text_claim}\n"
        f"{claim_image_caption}\n\n"
        f"--- DATA BUKTI ---\n"
        f"{evidence_combined}\n\n"
        "--- INSTRUCTIONS ---\n"
        "Think step by step:\n"
        "1. Carefully interpret the TEXT CLAIM. Ask: what is the actual assertion being made?\n"
        "   - If the claim is NEGATIVE ('X is not Y'): verify whether the negation holds, not whether X is Y.\n"
        "   - If the claim is about an EVENT: verify whether the event occurred.\n"
        "   - If the claim is about a STATEMENT or CLARIFICATION: verify whether that statement/clarification was made.\n"
        "   - If the claim is a SHORT PHRASE or TITLE: interpret it as a reference to the topic it describes.\n"
        "2. For NEGATIVE claims: if evidence confirms someone/something else holds the attribute, "
        "   this SUPPORTS the negative claim about the original subject.\n"
        "3. Cross-reference the interpreted assertion against each piece of evidence.\n"
        "4. Consider whether the evidence directly supports, refutes, or is insufficient to verify the claim.\n"
        "5. Watch for cases where content may be real but used in a misleading or out-of-context manner — this should be labeled 'Refuted'.\n"
        "6. Do NOT introduce external knowledge. Base your verdict solely on the provided evidence.\n"
        "7. Conclude with a verdict:\n"
        "   - 'Supported': Evidence clearly supports the interpreted claim.\n"
        "   - 'Refuted': Evidence contradicts the claim, or the claim uses real content in a false/misleading context.\n"
        "   - 'Not Enough Information': Evidence is insufficient to verify the claim.\n\n"
        "Output a JSON object with exactly two keys:\n"
        "- 'label': one of 'Supported', 'Refuted', or 'Not Enough Information'\n"
        "- 'explanation': one concise sentence stating why, referencing the interpreted claim\n"
    )
    # PAKAI AWAIT UNTUK FINAL PREDICTION
    result: VerificationResult = await llm.ainvoke(prompt)
    
    return {
        "text_claim": text_claim,
        "claim_image_caption": claim_image_caption,
        "evidence_image_info": evidence_image_info,
        "evidences": docs_by_id,
        "evidences_formatted": evidence_text_formatted,
        "evidence_ids": evidence_ids,
        "evidence_combined": evidence_combined,
        "label": result['parsed'].label,
        "explanation": result['parsed'].explanation,
    }

# --- 2. WRAPPER PER ROW ---
async def process_row_async(row, evidence_lookup, scenario_num, TOP_K, ARTIFACTS_DIR):
    config = get_scenario_config(scenario_num)
    claim = str(row.title) + str(row.content)
    date = str(row.date)
    claim_image_path = resolve_image_path(row.picture1_path, "picture-1")

    claim_visual_section = ""
    if config["use_claim_cap"] and claim_image_path:
        # AWAIT CACHE
        caption = await get_cached_claim_caption_async(claim_image_path, claim)
        claim_visual_section = f"Deskripsi Visual Klaim: {caption}\n"

    out = await naive_rag_async(claim, claim_visual_section, date, scenario_num, evidence_lookup, TOP_K)
    gold_evidence = vector_store.get(where={"original_id": str(row.id)})
    result_row =  {
        "id":                  row.id,
        "date":                getattr(row, "date", None),
        "true_label":          getattr(row, "label", None),
        "binary_label":        getattr(row, "binary_label", None),
        "text_claim":          out["text_claim"],
        "claim_image_caption": out["claim_image_caption"],
        "evidence_image_caption": out["evidence_image_info"],
        "evidences":           json.dumps(out["evidences"], ensure_ascii=False),
        "evidence_text_only":  out["evidences_formatted"],
        "evidence_ids":        json.dumps(list(out["evidence_ids"]), ensure_ascii=False),
        "evidence_combined":   out["evidence_combined"],
        "pred_label":          out["label"],
        "explanation":         out["explanation"],
    }

    artifact = {
        "id":                  result_row["id"],
        "date":                result_row["date"],
        "true_label":          result_row["true_label"],
        "binary_label":        result_row["binary_label"],
        "pred_label":          result_row["pred_label"],
        "text_claim":          result_row["text_claim"],
        "claim_image_caption": result_row["claim_image_caption"],
        "explanation":         result_row["explanation"],
        "evidence_ids":        list(out["evidence_ids"]),
        "evidences":           out["evidences"],
        "gold_evidence":       gold_evidence,
    }

    save_row_artifacts(output_dir=ARTIFACTS_DIR, row_id=row.id, result_row=artifact)

# --- 3. MAIN LOOP DENGAN BATCHING ---
async def main():
    SCENARIOS = [1, 3, 5, 6, 8, 9, 11, 14, 15]
    INPUT_CSV = "data/dev_set.csv"
    TOP_K = 5
    LIMIT = 100 
    BATCH_SIZE = 8 # (A100 Sweet Spot)
    

    df = pd.read_csv(INPUT_CSV)
    evidence_lookup = df.set_index("id")[["picture1_path", "picture2_path"]].to_dict("index")

    for scenario_num in SCENARIOS:
        OUTPUT_CSV = f"data/scenario/dev_scenario_{scenario_num}_top_{TOP_K}.csv"
        csv_name = os.path.splitext(os.path.basename(OUTPUT_CSV))[0]
        ARTIFACTS_DIR = os.path.join(os.path.dirname(OUTPUT_CSV), csv_name)
        os.makedirs(ARTIFACTS_DIR, exist_ok=True)
        
        # Resume Logic (Handle Empty File Error)
        if os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0:
            try:
                done_ids = set(pd.read_csv(OUTPUT_CSV)["id"].tolist())
                print(f"[Resume] Scen {scenario_num}: Skipping {len(done_ids)} rows.")
            except Exception: done_ids = set()
        else: done_ids = set()

        pending = df[~df["id"].isin(done_ids)]
        if LIMIT is not None: pending = pending.head(LIMIT)
        pending_list = list(pending.itertuples())
        
        if not pending_list: continue

        # Progres per Batch
        for i in range(0, len(pending_list), BATCH_SIZE):
            batch = pending_list[i : i + BATCH_SIZE]
            
            # GATHER: Kirim 8 baris sekaligus ke vLLM!
            tasks = [process_row_async(row, evidence_lookup, scenario_num, TOP_K, ARTIFACTS_DIR) for row in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            valid_results = []
            for res in results:
                if isinstance(res, Exception):
                    print(f"❌ Error: {res}"); continue
                valid_results.append(res)

            if valid_results:
                pd.DataFrame(valid_results).to_csv(
                    OUTPUT_CSV, mode="a", 
                    header=not (os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0), 
                    index=False
                )
            print(f"Scenario {scenario_num}: Finished batch {i//BATCH_SIZE + 1}")

if __name__ == "__main__":
    asyncio.run(main())