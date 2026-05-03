from datetime import datetime
import os
import json
from dotenv import load_dotenv
import pandas as pd
import asyncio
from tqdm.auto import tqdm
from vector_store import vector_store
# from robust_llm_handler import VeracityLLMHandler, VerificationResult
from llm_factory import VeracityLLMHandler, VerificationResult
from prompt_template import get_veracity_prompt_robust
from util import resolve_image_path, get_scenario_config, save_row_artifacts, EVIDENCE_LOOKUP
import argparse
from cache_manager import ImageCacheManager


load_dotenv()
os.environ.pop('SSL_CERT_FILE', None)
llm = VeracityLLMHandler() 
# cache_manager = ImageCacheManager(
#     claim_cache_file="data/claim_caption_cache_Qwen3.5-35B-A3B-GPTQ-Int4.json",
#     evidence_cache_file="data/evidence_caption_cache_Qwen3.5-35B-A3B-GPTQ-Int4.json"
# )
# cache_manager = ImageCacheManager(
#     claim_cache_file="data/claim_caption_cache_gemma4_e4b.json",
#     evidence_cache_file="data/evidence_caption_cache_gemma4_e4b.json"
# )
cache_manager = ImageCacheManager(
    claim_cache_file="data/claim_caption_cache_Qwen3.5-35B_Ollama.json",
    evidence_cache_file="data/evidence_caption_cache_Qwen3.5-35B_Ollama.json"
)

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

    original_ids = set(docs_by_id.keys())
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
                caption = await cache_manager.get_cached_evidence_caption_async(image_path=pic_path, optional_context=ev_context)
                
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
    prompt = get_veracity_prompt_robust(
        text_claim=text_claim,
        claim_image_caption=claim_image_caption,
        evidences=evidence_combined,
        raw_evidences=None,
        date_info=date_info,
    )
    # PAKAI AWAIT UNTUK FINAL PREDICTION
    result: VerificationResult = await llm.ainvoke(prompt)
    
    return {
        "text_claim": text_claim,
        "claim_image_caption": claim_image_caption,
        "evidence_image_info": evidence_image_info,
        "evidences": docs_by_id,
        "evidences_formatted": evidence_text_formatted,
        "original_ids": original_ids,
        "evidence_combined": evidence_combined,
        "label": result['parsed'].label,
        "explanation": result['parsed'].explanation,
        "prompt_used": prompt,
    }

# --- 2. WRAPPER PER ROW ---
async def process_row_async(row, evidence_lookup, scenario_num, TOP_K, ARTIFACTS_DIR, is_content=False):
    config = get_scenario_config(scenario_num)
    if is_content:
        claim = f"Klaim Teks: {row.title}\n\nKonten Klaim: {row.content}"
    else:
        claim = f"Klaim Teks: {row.title}"
    date = str(row.date)
    claim_image_path = resolve_image_path(row.picture1_path, "picture-1")

    claim_visual_section = ""
    if config["use_claim_cap"] and claim_image_path:
        # AWAIT CACHE
        caption = await cache_manager.get_cached_claim_caption_async(claim_image_path, claim)
        claim_visual_section = f"Deskripsi Visual Klaim: {caption}\n"

    out = await naive_rag_async(claim, claim_visual_section, date, scenario_num, evidence_lookup, TOP_K)
    gold_evidence = vector_store.get(where={"original_id": row.id})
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
        "retrieved_original_ids":        json.dumps(list(out["original_ids"]), ensure_ascii=False),
        "evidence_combined":   out["evidence_combined"],
        "pred_label":          out["label"],
        "explanation":         out["explanation"],
        "prompt_used":         out["prompt_used"],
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
        "retrieved_original_ids":        list(out["original_ids"]),
        "evidences":           out["evidences"],
        "gold_evidence":       gold_evidence,
        "prompt_used":         result_row["prompt_used"],
    }

    save_row_artifacts(output_dir=ARTIFACTS_DIR, row_id=row.id, result_row=artifact)
    return result_row

# --- 3. MAIN LOOP DENGAN BATCHING ---
async def main():
    # 1. Parse Arguments
    parser = argparse.ArgumentParser(description="Run Naive RAG pipeline.")
    parser.add_argument("--run_id", type=int, default=1, help="Trial run number")
    parser.add_argument("--batch_timestamp", type=str, required=True, help="Shared timestamp for the experiment batch")
    parser.add_argument("--model_name", type=str, default="default-model", help="Name of the model being evaluated")
    parser.add_argument("--is_content", type=str, default="False", help="Whether to use content in the claim")
    parser.add_argument("--data", type=str, required=True, help="Path to the input CSV file")
    args = parser.parse_args()

    # SCENARIOS = [1, 3, 5, 6, 8, 9, 11, 14, 15]
    SCENARIOS = [1, 8, 11]
    INPUT_CSV = args.data
    TOP_K = 5
    LIMIT = None 
    BATCH_SIZE = 4 # (A100 Sweet Spot)
    MAX_RETRIES = 3

    # 2. Update Folder Structure
    is_content = args.is_content.lower() == "true"
    dataset_name = os.path.splitext(os.path.basename(INPUT_CSV))[0]
    safe_model_name = args.model_name.replace("/", "-")
    base_folder = "content" if is_content else "no_content"
    FOLDER = f"data/naive/{safe_model_name}/{dataset_name}/{base_folder}/{args.batch_timestamp}/run-{args.run_id}"
    os.makedirs(FOLDER, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    evidence_lookup = EVIDENCE_LOOKUP
    # df = df[df["id"].isin([36, 813, 197, 78, 392, 191, 179, 127, 874, 13, 868, 188, 5, 4162, 3719, 132, 154, 99, 28, 1598, 3727, 131, 31, 32, 423, 34, 4067, 829, 427, 58, 10, 3896, 44, 830, 820, 2012, 111, 838, 1, 146, 89, 273, 697, 124, 72])]

    for scenario_num in SCENARIOS:
        # 3. Streamlined output paths (No need for timestamp in filename anymore)
        OUTPUT_CSV = f"{FOLDER}/{dataset_name.split('_')[0]}_scenario_{scenario_num}_top_{TOP_K}.csv"
        csv_name = os.path.splitext(os.path.basename(OUTPUT_CSV))[0]
        ARTIFACTS_DIR = os.path.join(FOLDER, f"json_artifacts_{csv_name}")
        os.makedirs(ARTIFACTS_DIR, exist_ok=True)
        
        # Resume Logic (Handle Empty File Error)
        if os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0:
            try:
                done_ids = set(pd.read_csv(OUTPUT_CSV)["id"].tolist())
                print(f"[Resume] Scen {scenario_num}: Skipping {len(done_ids)} rows.")
            except Exception: 
                done_ids = set()
        else: 
            done_ids = set()

        pending = df[~df["id"].isin(done_ids)]
        if LIMIT is not None: pending = pending.head(LIMIT)
        pending_list = list(pending.itertuples())
        
        if not pending_list: continue

        # Progres per Batch
        for i in range(0, len(pending_list), BATCH_SIZE):
            current_batch = pending_list[i : i + BATCH_SIZE]
            valid_results = []
            attempts = 0

            # NEW LOGIC: Retry loop for the current batch
            while current_batch and attempts < MAX_RETRIES:
                tasks = [process_row_async(row, evidence_lookup, scenario_num, TOP_K, ARTIFACTS_DIR, is_content) for row in current_batch]
                results = await asyncio.gather(*tasks, return_exceptions=True)

                failed_rows = []
                
                # Pair the original row with its result to see which ones failed
                for row, res in zip(current_batch, results):
                    if isinstance(res, Exception):
                        print(f"❌ Error on row {row.id} (Attempt {attempts + 1}): {res}")
                        failed_rows.append(row) # Add back to queue
                    else:
                        valid_results.append(res) # Success!

                # Update the batch to ONLY contain the rows that failed
                current_batch = failed_rows
                attempts += 1

                if current_batch and attempts < MAX_RETRIES:
                    print(f"🔄 Retrying {len(current_batch)} failed rows... (Attempt {attempts + 1} of {MAX_RETRIES})")
                    await asyncio.sleep(10) # Give the API/network a brief rest before retrying

            # Final check if any rows failed permanently
            if current_batch:
                print(f"⚠️ WARNING: {len(current_batch)} rows failed permanently after {MAX_RETRIES} attempts.")

            # Save whatever valid results we managed to get
            if valid_results:
                pd.DataFrame(valid_results).to_csv(
                    OUTPUT_CSV, mode="a", 
                    header=not (os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0), 
                    index=False
                )
            
            print(f"Scenario {scenario_num}: Finished batch {i//BATCH_SIZE + 1}")

if __name__ == "__main__":
    asyncio.run(main())