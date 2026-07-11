import os
import json
from time import time
from dotenv import load_dotenv
import pandas as pd
import asyncio
from vector_store import vector_store
from llm_factory import VeracityLLMHandler, VerificationResult
from prompt_template import get_veracity_prompt_robust
from util import resolve_image_path, get_scenario_config, save_row_artifacts
import argparse
from cache_manager import ImageCacheManager


load_dotenv()
os.environ.pop('SSL_CERT_FILE', None)
llm = VeracityLLMHandler() 
cache_manager = ImageCacheManager(
    claim_cache_file="data/claim_cache.json",
    evidence_cache_file="data/evidence_cache.json"
)
class InteractiveRow:
    """Lightweight wrapper to mimic a pandas row object for process_row compatibility."""
    def __init__(self, row_id, title, content=None, date=None, picture1_path=None, label=None, binary_label=None, source_file=None):
        self.id = row_id
        self.title = title
        self.content = content
        self.date = date
        self.picture1_path = picture1_path
        self.label = label
        self.binary_label = binary_label
        self.source_file = source_file

async def naive_rag_async(text_claim: str, claim_image_caption: str, date_info: str, scenario: int, top_k: int = 5, row_id=None) -> dict:
    config = get_scenario_config(scenario)

    # --- RETRIEVAL STRATEGY (Tetap Sync karena vector_store biasanya cepat) ---
    if config["retrieval_mode"] == "parallel":
        query_text = f"Instruct: Retrieve evidence helpful to verify the claim.\n\nQuery:\n{text_claim}"
        query_img = f"Instruct: Retrieve evidence helpful to verify the claim.\n\nQuery:\n{claim_image_caption}"
        docs_text = vector_store.similarity_search(query_text, k=top_k)
        docs_img = vector_store.similarity_search(query_img, k=top_k)
        
        docs = []
        seen_content = set()

        # Loop through the full depth of the retrieved items
        for i in range(max(len(docs_text), len(docs_img))):
            if len(docs) >= top_k:
                break
                
            if i < len(docs_text) and docs_text[i].page_content not in seen_content:
                docs.append(docs_text[i])
                seen_content.add(docs_text[i].page_content)
                
            if len(docs) >= top_k:
                break
                
            if i < len(docs_img) and docs_img[i].page_content not in seen_content:
                docs.append(docs_img[i])
                seen_content.add(docs_img[i].page_content)

    elif config["retrieval_mode"] == "multimodal":
        search_target = f"{text_claim}\nImage Captioning: {claim_image_caption}".strip()
        query = f"Instruct: Retrieve evidence helpful to verify the claim.\n\nQuery:\n{search_target}"
        docs = vector_store.similarity_search(query, k=top_k)
        
    else:
        query = f"Instruct: Retrieve evidence helpful to verify the claim.\n\nQuery:\n{text_claim}"
        docs = vector_store.similarity_search(query, k=top_k)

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
        if config.get("use_evidence_cap") and picture2_path:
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

    prompt = get_veracity_prompt_robust(
        text_claim=text_claim,
        claim_image_caption=claim_image_caption,
        evidences=evidence_combined,
        date_info=date_info,
    )

    result: VerificationResult = await llm.ainvoke(prompt, row_id=row_id)
    
    return {
        "text_claim": text_claim,
        "claim_image_caption": claim_image_caption,
        "original_ids": list(set(k[0] for k in docs_by_key.keys())),
        "evidences": evidence_sections_json,
        "evidence_combined": evidence_combined,
        "label": result['parsed'].label,
        "explanation": result['parsed'].explanation,
        "prompt_used": prompt,
    }

# --- 2. WRAPPER PER ROW ---
async def process_row_async(row, scenario_num, TOP_K, ARTIFACTS_DIR, is_content=False):
    config = get_scenario_config(scenario_num)

    # 1. Safely Handle Title and Content
    title = getattr(row, "title", "")
    content = getattr(row, "content", None)
    
    text_claim = f"Klaim Teks: {title}"
    if is_content and pd.notna(content):
        content_str = str(content).strip()
        if content_str and content_str.lower() != "nan":
            text_claim += f"\nKonten Klaim: {content_str}"
    
    # Robust date handling
    raw_date = getattr(row, "date", None)
    if pd.notna(raw_date) and str(raw_date).strip() and str(raw_date).lower() != "nan":
        date_info = f"Klaim dibuat sebelum tanggal: {str(raw_date).strip()}"
    else:
        date_info = ""

    claim_image_path = resolve_image_path(getattr(row, "picture1_path", None), "picture-1")

    claim_visual_section = ""
    if config["use_claim_cap"] and claim_image_path:
        caption = await cache_manager.get_cached_claim_caption_async(claim_image_path)
        claim_visual_section = f"Deskripsi Visual Klaim: {caption}"

    out = await naive_rag_async(text_claim, claim_visual_section, date_info, scenario_num, TOP_K, row_id=str(row.id))
    gold_evidence = vector_store.get(where={"original_id": int(row.id)})
    result_row =  {
        "id":                  row.id,
        "date":                getattr(row, "date", None),
        "true_label":          getattr(row, "label", None),
        "binary_label":        getattr(row, "binary_label", None),
        "pred_label":          out["label"],
        "text_claim":          out["text_claim"],
        "claim_image_caption": out["claim_image_caption"],
        "evidences":           json.dumps(out["evidences"], ensure_ascii=False),
        "retrieved_original_ids":        json.dumps(list(out["original_ids"]), ensure_ascii=False),
        "evidence_combined":   out["evidence_combined"],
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


def load_combined_dataframe():
    """Loads and combines dev and test sets, tagging their source file."""
    dev_path = "data/dev_set.csv"
    test_path = "data/test_set.csv"

    dfs = []
    if os.path.exists(dev_path):
        df_dev = pd.read_csv(dev_path)
        df_dev["source_file"] = "dev_set.csv"  # <-- Add origin marker
        dfs.append(df_dev)

    if os.path.exists(test_path):
        df_test = pd.read_csv(test_path)
        df_test["source_file"] = "test_set.csv"  # <-- Add origin marker
        dfs.append(df_test)

    if not dfs:
        raise FileNotFoundError(
            f"Could not find {dev_path} or {test_path} to look up claims by ID."
        )

    return pd.concat(dfs, ignore_index=True)


async def main():
    # 1. Parse Arguments
    parser = argparse.ArgumentParser(description="Run Interactive Naive RAG pipeline.")
    parser.add_argument(
        "--run_name", type=str, default="test", help="Name of the trial run"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen 3.5 35B Ollama",
        help="Name of the model being evaluated",
    )
    parser.add_argument(
        "--is_content",
        type=str,
        default="True",    
        help="Whether to use content in the claim",
    )
    args = parser.parse_args()

    TOP_K = 5
    is_content = args.is_content.lower() == "true"
    safe_model_name = args.model_name.replace("/", "-")

    # Update Folder Structure
    FOLDER = f"data/naive_interactive/{safe_model_name}/{args.run_name}"
    os.makedirs(FOLDER, exist_ok=True)

    ARTIFACTS_DIR = os.path.join(FOLDER, f"json_artifacts_interactive")
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    print("=" * 60)
    print(f" Naive RAG Session Initialized ")
    print(f" Model: {args.model_name} | Top K: {TOP_K}")
    print("=" * 60)

    # ----------------------------------------------------
    # Terminal-based Mode Selection
    # ----------------------------------------------------
    print("Select Execution Mode:")
    print(" [1] Look up a claim by ID from combined_df")
    print(" [2] Enter claim details manually")
    print("-" * 60)

    while True:
        mode_choice = input("Enter choice (1 or 2): ").strip()
        if mode_choice in ["1", "2"]:
            break
        print("Invalid choice. Please enter 1 or 2.")

    if mode_choice == "1":
        print("\n--- DataFrame ID Lookup Mode ---")
        try:
            combined_df = load_combined_dataframe()
            combined_df["id_str"] = combined_df["id"].astype(str)
        except Exception as e:
            print(f"Failed to load datasets: {e}")
            return

        while True:
            target_id = input("Enter Claim ID to fetch:").strip()
            if target_id.lower() in ["exit", "quit"]:
                print("Exiting session. Goodbye!")
                return

            target_row = combined_df[combined_df["id_str"] == target_id]

            if target_row.empty:
                print(f"ID '{target_id}' not found in combined datasets.\n")
                continue

            row_data = target_row.iloc[0]
            source_file = row_data.get("source_file", "")
            clean_source_folder = source_file.replace(".csv", "")
            clean_source_folder2 = clean_source_folder.replace("_set", "")


            json_src_path = f"data/naive/{args.model_name}/{clean_source_folder}/final_run_3/json_artifacts_{clean_source_folder2}_scenario_1_top_{TOP_K}/{target_id}.json"

            try:
                with open(json_src_path, "r", encoding="utf-8") as file:
                    cached_data = json.load(file)

                # Map extracted values to artifact schema matches
                artifact = {
                    "id": cached_data.get("id"),
                    "date": cached_data.get("date"),
                    "true_label": cached_data.get("true_label"),
                    "binary_label": cached_data.get("binary_label"),
                    "pred_label": cached_data.get("pred_label"),
                    "text_claim": cached_data.get("text_claim"),
                    "claim_image_caption": cached_data.get("claim_image_caption"),
                    "explanation": cached_data.get("explanation"),
                    "retrieved_original_ids": cached_data.get(
                        "retrieved_original_ids", []
                    ),
                    "evidences": cached_data.get("evidences", []),
                    "gold_evidence": cached_data.get("gold_evidence", {}),
                    "prompt_used": cached_data.get("prompt_used", ""),
                }

                print("\n" + "=" * 40)
                print(f"Claim ID: {artifact['id']}")
                print(f"{artifact['text_claim']}")
                print(f"{artifact['claim_image_caption']}")
                print("-" * 40)
                # print("--- Evidence Retrieved ---")
                # for ev in artifact["evidences"]:
                #     print(
                #         f"Evidence Index {ev.get('evidence_index')} (Original ID: {ev.get('original_id')}):"
                #     )
                #     print(f" Caption: {ev.get('image_caption')}")
                #     for chunk in ev.get("chunks", []):
                #         print(f"  [{chunk.get('chunk_id')}] {chunk.get('text_content')}")
                # print("-" * 40)
                print("\n--- Result ---")
                print(f"Predicted Label: {artifact['pred_label']}")
                print(f"Explanation: {artifact['explanation']}")
                print(f"True Label: {artifact['binary_label']}")
                print("\n--------------")

                # Save a copy to the new execution folder artifact directory
                new_json_dest_path = os.path.join(ARTIFACTS_DIR, f"{target_id}.json")
                with open(new_json_dest_path, "w", encoding="utf-8") as out_file:
                    json.dump(artifact, out_file, indent=4, ensure_ascii=False)

            except Exception as e:
                print(
                    f"\nError handling cached data for ID {target_id} at path {json_src_path}: {e}\n"
                )

    elif mode_choice == "2":
        print("\n--- Manual Entry Mode ---")
        claim_counter = 1

        while True:
            title_input = input(
                f"\n[{claim_counter}] Enter Claim Title/Text: "
            ).strip()
            if title_input.lower() in ["exit", "quit"]:
                print("Exiting interactive session. Goodbye!")
                break
            if not title_input:
                print("Title cannot be empty. Please try again.\n")
                continue

            content_input = None
            if is_content:
                content_input = input("Enter Claim Content: ").strip()
                if not content_input:
                    content_input = None

            date_input = input("Enter Claim Date: ").strip()
            if not date_input:
                date_input = None

            picture_input = input("Enter Picture File Path: ").strip()
            if not picture_input:
                picture_input = None

            try:
                mock_row = InteractiveRow(
                    row_id= int(time()),
                    title=title_input,
                    content=content_input,
                    date=date_input,
                    picture1_path=picture_input,
                    label=None,
                    binary_label=None,
                    source_file=None,
                )

                scenario_num = 1
                result_row = await process_row_async(
                    mock_row, scenario_num, TOP_K, ARTIFACTS_DIR, is_content
                )

                print("\n--- Result ---")
                print(f"Veracity Label: {result_row.get('pred_label')}")
                print(f"Explanation:\n{result_row.get('explanation')}")
                print("\n--------------")

            except Exception as e:
                print(
                    f"\nPipeline failed processing this entry: {type(e).__name__}: {e}\n"
                )

            claim_counter += 1


if __name__ == "__main__":
    asyncio.run(main())