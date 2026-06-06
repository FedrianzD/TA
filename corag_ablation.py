import asyncio
import json
import os
import pandas as pd
from tqdm.auto import tqdm
from dotenv import load_dotenv
from vector_store import vector_store
from llm_factory import VeracityLLMHandler, RobustLLMHandler, FollowUpLLMHandler, StanceLLMHandler
from util import extract_label_distribution, resolve_image_path, save_row_artifacts, get_majority_stance
from prompt_template import (
    get_initial_prompt,
    get_followup_check_prompt,
    get_followup_query_prompt,
    get_stance_prompt,
    get_veracity_prompt_robust 
)
import argparse
from cache_manager import ImageCacheManager
load_dotenv()
os.environ.pop('SSL_CERT_FILE', None)

llm = RobustLLMHandler()
follow_llm = FollowUpLLMHandler()
veracity_llm = VeracityLLMHandler()
stance_llm = StanceLLMHandler()
# cache_manager = ImageCacheManager(
#     claim_cache_file="data/claim_caption_cache_Qwen3.5-35B-A3B-GPTQ-Int4_CORAG.json",
#     evidence_cache_file="data/evidence_caption_cache_Qwen3.5-35B-A3B-GPTQ-Int4_CORAG.json"
# )
# cache_manager = ImageCacheManager(
#     claim_cache_file="data/claim_caption_cache_gemma4_e4b_CORAG.json",
#     evidence_cache_file="data/evidence_caption_cache_gemma4_e4b_CORAG.json"
# )
cache_manager = ImageCacheManager(
    claim_cache_file="data/claim_caption_cache_Qwen3.5-35B_Ollama_CORAG.json",
    evidence_cache_file="data/evidence_caption_cache_Qwen3.5-35B_Ollama_CORAG.json"
)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

async def GenerateFirstQuestion(text_claim: str, claim_image_caption: str, date_info: str) -> tuple:
    prompt = get_initial_prompt(text_claim, claim_image_caption, date_info)
    response = await llm.ainvoke(prompt)
    return response, prompt

async def VectorQA(question: str, top_k: int = 5) -> tuple:
    """Retrieve relevant evidence from the vector store and answer the question.
 
    Returns:
        (answer, evidence_sections_json, original_ids)
    """
    query = f"Instruct: Retrieve evidence helpful to answer the question.\n\nQuery:\n{question}"
    docs = vector_store.similarity_search(query, k=top_k)
 
    docs_by_key = {}
    for doc in docs:
        original_id = doc.metadata.get("original_id")
        evidence_id = doc.metadata.get("evidence_id")
        chunk_id = doc.metadata.get("chunk_id")
        pic_paths = doc.metadata.get("picture2_path", [])
 
        key = (original_id, evidence_id)
        if key not in docs_by_key:
            docs_by_key[key] = {
                "chunks": [],
                "picture2_path": pic_paths
            }
        
        docs_by_key[key]["chunks"].append({
            "chunk_id": chunk_id,
            "text": doc.page_content
        })
 
    original_ids = set(original_id for (original_id, _) in docs_by_key.keys())
    evidence_sections_formatted = []
    evidence_sections_json = []
    evidence_counter = 1
 
    for (original_id, evidence_id), data in docs_by_key.items():
        chunks = data["chunks"]
        pic_paths = data["picture2_path"]

        # Inisialisasi Log JSON untuk debugging
        evidence_json = {
            "evidence_index": evidence_counter,
            "original_id": original_id,
            "evidence_id": evidence_id,
            "resolved_image_path": None,
            "image_caption": None,
            "chunks": []
        }
 
        # section_parts = [f"<evidence index='{evidence_counter}' source_id='{original_id}' sub_id='{evidence_id}'>"]
        section_parts = [f"=== BUKTI {evidence_counter} ==="]
        # Evidence image captioning
        if pic_paths:
            pic_path = resolve_image_path(pic_paths, "picture-2")
            evidence_json["resolved_image_path"] = pic_path
 
            if pic_path:
                caption = await cache_manager.get_cached_evidence_caption_async(image_path=pic_path, optional_context=question)
 
                if caption:
                    # section_parts.append(f"  <visual_description>{caption}</visual_description>")
                    section_parts.append(f"Deskripsi Visual Gambar Bukti {evidence_counter}: {caption}")
                    evidence_json["image_caption"] = caption
 
        # Text chunks
        # section_parts.append("  <text_chunks>")
        section_parts.append(f"Potongan Teks Bukti {evidence_counter}:")
        for chunk in chunks:
            display_id = f"{evidence_counter}.{chunk['chunk_id']}"
            # section_parts.append(f"    <chunk id='{display_id}'>{chunk['text']}</chunk>")
            section_parts.append(f"[{display_id}] {chunk['text']}")
            
            evidence_json["chunks"].append({
                "chunk_id": display_id,
                "text": chunk['text']
            })
 
        # section_parts.append("  </text_chunks>")
        # section_parts.append("</evidence>")
        
        evidence_sections_formatted.append("\n".join(section_parts))
        evidence_sections_json.append(evidence_json)
        evidence_counter += 1
 
    evidence_combined = "\n\n".join(evidence_sections_formatted)
 
    prompt = (
        f"You are an information retrieval system for an automated fact-checking pipeline. "
        f"Your task is to answer the question factually based solely on the provided evidence.\n\n"
        f"Instructions:\n"
        f"1. Answer the question directly using relevant evidence.\n"
        f"2. Only answer what is asked.\n"
        f"3. Do NOT include unrelated details, but do NOT omit context that changes interpretation.\n"
        f"4. Do NOT include any information from irrelevant evidence chunks. If a chunk is not relevant, ignore it completely.\n"
        f"5. If no relevant evidence exists, state only: 'Tidak cukup bukti untuk menjawab pertanyaan ini.'\n"
        f"6. If evidence indicates content is edited, misleading, or out of context, explicitly state that.\n"
        f"7. Answer in Indonesian, concise, maximum 3 sentences.\n\n"
        f"Question: {question}\n\n"
        f"Evidence:\n{evidence_combined}\n\n"
        f"Answer:"
    )
    answer = await llm.ainvoke(prompt)
 
    return answer, evidence_sections_json, list(original_ids), prompt


async def followup_needed(text_claim: str, claim_image_caption: str, qa_pairs: str) -> tuple:
    """Returns True if more follow-up questions are needed, False if there is enough information. Also returns the prompt used for logging."""
    prompt = get_followup_check_prompt(text_claim, claim_image_caption, qa_pairs)
    response = await follow_llm.ainvoke(prompt)
    
    # Clean, direct boolean assignment
    needs_more_info = response["parsed"].needs_more_info
    
    return needs_more_info, prompt


async def FollowupQuestion(text_claim: str, claim_image_caption: str, qa_pairs: str) -> tuple:
    """Generate the next follow-up question based on QA history. Also returns the prompt used for logging."""
    prompt = get_followup_query_prompt(text_claim, claim_image_caption, qa_pairs)
    response = await llm.ainvoke(prompt)
    return response, prompt


async def corag(
    text_claim: str,
    claim_image_caption: str,
    top_k: int = 5,
    date_info: str = "",
    no_of_steps: int = 3,
    disable_early_stopping: bool = False,
) -> tuple:
    """
    Chain of RAG (CoRAG) – Algorithm 1.
 
    Args:
        text_claim:           The unverified claim C.
        claim_image_caption:  The caption for the claim image.
        top_k:           Number of evidence chunks to retrieve per step.
        date_info:       Date information used to frame questions.
        no_of_steps:     Maximum number of QA iterations.
 
    Returns:
        (steps, all_evidences)
        - steps: list of {question, answer, original_ids, evidences} per iteration
        - all_evidences: deduplicated evidence chunks across all steps
        - followUpNeededList: list of booleans indicating if more follow-up was needed after each step
        - llm_logs: list of {step, type, prompt, response} for all
    """
    Question, first_question_prompt = await GenerateFirstQuestion(text_claim, claim_image_caption, date_info)
    QAPairs = []   # list of (question, answer) — used for prompt context
    steps = []     # full detail: {question, evidences, answer}
    counter = 0
    followUpNeeded = True
    followUpNeededList = []

    qa_history_string = ""
    llm_logs = [
        {
            "step": 0,
            "type": "GenerateFirstQuestion",
            "prompt": first_question_prompt,
            "response": Question
        }
    ]

    while counter < no_of_steps and followUpNeeded:
        Answer, evidences, original_ids, vectorqa_prompt = await VectorQA(Question, top_k=top_k)
        llm_logs.append({
            "step": counter + 1,
            "type": "VectorQA",
            "question": Question,
            "prompt": vectorqa_prompt,
            "response": Answer
        })

        QAPairs.append((Question, Answer))
        steps.append({
            "question": Question,
            "answer": Answer,
            "original_ids": original_ids,
            "evidences": evidences
        })

        step_idx = counter + 1
        qa_history_string += f"Question {step_idx}: {Question}\nAnswer {step_idx}: {Answer}\n\n"
 
        followUpNeeded_LLM, followup_check_prompt = await followup_needed(text_claim, claim_image_caption, qa_history_string)
        followUpNeededList.append(followUpNeeded_LLM)
        llm_logs.append({
            "step": counter + 1,
            "type": "followup_needed",
            "prompt": followup_check_prompt,
            "response": str(followUpNeeded_LLM)
        })

        if disable_early_stopping:
            actual_followUpNeeded = True # Force it to keep going
        else:
            actual_followUpNeeded = followUpNeeded_LLM
 
        if actual_followUpNeeded and (counter + 1 < no_of_steps):
            Question, followup_question_prompt = await FollowupQuestion(text_claim, claim_image_caption, qa_history_string)
            llm_logs.append({
                "step": counter + 1,
                "type": "FollowupQuestion",
                "prompt": followup_question_prompt,
                "response": Question
            })
 
        counter += 1
 
    return steps, followUpNeededList, llm_logs

async def predict_veracity(text_claim: str, claim_image_caption: str, corag_steps: list, date_info: str = "", row_id: str = "Unknown"):
    """
    Formats the CoRAG QA history and raw deduplicated evidence, then calls the Veracity LLM.
    Returns 
    - dict with 'parsed' (VerificationResult) and 'reasoning'.
    - the final prompt used for veracity prediction (for logging/artifact purposes).
    """
    # QA pairs as reasoning trail
    evidence_pairs = ""
    for idx, step in enumerate(corag_steps, 1):
        evidence_pairs += f"Question {idx}: {step['question']}\n"
        evidence_pairs += f"Answer {idx}: {step['answer']}\n\n"
 
    prompt = get_veracity_prompt_robust(
        text_claim=text_claim,
        claim_image_caption=claim_image_caption,
        evidences=evidence_pairs.strip(),
        date_info=date_info
    )
 
    return await veracity_llm.ainvoke(prompt, row_id=row_id), prompt

async def process_row(row, TOP_K, NO_OF_STEPS, ARTIFACTS_DIR, is_content=False, DISABLE_EARLY_STOPPING=False):
    # 1. Safely Handle Title and Content
    title = getattr(row, "title", "")
    content = getattr(row, "content", None)
    
    text_claim = f"Klaim Teks: {title}"
    if is_content and pd.notna(content):
        content_str = str(content).strip()
        if content_str and content_str.lower() != "nan":
            text_claim += f"\n\nKonten Klaim: {content_str}"
            
    # 2. Safely Handle Date
    raw_date = getattr(row, "date", None)
    if pd.notna(raw_date) and str(raw_date).strip() and str(raw_date).lower() != "nan":
        date_info = f"Klaim dibuat sebelum tanggal: {str(raw_date).strip()}\n"
    else:
        date_info = ""

    # 3. Handle Visuals
    claim_image_path = resolve_image_path(getattr(row, "picture1_path", None), "picture-1")
    claim_visual_section = ""
    
    if claim_image_path:
        caption = await cache_manager.get_cached_claim_caption_async(claim_image_path, text_claim)
        if caption:
            claim_visual_section = f"\nDeskripsi Visual Klaim: {caption}"
    
    # 4. Fetch Gold Evidence safely using int casting
    gold_evidence = vector_store.get(
        where={"original_id": int(row.id)}
    )

    # 5. Execute CoRAG
    steps, followUpNeededList, llm_logs = await corag(
        text_claim=text_claim,
        claim_image_caption=claim_visual_section.strip(),
        top_k=TOP_K,
        date_info=date_info,
        no_of_steps=NO_OF_STEPS,
        disable_early_stopping=DISABLE_EARLY_STOPPING
    )

    # 6. Calculate LLM Stop Step
    try:
        LLM_stop_step = followUpNeededList.index(False) + 1
    except ValueError:
        LLM_stop_step = NO_OF_STEPS

    stance_results = {}
    for idx, step in enumerate(steps, 1):
        stance_prompt = get_stance_prompt(
            text_claim=text_claim,
            claim_image_caption=claim_visual_section.strip(),
            question=step["question"],
            answer=step["answer"]
        )
        
        stance_result = await stance_llm.ainvoke(stance_prompt, row_id=f"{row.id}_stance_turn_{idx}")
        
        # Capture and map to wide-format labels per turn (for csv)
        chosen_label = stance_result['parsed'].label
        stance_results[f"stance_label_step_{idx}"] = chosen_label
        stance_results[f"stance_explain_step_{idx}"] = stance_result['parsed'].explanation
  
        turn_stance_confidence = None
        stance_logprobs = stance_result.get('logprobs', None)
        if stance_logprobs is not None:
            turn_stance_confidence = extract_label_distribution(stance_logprobs, ["Supported", "Refuted", "Neutral"])
            stance_results[f"stance_label_step_{idx}_confidence"] = turn_stance_confidence
        
        # Inline append to steps list so it automatically saves inside your deep JSON artifact
        step["stance_label"] = chosen_label
        step["stance_explanation"] = stance_result['parsed'].explanation
        step["stance_confidence"] = turn_stance_confidence

    target_steps = [1, 2, 3, 4, 5]
    QA_length_ablation_results = {}

    # 7. Step Length Ablation Loop
    for k in target_steps:
        if k > len(steps):
            continue
            
        sliced_steps = steps[:k]
        
        # Pure QA history prediction path
        final_result, veracity_prompt = await predict_veracity(
            text_claim=text_claim,
            claim_image_caption=claim_visual_section.strip(),
            corag_steps=sliced_steps,
            date_info=date_info,
            row_id=f"{row.id}_step_{k}"
        )
        
        veracity_label = final_result['parsed'].label
        QA_length_ablation_results[f"pred_label_step_{k}"] = veracity_label
        QA_length_ablation_results[f"explanation_step_{k}"] = final_result['parsed'].explanation
        turn_veracity_confidence = None
        veracity_logprobs = final_result.get('logprobs', None)
        if veracity_logprobs is not None:
            turn_veracity_confidence = extract_label_distribution(veracity_logprobs, ["Supported", "Refuted", "Not Enough Information"])
            QA_length_ablation_results[f"pred_label_step_{k}_confidence"] = turn_veracity_confidence

        historical_stances = [stance_results[f"stance_label_step_{idx}"] for idx in range(1, k + 1)]
        QA_length_ablation_results[f"majority_stance_step_{k}"] = get_majority_stance(historical_stances)

        llm_logs.append({
            "step": f"final_eval_at_depth_{k}",
            "type": "predict_veracity_ablation",
            "prompt": veracity_prompt,
            "response": {
                "label": veracity_label,
                "explanation": final_result['parsed'].explanation,
                "confidence": turn_veracity_confidence,
            }
        })

    # 7. Package Results
    result_row = {
        "id":                  row.id,
        "date":                raw_date,
        "true_label":          getattr(row, "label", None),
        "binary_label":        getattr(row, "binary_label", None),
        
        "text_claim":          text_claim.strip(),
        "claim_image_caption": claim_visual_section.strip(),

        "QA_pairs":            json.dumps([{"question": step["question"], "answer": step["answer"]} for step in steps], ensure_ascii=False),
        "total_step_count":          len(steps),
        "LLM_stop_step":           LLM_stop_step,
        "retrieved_original_ids":        json.dumps([step.get("original_ids", []) for step in steps], ensure_ascii=False),

        **stance_results,
        **{k: v for k, v in QA_length_ablation_results.items() if "label" in k or "majority_stance" in k}
        
        
    }

    artifact = {
        "id":                  result_row["id"],
        "date":                result_row["date"],
        "true_label":          result_row["true_label"],
        "binary_label":        result_row["binary_label"],

        "text_claim":          result_row["text_claim"],
        "claim_image_caption": result_row["claim_image_caption"],

        "total_step_count":          result_row["total_step_count"],
        "LLM_stop_step":           result_row["LLM_stop_step"],

        "full_generated_steps": [
            {
                "question": s["question"], 
                "answer": s["answer"], 
                "original_ids": s.get("original_ids", []), 
                "stance": s.get("stance_label", ""),
                "stance_explanation": s.get("stance_explanation", ""),
                "stance_confidence": s.get("stance_confidence", None)
            } for s in steps
        ],
        "followUpNeededList":  followUpNeededList,
        "QA_length_ablation_evals":       QA_length_ablation_results,



        "retrieved_original_ids":        [step.get("original_ids", []) for step in steps],
        "evidences":           [step.get("evidences", []) for step in steps],

        "gold_evidence":       gold_evidence,
        "llm_logs":            llm_logs,

    }

    save_row_artifacts(output_dir=ARTIFACTS_DIR, row_id=row.id, result_row=artifact)

    return result_row


async def main():
    parser = argparse.ArgumentParser(description="Run CoRAG pipeline.")
    parser.add_argument("--run_name", type=str, default="run-1", help="Name of the trial run")
    parser.add_argument("--model_name", type=str, default="default-model", help="Name of the model being evaluated")
    parser.add_argument("--is_content", type=str, default="False", help="Whether to use content in the claim")
    parser.add_argument("--data", type=str, required=True, help="Path to the input CSV file")
    
    # --- NEW ABLATION ARGUMENTS ---
    parser.add_argument("--no_of_steps", type=int, default=6, help="Maximum number of QA iterations")
    args = parser.parse_args()

    NO_OF_STEPS = args.no_of_steps
    DISABLE_EARLY_STOPPING = True
    TOP_K = 5
    BATCH_SIZE = 1
    INPUT_CSV  = args.data
    MAX_RETRIES = 3
    is_content = args.is_content.lower() == "true"
    dataset_name = os.path.splitext(os.path.basename(INPUT_CSV))[0]
    safe_model_name = args.model_name.replace("/", "-")
    
    # Folder structure simplified: purely run-based
    FOLDER = f"data/corag_ablation/{safe_model_name}/{dataset_name}/{args.run_name}"
    os.makedirs(FOLDER, exist_ok=True)
    
    OUTPUT_CSV = f"{FOLDER}/corag_results_top_{TOP_K}_steps_{NO_OF_STEPS}.csv"
    ARTIFACTS_DIR = f"{FOLDER}/json_artifacts_top_{TOP_K}_steps_{NO_OF_STEPS}"
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    LIMIT = None

    df = pd.read_csv(INPUT_CSV)

    # Resume Logic (Handle Empty File Error safely)
    if os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0:
        try:
            done_ids = set(pd.read_csv(OUTPUT_CSV)["id"].tolist())
            print(f"[Resume] Found {len(done_ids)} already-processed rows. Skipping them.")
        except Exception:
            done_ids = set()
    else:
        done_ids = set()

    pending = df[~df["id"].isin(done_ids)]
    if LIMIT is not None:
        pending = pending.head(LIMIT)
    print(f"[Info] Processing {len(pending)} rows in batches of {BATCH_SIZE}.")

    rows = list(pending.itertuples())
    processed = 0

    write_header = not (os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0)

    for batch_start in tqdm(range(0, len(rows), BATCH_SIZE), desc="Batches"):
        current_batch = rows[batch_start : batch_start + BATCH_SIZE]
        valid_results = []
        attempts = 0

        while current_batch and attempts < MAX_RETRIES:
            tasks = [
                process_row(row, TOP_K, NO_OF_STEPS, ARTIFACTS_DIR, is_content, DISABLE_EARLY_STOPPING)
                for row in current_batch
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            failed_rows = []
            for row, result in zip(current_batch, results):
                if isinstance(result, Exception):
                    tqdm.write(f"Error on row {row.id} (Attempt {attempts + 1}): {type(result).__name__}: {result}")
                    failed_rows.append(row)
                else:
                    valid_results.append(result)

            current_batch = failed_rows
            attempts += 1

            if current_batch and attempts < MAX_RETRIES:
                tqdm.write(f"Retrying {len(current_batch)} failed rows... (Attempt {attempts + 1} of {MAX_RETRIES})")
                await asyncio.sleep(10)

        if current_batch:
            tqdm.write(f"WARNING: {len(current_batch)} rows failed permanently after {MAX_RETRIES} attempts.")

        if valid_results:
            pd.DataFrame(valid_results).to_csv(
                OUTPUT_CSV,
                mode="a",
                header=write_header,
                index=False,
            )
            write_header = False
            processed += len(valid_results)

        tqdm.write(f"[Batch] Done {min(batch_start + BATCH_SIZE, len(rows))}/{len(rows)} rows.")

    print(f"\nDone. Processed {processed} rows. Output: {OUTPUT_CSV}")

if __name__ == "__main__":
    asyncio.run(main())