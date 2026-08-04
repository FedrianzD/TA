import asyncio
from datetime import datetime
from time import time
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
cache_manager = ImageCacheManager(
    claim_cache_file="data/claim_cache.json",
    evidence_cache_file="data/evidence_cache.json"
)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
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
        picture2_path = doc.metadata.get("picture2_path", [])
        evidence_caption = doc.metadata.get("picture2_caption", "")
 
        key = (original_id, evidence_id)
        if key not in docs_by_key:
            docs_by_key[key] = {
                "chunks": [],
                "picture2_path": picture2_path,
                "picture2_caption": evidence_caption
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
        picture2_path = data["picture2_path"]
        picture2_caption = data["picture2_caption"]

        # Inisialisasi Log JSON untuk debugging
        evidence_json = {
            "evidence_index": evidence_counter,
            "original_id": original_id,
            "evidence_id": evidence_id,
            "resolved_image_path": None,
            "image_caption": None,
            "chunks": []
        }
 
        section_parts = [f"=== BUKTI {evidence_counter} ==="]
        # Evidence image captioning
        if picture2_path:
            pic_path = resolve_image_path(picture2_path, "picture-2")
            evidence_json["resolved_image_path"] = pic_path
            section_parts.append(f"Deskripsi Visual Gambar Bukti {evidence_counter}: {picture2_caption}")
            evidence_json["image_caption"] = picture2_caption
 
        # Text chunks
        section_parts.append(f"Potongan Teks Bukti {evidence_counter}:")
        for chunk in chunks:
            display_id = f"{evidence_counter}.{chunk['chunk_id']}"
            section_parts.append(f"[{display_id}] {chunk['text']}")
            
            evidence_json["chunks"].append({
                "chunk_id": display_id,
                "text": chunk['text']
            })
        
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
    QAPairs = []   # list of (question, answer)
    steps = []     # full detail: {question, evidences, answer}
    counter = 0
    followUpNeeded = True
    followUpNeededList = []
    print("\n--- Question Answer Generation ---")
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
        print(f"\nQuestion: {Question}\nAnswer: {Answer}\n")

        followUpNeeded, followup_check_prompt = await followup_needed(text_claim, claim_image_caption, qa_history_string)
        followUpNeededList.append(followUpNeeded)
        llm_logs.append({
            "step": counter + 1,
            "type": "followup_needed",
            "prompt": followup_check_prompt,
            "response": str(followUpNeeded)
        })

        print(f"Follow-up Needed: {followUpNeeded}\n")
        if followUpNeeded and (counter + 1 < no_of_steps):
            Question, followup_question_prompt = await FollowupQuestion(text_claim, claim_image_caption, qa_history_string)
            llm_logs.append({
                "step": counter + 1,
                "type": "FollowupQuestion",
                "prompt": followup_question_prompt,
                "response": Question
            })

        counter += 1

    return steps, followUpNeededList, llm_logs

async def predict_veracity(text_claim: str, claim_image_caption: str, corag_steps: list, date_info: str = "", row_id: int = None) -> tuple:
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

async def process_row(row, TOP_K, NO_OF_STEPS, ARTIFACTS_DIR, is_content=False):
    # 1. Safely Handle Title and Content
    title = getattr(row, "title", "")
    content = getattr(row, "content", None)
    
    text_claim = f"Klaim Teks: {title}"
    if is_content and pd.notna(content):
        content_str = str(content).strip()
        if content_str:
            text_claim += f"\nKonten Klaim: {content_str}"
            
    # 2. Safely Handle Date
    raw_date = getattr(row, "date", None)
    if pd.notna(raw_date) and str(raw_date).strip() and str(raw_date).lower() != "nan":
        date_info = f"Klaim dibuat sebelum tanggal: {str(raw_date).strip()}"
    else:
        date_info = ""

    # 3. Handle Visuals
    claim_image_path = resolve_image_path(getattr(row, "picture1_path", None), "picture-1")
    claim_visual_section = ""
    
    if claim_image_path:
        caption = await cache_manager.get_cached_claim_caption_async(claim_image_path)
        if caption:
            claim_visual_section = f"Deskripsi Visual Klaim: {caption}"
            print(f"\nClaim Image Caption: {caption}\n")
    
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
    )

    # 6. Calculate LLM Stop Step
    try:
        LLM_stop_step = followUpNeededList.index(False) + 1
    except ValueError:
        LLM_stop_step = NO_OF_STEPS

    # Pure QA history prediction path
    final_result, veracity_prompt = await predict_veracity(
        text_claim=text_claim,
        claim_image_caption=claim_visual_section.strip(),
        corag_steps=steps,
        date_info=date_info,
        row_id=row.id
    )
     
    veracity_label = final_result['parsed'].label
    veracity_explanation = final_result['parsed'].explanation
    
    # Extract confidence distribution if logprobs are present
    veracity_confidence = None
    veracity_logprobs = final_result.get('logprobs', None)
    if veracity_logprobs is not None:
        veracity_confidence = extract_label_distribution(
            veracity_logprobs, 
            ["Supported", "Refuted", "Not Enough Information"]
        )

    # Log the final evaluation details
    llm_logs.append({
        "step": "final_veracity_evaluation",
        "type": "predict_veracity",
        "prompt": veracity_prompt,
        "response": {
            "label": veracity_label,
            "explanation": veracity_explanation,
            "confidence": veracity_confidence,
        }
    })

    # 8. Package Results
    result_row = {
        "id":                  row.id,
        "date":                raw_date,
        "true_label":          getattr(row, "label", None),
        "binary_label":        getattr(row, "binary_label", None),
        
        "text_claim":          text_claim.strip(),
        "claim_image_caption": claim_visual_section.strip(),

        "QA_pairs":            json.dumps([{"question": step["question"], "answer": step["answer"]} for step in steps], ensure_ascii=False),
        "total_step_count":    len(steps),
        "LLM_stop_step":       LLM_stop_step,
        "retrieved_original_ids": json.dumps([step.get("original_ids", []) for step in steps], ensure_ascii=False),
        
        "pred_label":          veracity_label,
        "explanation":         veracity_explanation,
        "confidence":          veracity_confidence
    }

    artifact = {
        "id":                  result_row["id"],
        "date":                result_row["date"],
        "true_label":          result_row["true_label"],
        "binary_label":        result_row["binary_label"],

        "text_claim":          result_row["text_claim"],
        "claim_image_caption": result_row["claim_image_caption"],

        "total_step_count":    result_row["total_step_count"],
        "LLM_stop_step":       result_row["LLM_stop_step"],

        "full_generated_steps": [
            {
                "question": s["question"], 
                "answer": s["answer"], 
                "original_ids": s.get("original_ids", [])
            } for s in steps
        ],
        "followUpNeededList":  followUpNeededList,
        
        "pred_label":          veracity_label,
        "explanation":         veracity_explanation,
        "confidence":          veracity_confidence,

        "retrieved_original_ids": [step.get("original_ids", []) for step in steps],
        "evidences":              [step.get("evidences", []) for step in steps],

        "gold_evidence":       gold_evidence,
        "llm_logs":            llm_logs,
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
    parser = argparse.ArgumentParser(description="Run CoRAG pipeline.")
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
    parser.add_argument(
        "--no_of_steps", type=int, default=5, help="Maximum number of QA iterations"
    )

    args = parser.parse_args()

    # Configuration adjustments
    NO_OF_STEPS = args.no_of_steps
    TOP_K = 5
    is_content = args.is_content.lower() == "true"
    safe_model_name = args.model_name.replace("/", "-")

    FOLDER = f"data/corag_interactive/{safe_model_name}/{args.run_name}"
    os.makedirs(FOLDER, exist_ok=True)

    OUTPUT_CSV = f"{FOLDER}/corag_results_top_{TOP_K}_steps_{NO_OF_STEPS}.csv"
    ARTIFACTS_DIR = f"{FOLDER}/json_artifacts_top_{TOP_K}_steps_{NO_OF_STEPS}"
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    print("=" * 60)
    print(f" CoRAG Session Initialized ")
    print(f" Model: {args.model_name} | Max Steps: {NO_OF_STEPS}")
    print("=" * 60)

    # ----------------------------------------------------
    # Terminal-based Mode Selection
    # ----------------------------------------------------
    print("Select Execution Mode:")
    print(" [1] Look up a claim by ID")
    print(" [2] Enter claim details manually")
    print("-" * 60)

    while True:
        mode_choice = input("Enter choice (1 or 2): ").strip()
        if mode_choice in ["1", "2"]:
            break
        print("Invalid choice. Please enter 1 or 2.")

    # ==========================================
    # MODE 1: Read Row via DataFrame ID
    # ==========================================
    if mode_choice == "1":
        print("\n--- DataFrame ID Lookup Mode ---")
        try:
            combined_df = load_combined_dataframe()
            combined_df["id_str"] = combined_df["id"].astype(str)
        except Exception as e:
            print(f"Failed to load datasets: {e}")
            return
        

        while True:
            target_id = input(
                "Enter Claim ID to fetch: "
            ).strip()
            if target_id.lower() in ["exit", "quit"]:
                print("Exiting session. Goodbye!")
                return

            target_row = combined_df[combined_df["id_str"] == target_id]

            if target_row.empty:
                print(f"ID '{target_id}' not found in combined datasets.\n")
                continue

            row_data = target_row.iloc[0]
            source_file = row_data.get("source_file", None)
            clean_source_folder = source_file.replace(".csv", "")

            # Construct the path to the historical ablation JSON
            json_src_path = f"data/corag_ablation/Qwen 3.5 35B Ollama/{clean_source_folder}/final_run_3/json_artifacts_top_5_steps_5/{target_id}.json"

            try:
                import json

                with open(json_src_path, "r", encoding="utf-8") as file:
                    cached_data = json.load(file)

                stop_step = cached_data.get("LLM_stop_step", 5)
                ablation_evals = cached_data.get("QA_length_ablation_evals", {})

                artifact = {
                    "id":                  cached_data["id"],
                    "date":                cached_data["date"],
                    "true_label":          cached_data["true_label"],
                    "binary_label":        cached_data["binary_label"],

                    "text_claim":          cached_data["text_claim"],
                    "claim_image_caption": cached_data["claim_image_caption"],

                    "LLM_stop_step":       cached_data["LLM_stop_step"],

                    "full_generated_steps": [
                        {
                            "question": s["question"], 
                            "answer": s["answer"], 
                            "original_ids": s.get("original_ids", [])
                        } for s in cached_data.get("full_generated_steps", [])[:stop_step]
                    ],
                    "followUpNeededList":  cached_data["followUpNeededList"],
                    
                    "pred_label":          ablation_evals.get(f"pred_label_step_{stop_step}"),
                    "explanation":         ablation_evals.get(f"explanation_step_{stop_step}"),
                    "confidence":          ablation_evals.get(f"pred_label_step_{stop_step}_confidence"),

                    "retrieved_original_ids": cached_data.get("retrieved_original_ids", []),
                    "evidences":                cached_data.get("evidences", []),

                    "gold_evidence":       cached_data.get("gold_evidence", []),
                    "llm_logs":            cached_data.get("llm_logs", []),
                }
                print("\n--------------------------------\n")
                print(f"Claim ID: {artifact['id']}")
                print(f"{artifact['text_claim']}")
                print(f"{artifact['claim_image_caption']}\n")


                print("\n--- Question Answer Generation ---")
                qa_history_string = ""
                for i, step in enumerate(artifact["full_generated_steps"]):
                    qa_history_string += f"Question {i + 1}: {step['question']}\nAnswer {i + 1}: {step['answer']}\n\n"
                
                print(qa_history_string)

                print("\n--- Result ---")
                print(f"Veracity Label: {artifact['pred_label']}")
                print(f"Explanation: {artifact['explanation']}")
                print(f"True Label: {artifact['binary_label']}")
                print("\n--------------")

                new_json_dest_path = os.path.join(ARTIFACTS_DIR, f"{target_id}.json")
                with open(new_json_dest_path, "w", encoding="utf-8") as out_file:
                    json.dump(artifact, out_file, indent=4, ensure_ascii=False)

            except Exception as e:
                print(
                    f"\nError handling cached data for ID {target_id}: {e}\n"
                )
    # ==========================================
    # MODE 2: Manual Interactive Loop
    # ==========================================
    elif mode_choice == "2":
        print("\n--- Manual Entry Mode ---")
        claim_counter = 1

        while True:
            title_input = input(f"Enter Claim Title/Text: ").strip()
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

            try:
                result_row = await process_row(
                    row=mock_row,
                    TOP_K=TOP_K,
                    NO_OF_STEPS=NO_OF_STEPS,
                    ARTIFACTS_DIR=ARTIFACTS_DIR,
                    is_content=is_content,
                )

                print("\n--- Result ---")
                print(f"Veracity Label: {result_row['pred_label']}")
                print(f"Explanation:\n{result_row['explanation']}")
                print("\n--------------")

            except Exception as e:
                print(
                    f"\nPipeline failed processing this entry: {type(e).__name__}: {e}\n"
                )

            claim_counter += 1


if __name__ == "__main__":
    asyncio.run(main())