import asyncio
from datetime import datetime
import json
import os
import pandas as pd
from tqdm.auto import tqdm
from dotenv import load_dotenv
from cache_manager import get_cached_claim_caption_async, get_cached_evidence_caption_async
from vector_store import vector_store
from robust_llm_handler import VeracityLLMHandler, RobustLLMHandler, FollowUpLLMHandler
from util import resolve_image_path, save_row_artifacts
from prompt_template import (
    get_initial_prompt,
    get_followup_check_prompt,
    get_followup_query_prompt,
    get_veracity_prompt_robust 
)

load_dotenv()
os.environ.pop('SSL_CERT_FILE', None)

llm = RobustLLMHandler()
follow_llm = FollowUpLLMHandler()
veracity_llm = VeracityLLMHandler()


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

async def GenerateFirstQuestion(text_claim: str, claim_image_caption: str, date_info: str) -> str:
    prompt = get_initial_prompt(text_claim, claim_image_caption, date_info)
    response = await llm.ainvoke(prompt)
    return response

async def VectorQA(question: str, top_k: int = 5, evidence_lookup=None) -> tuple:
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
 
        key = (original_id, evidence_id)
        if key not in docs_by_key:
            docs_by_key[key] = []
        docs_by_key[key].append({
            "chunk_id": chunk_id,
            "text": doc.page_content
        })
 
    original_ids = set(original_id for (original_id, _) in docs_by_key.keys())
    evidence_sections_formatted = []
    evidence_sections_json = []
    evidence_counter = 1
 
    for (original_id, evidence_id), chunks in docs_by_key.items():
        # --- Formatted version (for LLM) ---
        section_parts = [f"=== BUKTI {evidence_counter} ==="]
 
        # --- JSON version (for debugging) ---
        evidence_json = {
            "evidence_index": evidence_counter,
            "original_id": original_id,
            "evidence_id": evidence_id,
            "image_caption": None,
            "chunks": []
        }
 
        # Evidence image captioning
        if evidence_lookup:
            pics = evidence_lookup.get(original_id, {})
            pic_path = resolve_image_path(pics.get("picture2_path"), "picture-2")
 
            if pic_path:
                caption = await get_cached_evidence_caption_async(image_path=pic_path, optional_context=question)
 
                if caption:
                    section_parts.append(f"Deskripsi Visual Gambar Bukti {evidence_counter}: {caption}")
                    evidence_json["image_caption"] = caption
 
        # Text chunks
        section_parts.append(f"Potongan Teks Bukti {evidence_counter}:")
        for chunk in chunks:
            section_parts.append(f"[{evidence_counter}.{chunk['chunk_id']}] {chunk['text']}")
            evidence_json["chunks"].append({
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"]
            })
 
        evidence_sections_formatted.append("\n".join(section_parts))
        evidence_sections_json.append(evidence_json)
        evidence_counter += 1
 
    evidence_combined = "\n\n".join(evidence_sections_formatted)
 
    prompt = (
        f"Kamu adalah sistem pengambil informasi untuk pipeline fact-checking otomatis. "
        f"Tugasmu adalah menjawab pertanyaan secara faktual berdasarkan bukti yang diberikan.\n\n"
        f"Pertanyaan: {question}\n\n"
        f"Bukti:\n{evidence_combined}\n\n"
        f"Instruksi:\n"
        f"1. Jawab hanya berdasarkan bukti yang diberikan\n"
        f"2. Jika pertanyaan mengandung nama atau entitas spesifik, sebutkan secara eksplisit dalam jawaban apakah entitas tersebut relevan atau tidak.\n"
        f"3. Jika bukti menyebutkan entitas LAIN yang menjawab pertanyaan, sebutkan juga implikasinya terhadap entitas yang ditanyakan.\n"
        f"4. Jika bukti tidak cukup untuk menjawab, nyatakan 'Tidak cukup bukti untuk menjawab pertanyaan ini.'\n"
        f"5. Jawab dalam 2-3 kalimat. Jangan terlalu singkat.\n\n"
        f"Jawaban:"
    )
    answer = await llm.ainvoke(prompt)
 
    return answer, evidence_sections_json, list(original_ids)


async def followup_needed(text_claim: str, claim_image_caption: str, qa_pairs: list) -> bool:
    """Returns True if more follow-up questions are needed, False if there is enough information."""
    prompt = get_followup_check_prompt(text_claim, claim_image_caption, qa_pairs)
    response = await follow_llm.ainvoke(prompt)
    has_enough_info = response["parsed"].follow_up == True
    return not has_enough_info


async def FollowupQuestion(text_claim: str, claim_image_caption: str, qa_pairs: list) -> str:
    """Generate the next follow-up question based on QA history."""
    prompt = get_followup_query_prompt(text_claim, claim_image_caption, qa_pairs)
    return await llm.ainvoke(prompt)


async def corag(
    text_claim: str,
    claim_image_caption: str,
    top_k: int = 5,
    date_info: str = "",
    no_of_steps: int = 3,
    evidence_lookup: dict = None,
) -> list:
    """
    Chain of RAG (CoRAG) – Algorithm 1.
 
    Args:
        text_claim:           The unverified claim C.
        claim_image_caption:  The caption for the claim image.
        top_k:           Number of evidence chunks to retrieve per step.
        date_info:       Date information used to frame questions.
        no_of_steps:     Maximum number of QA iterations.
        evidence_lookup: A dictionary mapping original_ids to their image details.
 
    Returns:
        (steps, all_evidences)
        - steps: list of {question, answer, original_ids, evidences} per iteration
        - all_evidences: deduplicated evidence chunks across all steps
    """
    Question = await GenerateFirstQuestion(text_claim, claim_image_caption, date_info)
    QAPairs = []   # list of (question, answer) — used for prompt context
    steps = []     # full detail: {question, evidences, answer}
    counter = 0
    followUpNeeded = True
    followUpNeededList = []
    seen_chunk_keys = set()   # (original_id, evidence_id, chunk_id)
    all_evidences = []  

    while counter < no_of_steps and followUpNeeded:
        Answer, evidences, original_ids = await VectorQA(Question, top_k=top_k, evidence_lookup=evidence_lookup)


        # Deduplicate evidence chunks across steps
        for ev in evidences:
            orig_id = ev["original_id"]
            ev_id = ev["evidence_id"]
            fresh_chunks = []
 
            for chunk in ev.get("chunks", []):
                key = (orig_id, ev_id, chunk["chunk_id"])
                if key not in seen_chunk_keys:
                    seen_chunk_keys.add(key)
                    fresh_chunks.append(chunk)
 
            if fresh_chunks:
                existing = next(
                    (e for e in all_evidences
                     if e["original_id"] == orig_id and e["evidence_id"] == ev_id),
                    None
                )
                if existing:
                    existing["chunks"].extend(fresh_chunks)
                else:
                    all_evidences.append({**ev, "chunks": fresh_chunks})

        QAPairs.append((Question, Answer))
        steps.append({
            "question": Question,
            "answer": Answer,
            "original_ids": original_ids,
            "evidences": evidences
        })
 
        followUpNeeded = await followup_needed(text_claim, claim_image_caption, QAPairs)
        followUpNeededList.append(followUpNeeded)
 
        if followUpNeeded:
            Question = await FollowupQuestion(text_claim, claim_image_caption, QAPairs)
 
        counter += 1
 
    return steps, all_evidences, followUpNeededList

async def predict_veracity(text_claim: str, claim_image_caption: str, corag_steps: list, all_evidences: list, date_info: str = "", row_id: str = "Unknown"):
    """
    Formats the CoRAG QA history and raw deduplicated evidence, then calls the Veracity LLM.
    Returns dict with 'parsed' (VerificationResult) and 'reasoning'.
    """
    # QA pairs as reasoning trail
    evidence_pairs = ""
    for idx, step in enumerate(corag_steps, 1):
        evidence_pairs += f"Question {idx}: {step['question']}\n"
        evidence_pairs += f"Answer {idx}: {step['answer']}\n\n"
 
    # Raw deduplicated evidence as ground truth
    raw_evidences = ""
    for ev in all_evidences:
        for chunk in ev.get("chunks", []):
            raw_evidences += f"- {chunk['text']}\n"
 
    prompt = get_veracity_prompt_robust(
        text_claim=text_claim,
        claim_image_caption=claim_image_caption,
        evidences=evidence_pairs.strip(),
        raw_evidences=raw_evidences.strip(),
        date_info=date_info
    )
 
    return await veracity_llm.ainvoke(prompt, row_id=row_id)

async def process_row(row, TOP_K, NO_OF_STEPS, evidence_lookup, ARTIFACTS_DIR):
    text_claim = f"Klaim Teks: {row.title}"
    date_val = str(getattr(row, "date", ""))

    claim_image_path = resolve_image_path(getattr(row, "picture1_path", None), "picture-1")
    claim_visual_section = ""
    
    if claim_image_path:
        caption = await get_cached_claim_caption_async(claim_image_path, text_claim)
        if caption:
            claim_visual_section = f"\nDeskripsi Visual Klaim: {caption}"
    
    full_claim_context = text_claim + claim_visual_section
    gold_evidence = vector_store.get(
        where={"original_id": int(row.id)}
    )

    steps, all_evidences, followUpNeededList = await corag(
        text_claim=full_claim_context,
        claim_image_caption=claim_visual_section.strip(),
        top_k=TOP_K,
        date_info=date_val,
        no_of_steps=NO_OF_STEPS,
        evidence_lookup=evidence_lookup
    )

    final_result = await predict_veracity(
        text_claim=full_claim_context,
        claim_image_caption=claim_visual_section.strip(),
        corag_steps=steps,
        all_evidences=all_evidences,
        date_info=date_val,
        row_id=str(row.id)
    )

    result_row = {
        "id":                  row.id,
        "date":                getattr(row, "date", None),
        "true_label":          getattr(row, "label", None),
        "binary_label":        getattr(row, "binary_label", None),
        "pred_label":          final_result['parsed'].label,
        "text_claim":          text_claim.strip(),
        "claim_image_caption": claim_visual_section.strip(),
        "QA_pairs":            json.dumps([{"question": step["question"], "answer": step["answer"]} for step in steps], ensure_ascii=False),
        "step_count":          len(steps),
        "evidences":           json.dumps([step.get("evidences", []) for step in steps], ensure_ascii=False),
        "original_ids":        json.dumps([step.get("original_ids", []) for step in steps], ensure_ascii=False),
        "reasoning":           final_result['reasoning'],
        "explanation":         final_result['parsed'].explanation,
    }

    artifact = {
        "id":                  result_row["id"],
        "date":                result_row["date"],
        "true_label":          result_row["true_label"],
        "binary_label":        result_row["binary_label"],
        "pred_label":          result_row["pred_label"],
        "text_claim":          result_row["text_claim"],
        "claim_image_caption": result_row["claim_image_caption"],
        "step_count":          result_row["step_count"],
        "followUpNeededList":  followUpNeededList,
        "explanation":         result_row["explanation"],
        "QA_pairs":            [{"question": step["question"], "answer": step["answer"]} for step in steps],
        "original_ids":        [step.get("original_ids", []) for step in steps],
        "evidences":           [step.get("evidences", []) for step in steps],
        "gold_evidence":       gold_evidence,
        "reasoning":           result_row["reasoning"],
    }

    save_row_artifacts(output_dir=ARTIFACTS_DIR, row_id=row.id, result_row=artifact)

    return result_row


async def main():
    TOP_K = 5
    NO_OF_STEPS = 6
    BATCH_SIZE = 10
    INPUT_CSV  = "data/dev_set.csv"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    is_content = os.getenv("USE_CONTENT").lower() == "true"
    if is_content:
        FOLDER = f"data/corag/content"
        os.makedirs(FOLDER, exist_ok=True)
    else:
        FOLDER = f"data/corag/no_content"
        os.makedirs(FOLDER, exist_ok=True)
    OUTPUT_CSV = f"{FOLDER}/corag_results_top_{TOP_K}_steps_{NO_OF_STEPS}_{timestamp}.csv"
    ARTIFACTS_DIR = f"{FOLDER}/json_artifacts_top_{TOP_K}_steps_{NO_OF_STEPS}_{timestamp}"

    LIMIT = 100

    df = pd.read_csv(INPUT_CSV)
    evidence_lookup = df.set_index("id")[["picture1_path", "picture2_path"]].to_dict("index")

    if os.path.exists(OUTPUT_CSV):
        done_ids = set(pd.read_csv(OUTPUT_CSV)["id"].tolist())
        print(f"[Resume] Found {len(done_ids)} already-processed rows. Skipping them.")
    else:
        done_ids = set()

    pending = df[~df["id"].isin(done_ids)]
    if LIMIT is not None:
        pending = pending.head(LIMIT)
    print(f"[Info] Processing {len(pending)} rows in batches of {BATCH_SIZE}.")

    rows = list(pending.itertuples())
    processed = 0

    for batch_start in tqdm(range(0, len(rows), BATCH_SIZE), desc="Batches"):
        batch = rows[batch_start : batch_start + BATCH_SIZE]

        tasks = [
            process_row(row, TOP_K, NO_OF_STEPS, evidence_lookup, ARTIFACTS_DIR)
            for row in batch
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        for row, result in zip(batch, results):
            if isinstance(result, Exception):
                tqdm.write(f"[Error] Row {row.id} skipped: {type(result).__name__}: {result}")
                continue
            else:
                pd.DataFrame([result]).to_csv(
                    OUTPUT_CSV,
                    mode="a",
                    header=not os.path.exists(OUTPUT_CSV) or (processed == 0 and len(done_ids) == 0),
                    index=False,
                )
                processed += 1

        tqdm.write(f"[Batch] Done {min(batch_start + BATCH_SIZE, len(rows))}/{len(rows)} rows.")

    print(f"\nDone. Processed {processed} rows. Output: {OUTPUT_CSV}")

if __name__ == "__main__":
    asyncio.run(main())
