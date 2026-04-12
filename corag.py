import asyncio
import json
import os
import pandas as pd
from tqdm.auto import tqdm
from dotenv import load_dotenv
from cache_manager import get_cached_claim_caption_async, get_cached_evidence_caption_async
from vector_store import vector_store
from robust_llm_handler import VeracityLLMHandler, RobustLLMHandler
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
veracity_llm = VeracityLLMHandler()


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

async def GenerateFirstQuestion(claim: str, year: str) -> str:
    prompt = get_initial_prompt(claim, year)
    response = await llm.ainvoke(prompt)
    return response

async def VectorQA(question: str, top_k: int = 5, evidence_lookup=None) -> tuple:
    """Retrieve relevant evidence from the vector store and answer the question.
    
    Returns:
        (answer, evidence_sections_json, evidence_ids)
    """
    query = f"Instruct: Retrieve evidence helpful to answer the question.\n\nQuery:\n{question}"
    docs = vector_store.similarity_search(query, k=top_k)
    
    docs_by_id = {}
    for doc in docs:
        eid = doc.metadata.get("original_id")
        if eid not in docs_by_id:
            docs_by_id[eid] = []
        docs_by_id[eid].append(doc.page_content)

    evidence_ids = set(docs_by_id.keys())
    evidence_sections_formatted = []  # for LLM prompt (string)
    evidence_sections_json = []       # for JSON debugging (dict)
    
    evidence_counter = 1 
    
    for eid, chunks in docs_by_id.items():
        # --- Formatted version (for LLM) ---
        section_parts = [f"=== BUKTI {evidence_counter} ==="]

        # --- JSON version (for debugging) ---
        evidence_json = {
            "evidence_index": evidence_counter,
            "evidence_id": eid,
            "image_caption": None,
            "chunks": []
        }
        
        # Evidence image captioning
        if evidence_lookup:
            pics = evidence_lookup.get(eid, {})
            pic_path = resolve_image_path(pics.get("picture2_path"), "picture-2")
            
            if pic_path:
                ev_context = question
                caption = await get_cached_evidence_caption_async(image_path=pic_path, optional_context=ev_context)
                
                if caption:
                    formatted_caption = f"Deskripsi Visual Gambar Bukti {evidence_counter}: {caption}"
                    section_parts.append(formatted_caption)
                    evidence_json["image_caption"] = caption  # clean string for JSON
        
        # Text chunks
        section_parts.append(f"Potongan Teks Bukti {evidence_counter}:")
        for j, chunk in enumerate(chunks, 1):
            section_parts.append(f"[{evidence_counter}.{j}] {chunk}")
            evidence_json["chunks"].append({
                "chunk_index": j,
                "text": chunk
            })
            
        evidence_sections_formatted.append("\n".join(section_parts))
        evidence_sections_json.append(evidence_json)
        evidence_counter += 1

    evidence_combined = "\n\n".join(evidence_sections_formatted)
    
    # prompt = (
    #     f"Berdasarkan bukti berikut, jawab pertanyaan secara singkat dan faktual.\n\n"
    #     f"Pertanyaan: {question}\n\n"
    #     f"Bukti:\n{evidence_combined}\n\n"
    #     f"Jawaban:"
    # )
    prompt = (
        f"Kamu adalah sistem pengambil informasi untuk pipeline fact-checking otomatis. "
        f"Tugasmu adalah menjawab pertanyaan secara faktual berdasarkan bukti yang diberikan.\n\n"
        f"Pertanyaan: {question}\n\n"
        f"Bukti:\n{evidence_combined}\n\n"
        f"Instruksi:\n"
        f"1. Jawab hanya berdasarkan bukti yang diberikan, jangan gunakan pengetahuan eksternal.\n"
        f"2. Jika pertanyaan mengandung nama atau entitas spesifik, sebutkan secara eksplisit dalam jawaban apakah entitas tersebut relevan atau tidak.\n"
        f"3. Jika bukti menyebutkan entitas LAIN yang menjawab pertanyaan, sebutkan juga implikasinya terhadap entitas yang ditanyakan.\n"
        f"4. Jika bukti tidak cukup untuk menjawab, nyatakan 'Tidak cukup bukti untuk menjawab pertanyaan ini.'\n"
        f"5. Jawab dalam 2-3 kalimat. Jangan terlalu singkat.\n\n"
        f"Jawaban:"
    )
    answer = await llm.ainvoke(prompt)
    evidence_ids = list(evidence_ids)

    return answer, evidence_sections_json, evidence_ids


async def FollowupCheck(claim: str, qa_pairs: list) -> bool:
    """Returns True if a follow-up question is still needed."""
    prompt = get_followup_check_prompt(claim, qa_pairs)
    response = await llm.ainvoke(prompt)
    return response.strip().lower() == "true"


async def FollowupQuestion(claim: str, qa_pairs: list) -> str:
    """Generate the next follow-up question based on QA history."""
    prompt = get_followup_query_prompt(claim, qa_pairs)
    return await llm.ainvoke(prompt)


async def corag(
    claim: str,
    top_k: int = 5,
    year: str = "2024",
    no_of_steps: int = 3,
    evidence_lookup: dict = None,
) -> list:
    """
    Chain of RAG (CoRAG) – Algorithm 1.

    Args:
        claim:          The unverified claim C.
        image_captions: Pre-generated captions for the image (IC).
        year:           Publication year used to frame questions.
        no_of_steps:    Maximum number of QA iterations.
        evidence_lookup: A dictionary mapping evidence IDs to their details.

    Returns:
        QAPairs: list of (question, answer) tuples.
    """
    Question = await GenerateFirstQuestion(claim, year)
    QAPairs = []   # list of (question, answer) — used for prompt context
    steps = []     # full detail: {question, evidences, answer}
    counter = 0
    followUpNeeded = True

    while counter < no_of_steps and followUpNeeded:
        Answer, evidences, evidence_ids = await VectorQA(Question, top_k=top_k, evidence_lookup=evidence_lookup)

        QAPairs.append((Question, Answer))
        steps.append({"question": Question, "answer": Answer, "evidence_ids": evidence_ids, "evidences": evidences})
        
        followUpNeeded = await FollowupCheck(claim, QAPairs)

        if followUpNeeded:
            Question = await FollowupQuestion(claim, QAPairs)

        counter += 1

    return steps

async def predict_veracity(claim: str, corag_steps: list, row_id: str = "Unknown"):
    """
    Formats the CoRAG Question-Answer history and calls the Veracity LLM. Returns dict with 'parsed' (VerificationResult) and 'reasoning'.
    """
    # Format the QA pairs from the CoRAG steps
    evidence_pairs = ""
    for idx, step in enumerate(corag_steps, 1):
        evidence_pairs += f"Question {idx}: {step['question']}\n"
        evidence_pairs += f"Answer {idx}: {step['answer']}\n\n"

    prompt = get_veracity_prompt_robust(claim=claim, evidence_pairs=evidence_pairs.strip())
    
    # Let the Veracity LLM handle the JSON enforcement
    return await veracity_llm.ainvoke(prompt, row_id=row_id)

async def process_row(row, TOP_K, NO_OF_STEPS, evidence_lookup, ARTIFACTS_DIR):
    text_claim = f"Klaim Teks: {row.title} {row.content}"
    date_val = str(getattr(row, "date", ""))
    year_val = date_val[:4] if len(date_val) >= 4 else "2024"

    claim_image_path = resolve_image_path(getattr(row, "picture1_path", None), "picture-1")
    claim_visual_section = ""
    
    if claim_image_path:
        caption = await get_cached_claim_caption_async(claim_image_path, text_claim)
        if caption:
            claim_visual_section = f"\nKlaim Gambar: {caption}"
    
    full_claim_context = text_claim + claim_visual_section
    gold_evidence = vector_store.get(
        where={"original_id": str(row.id)}
    )

    steps = await corag(
        claim=full_claim_context,
        top_k=TOP_K,
        year=year_val,
        no_of_steps=NO_OF_STEPS,
        evidence_lookup=evidence_lookup
    )

    final_result = await predict_veracity(
        claim=full_claim_context,
        corag_steps=steps,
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
        "evidence_ids":        json.dumps([step.get("evidence_ids", []) for step in steps], ensure_ascii=False),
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
        "explanation":         result_row["explanation"],
        "QA_pairs":            [{"question": step["question"], "answer": step["answer"]} for step in steps],
        "evidence_ids":        [step.get("evidence_ids", []) for step in steps],
        "evidences":           [step.get("evidences", []) for step in steps],
        "gold_evidence":       gold_evidence,
        "reasoning":           result_row["reasoning"],
    }

    save_row_artifacts(output_dir=ARTIFACTS_DIR, row_id=row.id, result_row=artifact)

    return result_row


async def main():
    TOP_K = 5
    NO_OF_STEPS = 3
    BATCH_SIZE = 8
    INPUT_CSV  = "data/dev_set.csv"
    OUTPUT_CSV = f"data/corag_results_top_{TOP_K}_steps_{NO_OF_STEPS}.csv"

    csv_name = os.path.splitext(os.path.basename(OUTPUT_CSV))[0]
    ARTIFACTS_DIR = os.path.join(os.path.dirname(OUTPUT_CSV), csv_name)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    LIMIT = 100

    df = pd.read_csv(INPUT_CSV)
    evidence_lookup = df.set_index("id")[["picture1_path", "picture2_path"]].to_dict("index")
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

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
