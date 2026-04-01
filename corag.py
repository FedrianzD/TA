import json
import os
import pandas as pd
from tqdm.auto import tqdm
from dotenv import load_dotenv
from cache_manager import get_cached_claim_caption, get_cached_evidence_caption
from prompt_template import get_veracity_prompt 
from vector_store import vector_store
from robust_llm_handler import FatalRateLimitError, VeracityLLMHandler, RobustLLMHandler
from util import resolve_image_path
from prompt_template import (
    get_initial_prompt,
    get_followup_check_prompt,
    get_followup_query_prompt,
)

load_dotenv()
os.environ.pop('SSL_CERT_FILE', None)

llm = RobustLLMHandler(model_name="openai/gpt-oss-120b", temperature=0.1)
veracity_llm = VeracityLLMHandler(model_name="openai/gpt-oss-120b", temperature=0.1)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def GenerateFirstQuestion(claim: str, year: str) -> str:
    prompt = get_initial_prompt(claim, year)
    response = llm.invoke(prompt)
    return response

def VectorQA(question: str, top_k: int = 5, evidence_lookup=None) -> tuple:
    """Retrieve relevant evidence from the vector store and answer the question.
    
    Returns:
        (answer, evidences) where evidences is a list of retrieved document strings.
    """
    query =  f"Instruct: Retrieve evidence helpful to answer the question.\n\nQuery:\n{question}"
    docs = vector_store.similarity_search(query, k=top_k)
    
    docs_by_id = {}
    for doc in docs:
        eid = doc.metadata.get("original_id")
        if eid not in docs_by_id:
            docs_by_id[eid] = []
        docs_by_id[eid].append(doc.page_content)

    evidence_ids = set(docs_by_id.keys())
    # evidence_claim_image_captions = []
    evidence_sections = []
    # evidence_text_only_parts = [] 
    
    evidence_counter = 1 
    
    for eid, chunks in docs_by_id.items():
        section_parts = []
        section_parts.append(f"=== BUKTI {evidence_counter} ===")
        # text_only_section = [f"=== TEKS BUKTI {evidence_counter} (ID: {eid}) ==="]
        
        # 2. EVIDENCE CAPTIONING STRATEGY
        if evidence_lookup:
            pics = evidence_lookup.get(eid, {})
            pic_path = resolve_image_path(pics.get("picture2_path"), "picture-2")
            
            if pic_path:
                # TODO: ev_context can be the original claim and/or claim caption
                ev_context = question

                caption = get_cached_evidence_caption(image_path=pic_path, optional_context=ev_context)
                
                if caption:
                    formatted_caption = f"Deskripsi Visual Gambar Bukti {evidence_counter}: {caption}"
                    # evidence_claim_image_captions.append(formatted_caption)
                    section_parts.append(formatted_caption)
        
        # Add text chunks
        section_parts.append(f"Potongan Teks Bukti {evidence_counter}:")
        for j, chunk in enumerate(chunks, 1):
            section_parts.append(f"[{evidence_counter}.{j}] {chunk}")
            # text_only_section.append(f"[{evidence_counter}.{j}] {chunk}")
            
        evidence_sections.append("\n".join(section_parts))
        # evidence_text_only_parts.append("\n".join(text_only_section))
        evidence_counter += 1

    evidence_combined = "\n\n".join(evidence_sections)
    # evidence_image_info = "\n".join(evidence_claim_image_captions) if evidence_claim_image_captions else "Tidak ada gambar bukti."
    # evidence_text_formatted = "\n\n---\n\n".join(evidence_text_only_parts) if evidence_text_only_parts else "Tidak ada teks bukti."
    
    
    prompt = (
        f"Berdasarkan bukti berikut, jawab pertanyaan secara singkat dan faktual.\n\n"
        f"Pertanyaan: {question}\n\n"
        f"Bukti:\n{evidence_combined}\n\n"
        f"Jawaban:"
    )
    answer = llm.invoke(prompt)
    return answer, evidence_sections  # Return list of evidence sections


def FollowupCheck(question: str, answer: str, claim: str, qa_pairs: list) -> bool:
    """Returns True if a follow-up question is still needed."""
    prompt = get_followup_check_prompt(claim, qa_pairs + [(question, answer)])
    response = llm.invoke(prompt)
    return response.strip().lower() == "true"


def FollowupQuestion(claim: str, qa_pairs: list) -> str:
    """Generate the next follow-up question based on QA history."""
    prompt = get_followup_query_prompt(claim, qa_pairs)
    return llm.invoke(prompt)

def predict_veracity(
    claim: str, 
    corag_history: str, 
    claim_visual_context: str = "", 
    date_info: str = "", 
    row_id: str = "Unknown"
):
    """Evaluates the final CoRAG history to output a structured JSON label and explanation."""
    date_str = f"Klaim dibuat pada: {date_info}\n" if date_info else ""
    visual_str = f"{claim_visual_context}\n" if claim_visual_context else ""
    
    prompt = (
        f"Anda adalah seorang pemeriksa fakta profesional. Tugas Anda adalah memverifikasi klaim "
        f"berdasarkan hasil investigasi (Chain of RAG) berikut.\n\n"
        f"{date_str}"
        f"--- KLAIM ---\n"
        f"Teks: {claim}\n"
        f"{visual_str}\n"
        f"--- HASIL INVESTIGASI (CoRAG) ---\n"
        f"{corag_history}\n\n"
        f"--- INSTRUKSI ---\n"
        f"1. Jika investigasi mendukung klaim secara meyakinkan, gunakan label 'Supported'.\n"
        f"2. Jika investigasi membantah klaim atau membuktikan klaim salah, gunakan label 'Refuted'.\n"
        f"3. Jika tidak cukup informasi pasti, gunakan label 'Not Enough Information'.\n"
        f"4. Berikan penjelasan logis berdasarkan bukti pada hasil investigasi.\n"
    )
    
    # veracity_llm is assumed to be initialized to output structured JSON
    return veracity_llm.invoke(prompt, row_id=row_id)


def corag(
    claim: str,
    image_captions: str = "",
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
    Question = GenerateFirstQuestion(claim, year)
    QAPairs = []   # list of (question, answer) — used for prompt context
    steps = []     # full detail: {question, evidences, answer}
    counter = 0
    followUpNeeded = True

    while counter < no_of_steps and followUpNeeded:
        Answer, evidences = VectorQA(Question, top_k=top_k, evidence_lookup=evidence_lookup)

        QAPairs.append((Question, Answer))
        steps.append({"question": Question, "evidences": evidences, "answer": Answer})

        followUpNeeded = FollowupCheck(Question, Answer, claim, QAPairs)

        if followUpNeeded:
            Question = FollowupQuestion(claim, QAPairs)

        counter += 1

    return steps


def predict_veracity(claim_text: str, corag_steps: list, row_id: str = "Unknown"):
    """
    Formats the CoRAG Question-Answer history and calls the Veracity LLM.
    """
    # Format the QA pairs from the CoRAG steps
    evidence_pairs = ""
    for idx, step in enumerate(corag_steps, 1):
        evidence_pairs += f"Question {idx}: {step['question']}\n"
        evidence_pairs += f"Answer {idx}: {step['answer']}\n\n"
        
    # Generate the prompt using your external function
    prompt = get_veracity_prompt(claim=claim_text, evidence_pairs=evidence_pairs.strip())
    
    # Let the Veracity LLM handle the JSON enforcement
    return veracity_llm.invoke(prompt, row_id=row_id)

# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    INPUT_CSV  = "data/dev_set.csv"
    OUTPUT_CSV = "data/corag_results.csv"
    
    TOP_K = 1
    NO_OF_STEPS = 3
    LIMIT = 50  

    df = pd.read_csv(INPUT_CSV)
    # Create the dictionary to quickly find image paths for the evidence documents
    evidence_lookup = df.set_index("id")[["picture1_path", "picture2_path"]].to_dict("index")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    # Resume capability
    if os.path.exists(OUTPUT_CSV):
        done_ids = set(pd.read_csv(OUTPUT_CSV)["id"].tolist())
        print(f"[Resume] Found {len(done_ids)} already-processed rows. Skipping them.")
    else:
        done_ids = set()

    pending = df[~df["id"].isin(done_ids)]
    if LIMIT is not None:
        pending = pending.head(LIMIT)
    print(f"[Info] Processing {len(pending)} rows for CoRAG.")

    processed = 0

    for i, row in enumerate(tqdm(pending.itertuples(), total=len(pending), desc="CoRAG Processing")):
        # Get raw text claim
        text_claim = str(row.title) + " " + str(row.content)
        
        # Safely extract the 4-digit year for the CoRAG prompt
        date_val = str(getattr(row, "date", ""))
        year_val = date_val[:4] if len(date_val) >= 4 else "2024"

        # 1. IMAGE CAPTIONING FOR THE CLAIM
        claim_image_path = resolve_image_path(getattr(row, "picture1_path", None), "picture-1")
        claim_visual_section = ""
        
        if claim_image_path:
            caption = get_cached_claim_caption(claim_image_path, text_claim)
            if caption:
                claim_visual_section = f"\nDeskripsi Visual Gambar: {caption}"
        
        # Combine the text and visual description so the LLM has full context
        full_claim_context = text_claim + claim_visual_section

        try:
            # 2. RUN CoRAG PIPELINE
            steps = corag(
                claim=full_claim_context, 
                image_captions=claim_visual_section,
                top_k=TOP_K,
                year=year_val, 
                no_of_steps=NO_OF_STEPS,
                evidence_lookup=evidence_lookup
            )
            
            # 3. PREDICT VERACITY
            final_result = predict_veracity(
                claim_text=full_claim_context,
                corag_steps=steps,
                row_id=str(row.id)
            )
            
            # 4. SAVE TO CSV
            result_row = {
                "id":                  row.id,
                "date":                getattr(row, "date", None),
                "true_label":          getattr(row, "label", None),
                "text_claim":          text_claim,
                "claim_image_caption": claim_visual_section.strip(),
                "corag_steps":         json.dumps(steps, ensure_ascii=False), # Save all Q/A history for debugging
                "pred_label":          final_result.label,
                "explanation":         final_result.explanation,
            }
            
            pd.DataFrame([result_row]).to_csv(
                OUTPUT_CSV,
                mode="a",
                header=not os.path.exists(OUTPUT_CSV) or processed == 0 and len(done_ids) == 0,
                index=False,
            )
            processed += 1
            
        except FatalRateLimitError:
            print("Fatal rate limit reached. Safely exiting loop.")
            break
            
        except Exception as e:
            tqdm.write(f"[Error] Row {row.id} skipped: {type(e).__name__}: {e}")
            continue

    print(f"\nDone. Processed {processed} rows. Output: {OUTPUT_CSV}")
