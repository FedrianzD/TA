import os
import json
import time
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

# --- Structured output schema ---
class VerificationResult(BaseModel):
    label: Literal["Supported", "Refuted", "Failed"]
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

def naive_rag(text_claim: str, image_caption: str, date: str, claim_image_path: str = None, evidence_lookup: dict = None, top_k: int = 5) -> dict:
    """
    Retrieve top-k evidence chunks for the claim, then ask the LLM to
    verify the claim. Returns structured label + explanation.

    Returns:
        {
            "text_claim":       str,
            "image_caption": str,
            "evidences":   list[str],
            "label":       "Supported" | "Refuted",
            "explanation": str,
        }
    """
    unified_claim = f"""
    Claim text:
    {text_claim}

    Claim image:
    {image_caption}
    """.strip()

    # TODO: bisa pake text_claim doang sebagai query, atau gabungan text_claim + image_caption, atau bahkan bisa buat query terpisah untuk text dan image lalu gabung hasilnya
    query = f"""
    Instruct: Retrieve evidence helpful to verify the claim.

    Query:
    {text_claim}
    """
    docs = vector_store.similarity_search(query, k=top_k)

    # Group docs by original_id to pair text chunks with image captions
    docs_by_id = {}
    for doc in docs:
        eid = doc.metadata.get("original_id")
        if eid not in docs_by_id:
            docs_by_id[eid] = []
        docs_by_id[eid].append(doc.page_content)

    evidence_ids = set(docs_by_id.keys())

    evidence_image_captions = []
    evidence_sections = []
    evidence_text_only_parts = [] 
    
    # Counter untuk penomoran Bukti (dokumen/ID)
    evidence_counter = 1 
    
    for eid, chunks in docs_by_id.items():
        section_parts = []
        # Header untuk memisahkan antar ID bukti
        section_parts.append(f"=== BUKTI {evidence_counter} ===")
        text_only_section = [f"=== TEKS BUKTI {evidence_counter} (ID: {eid}) ==="]
        
        if evidence_lookup:
            pics = evidence_lookup.get(eid, {})
            pic_path = resolve_image_path(pics.get("picture2_path"), "picture-2")
            
            if pic_path:
                # Menghasilkan caption 
                # TODO: masih pake text_claim belum unified_claim
                caption = generate_image_captions_for_evidence(evidence_image_path=pic_path, optional_context=text_claim)
                
                if caption:
                    # Menambahkan label "Gambar Bukti X" agar sinkron dengan nomor Bukti
                    formatted_caption = f"Deskripsi Visual Gambar Bukti {evidence_counter}: {caption}"
                    evidence_image_captions.append(formatted_caption)
                    section_parts.append(formatted_caption)
        
        # Tambahkan label untuk potongan teks
        section_parts.append(f"Potongan Teks Bukti {evidence_counter}:")
        for j, chunk in enumerate(chunks, 1):
            # Penomoran teks menjadi 1.1, 1.2, dst agar lebih spesifik
            section_parts.append(f"[{evidence_counter}.{j}] {chunk}")
            text_only_section.append(f"[{evidence_counter}.{j}] {chunk}")
            
        evidence_sections.append("\n".join(section_parts))
        evidence_text_only_parts.append("\n".join(text_only_section))
        evidence_counter += 1

    # Gabungkan semua section dengan separator yang jelas
    evidence_combined = "\n\n".join(evidence_sections)
    evidence_image_info = "\n".join(evidence_image_captions) if evidence_image_captions else "Tidak ada gambar bukti."
    evidence_text_formatted = "\n\n---\n\n".join(evidence_text_only_parts) if evidence_text_only_parts else "Tidak ada teks bukti."

    date_info = f"Tanggal klaim: {date}\n" if date else ""
    prompt = (
        f"Anda adalah seorang pemeriksa fakta profesional. Tugas Anda adalah memverifikasi klaim dengan membandingkan input klaim terhadap bukti yang tersedia.\n\n"
        f"{date_info}"
        f"--- DATA KLAIM ---\n"
        f"Teks Klaim: {text_claim}\n"
        f"Deskripsi Visual Klaim: {image_caption}\n\n"
        f"--- DATA BUKTI ---\n"
        f"{evidence_combined}\n\n"
        "--- INSTRUKSI ---\n"
        "1. Jika teks klaim dan deskripsi visual klaim tidak relevan, gunakan label 'Refuted'.\n"
        "2. Jika bukti mendukung klaim, gunakan label 'Supported'. Jika bukti menolak klaim, gunakan label 'Refuted'.\n"
        "3. Berikan penjelasan (explanation) yang logis berdasarkan poin-poin bukti yang disediakan.\n"
        "4. Respond ONLY with a JSON object with keys 'label' (one of: Supported, Refuted) and 'explanation'."
    )
    result: VerificationResult = llm.invoke(prompt)
    return {
        "text_claim":       text_claim,
        "image_caption":   image_caption,
        "evidence_image_info": evidence_image_info,
        "evidences":   docs_by_id,
        "evidences_formatted": evidence_text_formatted,
        "evidence_ids": evidence_ids,
        "evidence_combined": evidence_combined,
        "label":       result.label,
        "explanation": result.explanation,
    }


# ---------------------------------------------------------------------------
# Run over dataset
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    INPUT_CSV  = "data/423-both-exist.csv"
    OUTPUT_CSV = "data/423-naive-rag-results-gpt-oss-120b-8.csv"
    TOP_K = 5
    LIMIT = 50  # max new rows to process per run (set to None for no limit)

    df = pd.read_csv(INPUT_CSV)

    # Build lookup: id → {picture1_path, picture2_path}
    evidence_lookup = df.set_index("id")[["picture1_path", "picture2_path"]].to_dict("index")

    # --- Resume: load already-processed IDs ---
    if os.path.exists(OUTPUT_CSV):
        done_ids = set(pd.read_csv(OUTPUT_CSV)["id"].tolist())
        print(f"[Resume] Found {len(done_ids)} already-processed rows. Skipping them.")
    else:
        done_ids = set()

    pending = df[~df["id"].isin(done_ids)]
    if LIMIT is not None:
        pending = pending.head(LIMIT)
    print(f"[Info] Processing {len(pending)} rows this run.")

    processed = 0
    for i, row in enumerate(tqdm(pending.itertuples(), total=len(pending), desc="Naive RAG")):
        claim = str(row.title) + str(row.content)
        date = str(row.date)
        image_caption_path = resolve_image_path(row.picture1_path, "picture-1")
        image_caption = generate_image_captions_for_claim(image_caption_path, claim) if image_caption_path else ""

        while True:
            try:
                out = naive_rag(claim, image_caption, date, claim_image_path=image_caption_path, evidence_lookup=evidence_lookup, top_k=TOP_K)
                result_row = {
                    "id":          row.id,
                    "date":        getattr(row, "date", None),
                    "true_label":  getattr(row, "label", None),
                    "text_claim":  out["text_claim"],
                    "image_caption": out["image_caption"],
                    "evidence_image_info": out["evidence_image_info"],
                    "evidences":   json.dumps(out["evidences"], ensure_ascii=False),
                    "evidence_text_only": out["evidences_formatted"],
                    "evidence_ids": json.dumps(list(out["evidence_ids"]), ensure_ascii=False),
                    "evidence_combined": out["evidence_combined"],
                    "pred_label":  out["label"],
                    "explanation": out["explanation"],
                }
                # Append single row to CSV (create with header only on first write)
                pd.DataFrame([result_row]).to_csv(
                    OUTPUT_CSV,
                    mode="a",
                    header=not os.path.exists(OUTPUT_CSV) or processed == 0 and len(done_ids) == 0,
                    index=False,
                )
                processed += 1
                break  # success, move to next row
            except groq_sdk.RateLimitError as e:
                retry_after = 60
                try:
                    retry_after = int(float(e.response.headers.get("retry-after", 60)))
                except Exception:
                    pass
                if retry_after > 300:
                    tqdm.write(f"[Rate limit] Row {i} — retry-after {retry_after}s exceeds 5 minutes. Stopping.")
                    break
                tqdm.write(f"[Rate limit] Row {i} — retry-after {retry_after}s. Sleeping...")
                time.sleep(retry_after + 1)
                # retry same row
            except Exception as e:
                err_str = str(e)
                # Cek apakah ada data di dalam failed_generation (Recovery Mode)
                if "failed_generation" in err_str:
                    import re
                    tqdm.write(f"[JSON Recovery] Row {i} - Mencoba ekstrak dari error...")
                    # Try getting the attribute directly (LangChain OutputParserException)
                    raw_gen = getattr(e, "failed_generation", None)
                    if raw_gen is None:
                        # Fallback: extract from string representation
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
                                "id":                 row.id,
                                "date":               getattr(row, "date", None),
                                "true_label":         getattr(row, "label", None),
                                "text_claim":         claim,
                                "image_caption":      image_caption,
                                "evidence_image_info": "",
                                "evidences":          "",
                                "evidence_text_only": "",
                                "evidence_ids":       "",
                                "evidence_combined":  "",
                                "pred_label":         label,
                                "explanation":        explanation,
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
                # Unhandled exception — log and skip this row so tqdm can advance
                tqdm.write(f"[Error] Row {i} (id={row.id}) skipped: {type(e).__name__}: {e}")
                break

    print(f"\nDone. Processed {processed} new rows this run. Output: {OUTPUT_CSV}")
