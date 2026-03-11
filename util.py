import ast
import os
import time
import base64
import groq as groq_sdk
from langchain_groq import ChatGroq
import pandas as pd

def safe_parse(val):
    try:
        return ast.literal_eval(str(val)) if val else []
    except:
        return []

def get_evidences_from_dataframe(df):
    """
    Mengekstrak seluruh konten bukti dari dataframe dengan penanganan error
    dan pengecekan tipe data yang ketat di setiap baris.
    """
    if 'evidence' not in df.columns:
        print("Peringatan: Kolom 'evidence' tidak ditemukan dalam dataframe.")
        return []

    evidence_list = []

    for raw_data in df['evidence']:
        # Lewati jika data kosong/NaN
        if pd.isna(raw_data):
            continue

        # 3. Parsing data
        evidences = safe_parse(raw_data)

        # 4. Pastikan hasil parsing adalah list (iterable)
        if not isinstance(evidences, list):
            continue

        # 5. Ekstraksi dengan pengecekan instance per elemen
        for ev in evidences:
            if (isinstance(ev, dict) and
                'content' in ev and
                ev['content'] is not None and
                isinstance(ev['content'], str)):

                # Pastikan string tidak kosong setelah di-strip
                content = ev['content'].strip()
                if content:
                    evidence_list.append(content)

    return evidence_list

def get_evidences_from_row(row):
    """
    Mengambil list evidence content dari baris dataframe dengan pengecekan instance yang ketat.
    Didesain untuk bekerja dengan itertuples() NamedTuple.
    """
    raw_evidence = getattr(row, 'evidence', None)

    if raw_evidence is None:
        return []

    evidences = safe_parse(raw_evidence)

    if not isinstance(evidences, list):
        return []

    evidence_list = [
        str(ev['content']) for ev in evidences
        if isinstance(ev, dict)
        and 'content' in ev
        and ev['content'] is not None
    ]

    return evidence_list

def generate_image_captions_for_evidence(claim_image_path, evidence_image_path, optional_context=""):
    _llm = ChatGroq(
        # model="meta-llama/llama-4-maverick-17b-128e-instruct",
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        api_key=os.getenv("GROQ_API"),
        temperature=0.1,
    )

    # Load evidence image as base64
    with open(evidence_image_path, "rb") as f:
        evidence_image_data = base64.b64encode(f.read()).decode("utf-8")

    mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                ".gif": "image/gif", ".webp": "image/webp"}

    evidence_ext = os.path.splitext(evidence_image_path)[-1].lower()
    evidence_mime_type = mime_map.get(evidence_ext, "image/jpeg")

    # Load claim image as base64 (if provided)
    # claim_image_content = []
    # if claim_image_path and os.path.exists(claim_image_path):
    #     with open(claim_image_path, "rb") as f:
    #         claim_image_data = base64.b64encode(f.read()).decode("utf-8")
    #     claim_ext = os.path.splitext(claim_image_path)[-1].lower()
    #     claim_mime_type = mime_map.get(claim_ext, "image/jpeg")
    #     claim_image_content = [
    #         {"type": "text", "text": "Gambar Klaim:"},
    #         {"type": "image_url", "image_url": {"url": f"data:{claim_mime_type};base64,{claim_image_data}"}},
    #     ]

    # Pastikan context_instr sudah berisi klaim atau pertanyaan yang ingin diverifikasi
    context_instr = (
    f"Klaim teks: {optional_context}."
    if optional_context else
    "Klaim teks tidak diberikan, fokus hanya pada deskripsi visual bukti."
    )

    prompt_text = (
        "Tindak sebagai asisten pemeriksa fakta multimodal. "
        "Kamu akan melihat sebuah GAMBAR BUKTI (evidence image) dan diberikan konteks berupa teks klaim.\n\n"

        f"Konteks klaim: {context_instr}\n\n"

        "Tugasmu adalah mendeskripsikan isi visual dari gambar bukti secara objektif dan menyoroti elemen yang paling relevan "
        "dengan klaim yang diberikan.\n\n"

        "Tuliskan deskripsi singkat dalam 1–2 kalimat yang berfokus pada objek, orang, aktivitas, atau situasi yang terlihat "
        "dan bagaimana elemen tersebut berkaitan secara visual dengan konteks klaim.\n\n"

        "Instruksi ketat:\n"
        "- Langsung pada inti visual yang relevan.\n"
        "- Jangan memberikan penilaian benar atau salah.\n"
        "- Jangan membuat asumsi di luar yang terlihat pada gambar.\n"
    )

    messages = [
        {
            "role": "user",
            "content": [
                # *claim_image_content,
                {"type": "text", "text": "Gambar Bukti:"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{evidence_mime_type};base64,{evidence_image_data}"},
                },
                {
                    "type": "text",
                    "text": prompt_text,
                },
            ],
        }
    ]

    while True:
        try:
            response = _llm.invoke(messages)
            return response.content.strip()
        except groq_sdk.RateLimitError as e:
            retry_after = 60
            try:
                retry_after = int(float(e.response.headers.get("retry-after", 60)))
            except Exception:
                pass
            if retry_after > 300:
                print(f"[Rate limit] generate_image_captions_for_evidence — retry-after {retry_after}s exceeds 5 minutes. Stopping.")
                return ""
            print(f"[Rate limit] generate_image_captions_for_evidence — retry-after {retry_after}s. Sleeping...")
            time.sleep(retry_after + 1)

def generate_image_captions_for_claim(image_path, optional_context=""):
    _llm = ChatGroq(
        # model="meta-llama/llama-4-maverick-17b-128e-instruct",
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        api_key=os.getenv("GROQ_API"),
        temperature=0.1,
    )

    # Load image as base64
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    # Detect MIME type from extension
    ext = os.path.splitext(image_path)[-1].lower()
    mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                ".gif": "image/gif", ".webp": "image/webp"}
    mime_type = mime_map.get(ext, "image/jpeg")

    optional_instr = f"Berikut adalah klaim yang diberikan bersamaan dengan gambar: '{optional_context}'." if optional_context else ""
    prompt_text = (
        "Analisis gambar ini sebagai sebuah KLAIM yang perlu diverifikasi. "
        f"{optional_instr} \nDeskripsikan secara singkat (1-2 kalimat) apa yang gambar ini klaimkan atau representasikan. Jika ada sebuah judul, perhatikan judul saat membuat deskripsi. Tidak perlu mengulang judul\n\n"
        "Instruksi: Jangan memberikan penilaian benar/salah sekarang."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{image_data}"},
                },
                {
                    "type": "text",
                    "text": (prompt_text)
                },
            ],
        }
    ]

    while True:
        try:
            response = _llm.invoke(messages)
            return response.content.strip()
        except groq_sdk.RateLimitError as e:
            retry_after = 60
            try:
                retry_after = int(float(e.response.headers.get("retry-after", 60)))
            except Exception:
                pass
            if retry_after > 300:
                print(f"[Rate limit] generate_image_captions_for_claim — retry-after {retry_after}s exceeds 5 minutes. Stopping.")
                return ""
            print(f"[Rate limit] generate_image_captions_for_claim — retry-after {retry_after}s. Sleeping...")
            time.sleep(retry_after + 1)
