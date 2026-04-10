import ast
import os
import base64
import pandas as pd
from robust_llm_handler import RobustVisionHandler



vision_handler = RobustVisionHandler()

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
        if pd.isna(raw_data):
            continue

        evidences = safe_parse(raw_data)

        if not isinstance(evidences, list):
            continue

        for ev in evidences:
            if (isinstance(ev, dict) and
                'content' in ev and
                ev['content'] is not None and
                isinstance(ev['content'], str)):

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


async def generate_image_captions_for_evidence_async(evidence_image_path, optional_context=""):
    # Load evidence image as base64
    with open(evidence_image_path, "rb") as f:
        evidence_image_data = base64.b64encode(f.read()).decode("utf-8")

    mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                ".gif": "image/gif", ".webp": "image/webp"}

    evidence_ext = os.path.splitext(evidence_image_path)[-1].lower()
    evidence_mime_type = mime_map.get(evidence_ext, "image/jpeg")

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
        "dan bagaimana elemen tersebut berkaitan secara visual dengan konteks klaim. Perhatikan jika ada tulisan hoax\n\n"
        "Instruksi ketat:\n"
        "- Langsung pada inti visual yang relevan.\n"
        "- Jangan memberikan penilaian benar atau salah.\n"
        "- Jangan membuat asumsi di luar yang terlihat pada gambar.\n"
    )

    messages = [
        {
            "role": "user",
            "content": [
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

    # Cleanly invoke the vision handler
    return await vision_handler.ainvoke(messages)


async def generate_image_captions_for_claim_async(image_path, optional_context=""):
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

    # Cleanly invoke the vision handler
    return await vision_handler.ainvoke(messages)


def resolve_image_path(path_val, pic_dir):
    """Parse a stringified list picture path and resolve to the actual file."""
    # Definisikan Base Path Absolut sesuai struktur folder Abang
    BASE_IMAGE_DIR = "/home/fdharma/TA/data/images"
    
    parsed = safe_parse(path_val)
    filenames = parsed if isinstance(parsed, list) else ([str(path_val)] if path_val else [])
    
    for fname in filenames:
        fname = str(fname).strip()
        if not fname:
            continue
            
        # Susun path lengkap: /home/fdharma/TA/data/images/picture-1/filename.jpg
        full = os.path.join(BASE_IMAGE_DIR, pic_dir, fname)
        
        if os.path.exists(full):
            # Debug: Lepas komen di bawah ini kalau mau liat path yang berhasil
            # print(f"✅ Found: {full}")
            return full
        else:
            # Debug: Supaya Abang tau persis path mana yang bikin gagal
            print(f"⚠️ File NOT Found at: {full}")
            
    return None

# --- Configuration Matrix based on User Screenshot ---
def get_scenario_config(scenario: int) -> dict:
    """Returns the config for Claim Cap, Retrieval, and Evidence Cap Context."""
    config = {
        "use_claim_cap": False,
        "retrieval_mode": "text_only",  # 'text_only' or 'multimodal'
        "ev_cap_context": "off"         # 'off', 'text_only', or 'rich'
    }
    
    if scenario == 8:
        pass # Pure text baseline (Defaults apply)
    elif scenario == 5:
        config["use_claim_cap"] = True
    elif scenario == 6:
        config["ev_cap_context"] = "text_only"
    elif scenario == 1:
        config["use_claim_cap"] = True
        config["ev_cap_context"] = "text_only"
    elif scenario == 3:
        config["use_claim_cap"] = True
        config["ev_cap_context"] = "rich"
    elif scenario == 9:
        config["use_claim_cap"] = True
        config["retrieval_mode"] = "multimodal"
        config["ev_cap_context"] = "text_only"
    elif scenario == 11:
        config["use_claim_cap"] = True
        config["retrieval_mode"] = "multimodal"
        config["ev_cap_context"] = "rich"
    elif scenario == 14:
        config["use_claim_cap"] = True
        config["retrieval_mode"] = "parallel"
        config["ev_cap_context"] = "rich"
    elif scenario == 15:
        config["use_claim_cap"] = True
        config["retrieval_mode"] = "parallel"
        config["ev_cap_context"] = "text_only"
    else:
        raise ValueError(f"Scenario {scenario} is not defined in the matrix.")
        
    return config