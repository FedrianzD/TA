import ast
import json
import os
import base64
import pandas as pd
from llm_factory import RobustVisionHandler



vision_handler = RobustVisionHandler()
df_dev = pd.read_csv('data/dev_set.csv')
df_test = pd.read_csv('data/test_set.csv')
df_combined = pd.concat([df_dev, df_test], ignore_index=True)
EVIDENCE_LOOKUP = df_combined.set_index("id")[["picture1_path", "picture2_path"]].to_dict("index")

def safe_parse(val):
    try:
        return ast.literal_eval(str(val)) if val else []
    except:
        return []

def save_row_artifacts(output_dir: str, row_id: str, result_row: dict):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, f"{row_id}.json"), "w", encoding="utf-8") as f:
        json.dump(result_row, f, ensure_ascii=False, indent=4)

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
    f"Berikut adalah konteks dari tahap sebelumnya:\n{optional_context}\n\n"
    "Gunakan konteks ini untuk menentukan detail apa dari screenshot ini yang paling relevan."
    ) if optional_context else ""

    prompt_text = (
        "Kamu adalah sistem deskripsi gambar untuk pipeline fact-checking otomatis. "
        "Gambar ini adalah sebuah screenshot yang diambil dari dokumen referensi hasil retrieval "
        "dan akan digunakan sebagai bukti oleh sistem lain yang tidak dapat melihat gambar.\n\n"
        f"{context_instr}\n"
        "Buat deskripsi dalam 2-3 kalimat dalam Bahasa Indonesia yang mencakup:\n"
        "1. Sumber atau platform screenshot (artikel berita, media sosial, website, dokumen, dll) jika teridentifikasi\n"
        "2. Informasi, pernyataan, atau data utama yang ditampilkan\n"
        "3. Teks penting yang terlihat (judul, kutipan, angka, tanggal — kutip secara verbatim)\n\n"
        "Gunakan bahasa netral dan faktual. "
        "Jangan menyimpulkan kebenaran atau kepalsuan konten."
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

    optional_instr = (
    f"Konteks yang diberikan pengguna bersama gambar ini: \"{optional_context}\"\n"
    "Gunakan konteks ini untuk menentukan detail apa yang paling relevan untuk dideskripsikan."
    ) if optional_context else ""

    prompt_text = (
        "Kamu adalah sistem deskripsi gambar untuk pipeline fact-checking otomatis. "
        "Tugasmu adalah mendeskripsikan gambar ini secara objektif dan faktual "
        "sehingga sistem lain yang tidak dapat melihat gambar tetap dapat memahami isinya.\n\n"
        "Buat deskripsi dalam 2-3 kalimat dalam Bahasa Indonesia yang mencakup:\n"
        "1. Siapa atau apa yang ada dalam gambar (orang, objek, lokasi, kondisi)\n"
        "2. Apa yang sedang terjadi atau ditampilkan\n"
        "3. Teks, judul, caption, atau tulisan yang terlihat dalam gambar (jika ada, kutip secara verbatim)\n\n"
        f"{optional_instr}\n\n"
        "Gunakan bahasa netral dan deskriptif. "
        "Jangan menyimpulkan kebenaran atau kepalsuan konten."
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