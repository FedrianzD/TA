import ast
import json
import os
import base64
import pandas as pd
from collections import Counter
from llm_factory import RobustVisionHandler



vision_handler = RobustVisionHandler()
df_dev = pd.read_csv('data/dev_set.csv')
df_test = pd.read_csv('data/test_set.csv')
df_combined = pd.concat([df_dev, df_test], ignore_index=True)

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
        f"Investigation Context: \"{optional_context}\"\n"
        "Use this context to identify which parts of this image are most relevant to the claim being verified."
    ) if optional_context else ""

    prompt_text = (
        "You are an image captioning system for an automated fact-checking pipeline. "
        "Your task is to describe this 'Evidence Image' to provide factual grounding for a downstream system.\n\n"
        f"{context_instr}\n"
        "Create a concise 2-3 sentence description in Bahasa Indonesia covering:\n"
        "1. Identify the medium e.g., news article, official document, social media post and the specific source/platform.\n"
        "2. Highlight specific dates, names, locations, or numrical data points that serve as evidence.\n"
        "3. Important visible text (titles, quotes, numbers, dates — quote them verbatim).\n\n"
        "**Strict Guidelines:**\n"
        "- Write the description in Bahasa Indonesia.\n"
        "- Use neutral and factual language.\n"
        "- Do not conclude whether the content is true or false.\n"
        "- Do not mention the Investigation Context in the output. The description must be based purely on the image, using the context only to focus on relevant details.\n"
        "- Do not translate the text found within the image; quote it verbatim."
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

    context_instr = (
        f"Investigation Context: \"{optional_context}\"\n"
        "Use this context to focus on the elements that represent the core claim."
    ) if optional_context else ""

    prompt_text = (
        "You are an image captioning system for an automated fact-checking pipeline. "
        "Your task is to describe this 'Claim Image' (the image making an assertion) "
        "so a downstream system can understand the message being presented.\n\n"
        f"{context_instr}\n"
        "Create a concise 2-3 sentence description in Bahasa Indonesia covering:\n"
        "1. Who or what is the main focus, and what narrative or claim is being presented?\n"
        "2. Describe any provocative text overlays or emotional framing.\n"
        "3. Quote the main headline, caption, or relevant text in the image exactly as written.\n\n"
        "**Strict Guidelines:**\n"
        "- Write the description in Bahasa Indonesia.\n"
        "- Remain objective. Describe the claim being made without judging its validity.\n"
        "- Do not mention the Investigation Context in the output. The description must be based purely on the image, using the context only to focus on relevant details.\n"
        "- Do not translate the text found within the image; quote it verbatim."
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
        "retrieval_mode": "text_only",  # 'text_only', 'multimodal', or 'parallel'
        "ev_cap_context": "off"         # 'off' or 'text_only'
    }
    
    if scenario == 1:
        # Pure text baseline
        pass 
    elif scenario == 2:
        # Use claim caption and no evidence caption
        config["use_claim_cap"] = True
        config["ev_cap_context"] = "off"
    elif scenario == 3:
        # Use evidence caption and no claim caption
        config["use_claim_cap"] = False
        config["ev_cap_context"] = "text_only"
    elif scenario == 4:
        # Multimodal retrieval and ev cap context text only
        config["use_claim_cap"] = True
        config["retrieval_mode"] = "multimodal"
        config["ev_cap_context"] = "text_only"
    elif scenario == 5:
        # Paralel and ev cap context text only
        config["use_claim_cap"] = True
        config["retrieval_mode"] = "parallel"
        config["ev_cap_context"] = "text_only"
    else:
        raise ValueError(f"Scenario {scenario} is not defined in the matrix.")
        
    return config

def get_majority_stance(stances: list[str]) -> str:
    """Calculates the majority stance from a list of turn-by-turn stance labels with defensive tie-breaking logic."""
    if not stances:
        return "Neutral"
        
    counts = Counter(stances)
    most_common = counts.most_common()
    
    # Check if there is a tie for the highest frequency
    highest_count = most_common[0][1]
    top_labels = [label for label, count in most_common if count == highest_count]
    
    # --- FACT-CHECKING TIE-BREAKING RULE ---
    if len(top_labels) > 1:
        # Rule A: If conflicting turns contain a Refuted signal, default to Refuted (safer for fact-checking)
        if "Refuted" in top_labels:
            return "Refuted"
        # Rule B: If Supported ties with Neutral, pick Supported (signal wins over noise)
        if "Supported" in top_labels:
            return "Supported"
        return "Neutral"
        
    return top_labels[0]