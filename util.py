import ast
import json
import math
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

import math

def extract_label_distribution(logprobs: list, valid_labels: list) -> dict:
    """Scans the logprobs stream to find the decision junction for a classification

    task and extracts the relative probability distribution across ALL expected valid labels.
    """
    def normalize(text: str) -> str:
        return "".join(c for c in text.lower() if c.isalnum())

    normalized_targets = {normalize(label): label for label in valid_labels}
    distribution = {label: 0.0 for label in valid_labels}

    for i, entry in enumerate(logprobs):
        clean_token = normalize(entry.token)
        if not clean_token:
            continue

        matched_label = None
        for norm_target in normalized_targets:
            if not norm_target.startswith(clean_token):
                continue
            if clean_token == norm_target:
                matched_label = normalized_targets[norm_target]
                break
                
            # Lookahead window for multi-token targets
            accumulated = clean_token
            for j in range(i + 1, min(i + 6, len(logprobs))):
                accumulated += normalize(logprobs[j].token)
                if accumulated == norm_target:
                    matched_label = normalized_targets[norm_target]
                    break
                if len(accumulated) > len(norm_target):
                    break
            if matched_label:
                break

        if not matched_label:
            continue

        # --- SAFE INITIALIZATION ---
        # Seed the distribution with the actual chosen token's mass. 
        # This acts as an absolute fail-safe if top_logprobs returns empty.
        distribution[matched_label] = math.exp(entry.logprob)

        if not (hasattr(entry, "top_logprobs") and entry.top_logprobs):
            # Normalize the single seeded token to 1.0 and return safely
            total = sum(distribution.values())
            return {k: v / total for k, v in distribution.items()} if total > 0 else distribution

        for alt in entry.top_logprobs:
            alt_clean = normalize(alt.token)
            if not alt_clean:
                continue

            best_label  = None
            best_length = 0
            for norm_target, original_label in normalized_targets.items():
                if norm_target.startswith(alt_clean) and len(alt_clean) > best_length:
                    best_label  = original_label
                    best_length = len(alt_clean)

            if best_label:
                if best_label == matched_label:
                    # Use max() for the winner to prevent double-counting 
                    # between the fail-safe seed and its mirror inside entry.top_logprobs
                    distribution[best_label] = max(distribution[best_label], math.exp(alt.logprob))
                else:
                    # Accumulate runner-up variants cleanly using +=
                    distribution[best_label] += math.exp(alt.logprob)

        # Relative normalization to scale all discovered classes to a perfect 1.0 distribution
        total = sum(distribution.values())
        if total > 0:
            distribution = {k: v / total for k, v in distribution.items()}

        return distribution

    return distribution


async def generate_image_captions_for_evidence_async(evidence_image_path, optional_context=""):
    # Load evidence image as base64
    with open(evidence_image_path, "rb") as f:
        evidence_image_data = base64.b64encode(f.read()).decode("utf-8")

    mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                ".gif": "image/gif", ".webp": "image/webp"}

    evidence_ext = os.path.splitext(evidence_image_path)[-1].lower()
    evidence_mime_type = mime_map.get(evidence_ext, "image/jpeg")

    prompt_text = (
        "You are an image captioning system for an automated fact-checking pipeline. "
        "Your task is to describe this 'Evidence Image' to provide factual grounding for a downstream system.\n\n"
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
    if optional_context and str(optional_context).strip().lower() != "nan":
        clean_context = str(optional_context).strip()
        prompt_text += (
            f"Investigation Context: \"{clean_context}\"\n"
            "Use this context to identify which parts of this image are most relevant to the claim being verified."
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


    prompt_text = (
        "You are an image captioning system for an automated fact-checking pipeline. "
        "Your task is to describe this 'Claim Image' (the image making an assertion) "
        "so a downstream system can understand the message being presented.\n\n"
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
    if optional_context and str(optional_context).strip().lower() != "nan":
        clean_context = str(optional_context).strip()
        prompt_text += (
            f"\n\nInvestigation Context: \"{clean_context}\"\n"
            "Use this context to focus on the elements that represent the core claim."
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
    """
    Calculates the consensus stance across a multi-turn fact-checking lifecycle.
    
    Operational Rules:
      1. Active signals (Supported, Refuted) ALWAYS override Neutral background noise, 
         regardless of raw frequency counts.
      2. If both active signals are present, they fight head-to-head based strictly on volume.
      3. If there is a perfect volume deadlock between them, it defaults securely to "Refuted".
    """
    if not stances:
        return "Neutral"
        
    # Standardize string tokens and clean loose whitespace strings
    clean_stances = [str(s).strip() for s in stances]
    
    # 1. NOISE FILTER: Completely strip out uninformative Neutral padding
    active_signals = [s for s in clean_stances if s in ["Supported", "Refuted"]]
    
    # 2. BASELINE FALLBACK: If the lifecycle returned nothing but Neutral noise, output Neutral
    if not active_signals:
        return "Neutral"
        
    # 3. ABSOLUTE DOMINANCE: If only one active signal type exists, it wins instantly 
    # (e.g., 4 Neutrals + 1 Supported -> Supported wins)
    has_supported = "Supported" in active_signals
    has_refuted = "Refuted" in active_signals
    
    if has_supported and not has_refuted:
        return "Supported"
    if has_refuted and not has_supported:
        return "Refuted"
        
    # 4. ACTIVE HEAD-TO-HEAD: Both signals are present; count ONLY their relative volume
    counts = Counter(active_signals)
    sup_count = counts["Supported"]
    ref_count = counts["Refuted"]
    
    # If Refuted has higher volume, OR if there is a perfect volume tie (e.g., 1 vs 1),
    # the tie-breaker rule securely defaults to "Refuted".
    if ref_count >= sup_count:
        return "Refuted"
    else:
        return "Supported"