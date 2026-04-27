def get_initial_prompt(text_claim, claim_image_caption, date_info=""):
    return f"""You are an expert fact-checker. Your task is to write a single, pointed question in Indonesian to investigate the core factual assertion.

    <claim>{text_claim}</claim>
    <image_caption>{claim_image_caption}</image_caption>
    <date_info>{date_info}</date_info>

    Instructions:
    1. FOCUS ON THE CLAIM: The <claim> is your primary subject. Use the <image_caption> ONLY to understand the physical context (e.g., location, objects, people). 
    2. Identify the core real-world physical event or location being asserted.
    3. Write a question to verify this specific core fact. Keep the question under 20 words.
    4. Do not ask for sources, calculations, methodology, or video evidence.
    5. Do not use the word "klaim" (claim). Instead, reference the specific issue directly.
    6. Write the question in Indonesian.
    7. Write only the question — no preamble, explanation, or commentary.

    Question:"""

def get_followup_check_prompt(text_claim, claim_image_caption, answers_list):
    return f"""You are an expert fact-checker reviewing whether enough information has been gathered to evaluate a claim.

    <claim>{text_claim}</claim>
    <image_caption>{claim_image_caption}</image_caption>
    <qa_pairs>{answers_list}</qa_pairs>

    Based on the question-answer pairs above, do you have sufficient information to make a verdict on the claim?

    Respond in JSON with a single field:
    {{"needs_more_info": false}} if you have enough information and can make a verdict right now.
    {{"needs_more_info": true}} if you are missing details and need to ask more follow-up questions."""

def get_followup_query_prompt(text_claim, claim_image_caption, answers_list):
    return f"""You are an expert fact-checker. Your task is to write a single follow-up question in Indonesian to further investigate the claim below, based on what has already been asked.

    <claim>{text_claim}</claim>
    <image_caption>{claim_image_caption}</image_caption>
    <qa_pairs>{answers_list}</qa_pairs>

    Instructions:
    1. REVIEW THE HISTORY: Read the <qa_pairs> carefully to see what has already been asked and answered.
    2. STRICTLY FORBIDDEN (NO REPETITION): Do NOT ask the same question, or a rephrased version of any question, already listed in <qa_pairs>. 
    3. PIVOT: If previous questions failed to find evidence, you MUST pivot to investigate a different entity, location, person, or sub-detail mentioned in the claim or caption.
    4. FOCUS ON REAL WORLD: The <claim> is your primary subject. Use the <image_caption> ONLY for context.
    5. Keep the question under 20 words.
    6. Do not ask for sources, calculations, methodology, or video evidence.
    7. Do not use the words "klaim" or "pernyataan". Reference the specific issue directly.
    8. Write the question in Indonesian.
    9. Write only the question — no preamble, explanation, or commentary.

    Question:"""

def get_veracity_prompt_robust(text_claim, claim_image_caption, evidences, raw_evidences, date_info=""):
    prompt = (
        "You are a professional fact-checker tasked with verifying a claim against provided evidence.\n\n"
        f"{date_info}"
        "--- TEXT CLAIM ---\n"
        f"{text_claim}\n\n"
        f"--- CLAIM IMAGE CAPTION ---\n"
        f"{claim_image_caption}\n\n"
        "--- EVIDENCE ---\n"
        f"{evidences}\n\n"
        "--- INSTRUCTIONS ---\n"
        "Think step by step using strict logical evaluation:\n"

        "1. ISOLATE THE OBJECTIVE PREMISE:\n"
        "Separate the testable, factual actions in the claim from any evaluative labels, ideological framing, or emotional rhetoric. Only evaluate the testable premise.\n\n"

        "2. NEGATIVE CLAIMS:\n"
        "If the claim is negative ('X is not Y'), verify whether the negation holds. Evidence that another entity holds the attribute can support the negative claim.\n\n"

        "3. CONTEXTUAL INTEGRITY:\n"
        "Verify that the evidence supports the specific narrative context (time, place, causality, category). If the event occurred but in a fundamentally different context than claimed, label 'Refuted'.\n\n"

        "4. PROPORTIONALITY & ATTRIBUTION:\n"
        "Verify that the magnitude (scale), scope (coverage), and actor (who performed the action) match the claim.\n"
        "- If the evidence contradicts the claimed scope, magnitude, or actor → Refuted\n"
        "- If the evidence is real but MISAPPLIED (e.g., an isolated incident used to assert or imply a systemic, widespread, or regime-level claim) → Refuted\n"
        "- If the evidence is aligned but too limited in scale or scope to justify the claim, without clear misleading inference → Not Enough Information\n\n"

        "5. FOUNDATIONAL COLLAPSE:\n"
        "If the claim depends on a specific factual premise, evaluate only that premise. If it is false or misapplied, the entire claim is 'Refuted'.\n\n"

        "6. IGNORE PERIPHERALS:\n"
        "Ignore virality, engagement metrics, or unverifiable source identity. Focus only on factual alignment.\n\n"

        "7. VERDICT DEFINITIONS:\n"
        "- Supported: Evidence clearly and directly confirms the core objective premise, including its context, scope, and attribution.\n"
        "- Refuted: The claim is false, misleading, or based on misapplied evidence (including incorrect context, attribution, or unjustified generalization).\n"
        "- Not Enough Information: Evidence is absent, unrelated, or insufficient in scope/magnitude to support the claim.\n\n"

        "Output a JSON object with exactly two keys:\n"
        "- 'label': one of 'Supported', 'Refuted', or 'Not Enough Information'\n"
        "- 'explanation': one concise sentence in Indonesian explaining the reasoning, explicitly stating whether the issue is contradiction, context mismatch, or misleading generalization.\n"
    )
    return prompt