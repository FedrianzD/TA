def get_initial_prompt(text_claim, claim_image_caption, date_info=""):
    return f"""You are an expert fact-checker. Your task is to write a single, pointed question in Indonesian to investigate the core factual assertion.

    <claim>
    {text_claim}
    </claim>

    <visual_context>
    {claim_image_caption}
    </visual_context>

    <date_info>
    Claim was made before {date_info}
    </date_info>

    Instructions:
    1. The <claim> is your primary subject. Use the <visual_context> ONLY for physical context. Identify the core, real-world physical event being asserted. 

    2. META-CLAIMS & CLARIFICATIONS: 
        - If the claim is framed as a 'Klarifikasi' (Clarification), 'Bantahan' (Denial), or 'Pernyataan' (Statement), your question MUST search for the existence and content of that official statement.
        - DO NOT generate a question asking if the underlying event happened.

    3. Do not truncate, translate, or alter proper nouns, names, or compound nouns from the <claim>.

    4. DO NOT include any dates, months, years, or temporal words in your question.

    5. Do not use words like "klaim" (claim), "video", "foto", "sumber", or "bukti". Ask directly about the specific issue. Do not ask for sources, calculations, methodology, or video evidence.

    6. Keep the question under 20 words. Write it entirely in Indonesian.

    7. Write only the question — no preamble, explanation, or commentary.

    Question:"""

def get_followup_check_prompt(text_claim, claim_image_caption, answers_list):
    return f"""You are an expert fact-checker reviewing whether enough information has been gathered to evaluate a claim.

    <claim>
    {text_claim}
    </claim>

    <visual_context>
    {claim_image_caption}
    </visual_context>

    <qa_pairs>
    {answers_list}
    </qa_pairs>

    Based on the question-answer pairs above, do you have sufficient information to make a verdict on the claim?

    Respond in JSON with a single field:
    {{"needs_more_info": false}} if you have enough information and can make a verdict right now.
    {{"needs_more_info": true}} if you are missing details and need to ask more follow-up questions."""

def get_followup_query_prompt(text_claim, claim_image_caption, answers_list):
    return f"""You are an expert fact-checker. Your task is to write a single follow-up question in Indonesian to further investigate the claim below, based on what has already been asked.

    <claim>
    {text_claim}
    </claim>

    <visual_context>
    {claim_image_caption}
    </visual_context>

    <qa_pairs>
    {answers_list}
    </qa_pairs>

    Instructions:
    1. REVIEW THE HISTORY: Read the <qa_pairs> carefully to see what has already been asked and answered.
    2. STRICTLY FORBIDDEN (NO REPETITION): Do NOT ask the same question, or a rephrased version of any question, already listed in <qa_pairs>. 
    3. PIVOT: If previous questions failed to find evidence, you MUST pivot to investigate a different entity, location, person, or sub-detail mentioned in the claim or caption.
    4. The <claim> is your primary subject. Use the <visual_context> ONLY for physical context. Identify the core, real-world physical event being asserted.
    5. Do not truncate, translate, or alter proper nouns, names, or compound nouns from the <claim>.
    6. DO NOT include any dates, months, years, or temporal words in your question.
    7. Do not use words like "klaim" (claim), "video", "foto", "sumber", or "bukti". Ask directly about the specific issue. Do not ask for sources, calculations, methodology, or video evidence.
    8. Keep the question under 20 words. Write it entirely in Indonesian.
    9. Write only the question — no preamble, explanation, or commentary.

    Question:"""

def get_veracity_prompt_robust(text_claim, claim_image_caption, evidences, raw_evidences, date_info=""):
        # prompt = (
    #     "You are a professional fact-checker tasked with verifying a claim against provided evidence.\n\n"
    #     f"{date_info}"
    #     "--- TEXT CLAIM ---\n"
    #     f"{text_claim}\n\n"
    #     f"--- CLAIM IMAGE CAPTION ---\n"
    #     f"{claim_image_caption}\n\n"
    #     "--- EVIDENCE ---\n"
    #     f"{evidences}\n\n"
    #     "Think step by step:\n"
    #     "1. Carefully interpret the TEXT CLAIM. Ask: what is the CORE factual assertion being made?\n"
    #     "   - If the claim is NEGATIVE ('X is not Y'): verify whether the negation holds, not whether X is Y.\n"
    #     "   - If the claim is about a STATEMENT or CLARIFICATION: verify whether that statement/clarification was made.\n"
    #     "2. For NEGATIVE claims: if evidence confirms someone/something else holds the attribute, "
    #     "   this SUPPORTS the negative claim about the original subject.\n"
    #     "3. Cross-reference the CORE assertion against each piece of evidence. "
    #     "   Ignore peripheral details such as speaker identity, personal anecdotes, or viral framing.\n"
    #     "4. Focus only on whether the CORE factual assertion is supported or contradicted by evidence. "
    #     "   Do not consider tone, format, or intent of the claim.\n"
    #     "5. Use 'Not Enough Information' ONLY when evidence is completely absent or entirely unrelated. "
    #     "   If evidence partially addresses the claim, determine whether it supports OR contradicts it — "
    #     "   partial evidence that contradicts the claim should still be labeled 'Refuted'.\n"
    #     "6. Unverifiable source identity or speaker attribution does NOT make a claim NEI — "
    #     "   focus on whether the factual content itself is supported or refuted.\n"
    #     "7. Conclude with a verdict:\n"
    #     "   - 'Supported': Evidence clearly and directly confirms the core claim.\n"
    #     "   - 'Refuted': Evidence contradicts the claim, even partially.\n"
    #     "   - 'Not Enough Information': Evidence is completely absent or unrelated.\n\n"

    #     "Output a JSON object with exactly two keys:\n"
    #     "- 'label': one of 'Supported', 'Refuted', or 'Not Enough Information'\n"
    #     "- 'explanation': one concise sentence stating why, referencing the core claim\n"
    # )
    prompt = (
        "You are a professional fact-checker tasked with verifying a claim against provided evidence.\n\n"
        f"Claim was made before {date_info}\n\n"
        
        "<claim>\n"
        f"{text_claim}\n"
        "</claim>\n\n"
        
        "<visual_context>\n"
        f"{claim_image_caption}\n"
        "</visual_context>\n\n"
        
        "<evidences>\n"
        f"{evidences}\n"
        "</evidences>\n\n"
        
        "--- INSTRUCTIONS ---\n"
        "Think step by step using strict logical evaluation:\n"

        "1. RELEVANCE ASSESSMENT:\n"
        "Before evaluating truth, you must check if the provided evidence actually discusses the specific event, people, or image mentioned in the claim. \n"
        "- If the evidence is completely unrelated, off-topic, or simply fails to mention the core entities of the claim, you MUST immediately output 'Not Enough Information'.\n"
        "- Do NOT assume a claim is false just because the provided evidence fails to mention it. Absence of evidence is not evidence of falsehood.\n\n"

        "2. IDENTIFY THE CORE FACTUAL ASSERTION:\n"
        "The <claim> is your primary subject. Use the <visual_context> ONLY to better understand the physical context."

        "2. ISOLATE THE OBJECTIVE PREMISE:\n"
        "Separate the testable, factual actions in the claim from any evaluative labels, ideological framing, or emotional rhetoric. Only evaluate the testable premise. Do not hallucinate claims that are not there.\n\n"

        "3. NEGATIVE CLAIMS:\n"
        "If the claim is negative ('X is not Y'), verify whether the negation holds. Evidence that another entity holds the attribute can support the negative claim.\n\n"

        "4. CLARIFICATION:\n"
        "If the claim is framed as a 'Clarification' (Klarifikasi), 'Denial' (Bantahan), or 'Statement' regarding a specific topic/event:\n"
        "- Your task is ONLY to verify the existence of that clarification.\n"
        "   - If the evidence confirms that the clarification/denial/statement was made → Supported\n"
        "- DO NOT evaluate whether the underlying event actually happened."

        "5. PROPORTIONALITY & ATTRIBUTION:\n"
        "Verify that the magnitude (scale), scope (coverage), and actor (who performed the action) match the claim.\n"
        "- If the evidence contradicts the claimed scope, magnitude, or actor → Refuted\n"
        "- If the evidence is real but MISAPPLIED (e.g., an isolated incident used to assert or imply a systemic, widespread, or regime-level claim) → Refuted\n"
        "- If the evidence is aligned but too limited in scale or scope to justify the claim, without clear misleading inference → Not Enough Information\n\n"

        "6. IGNORE PERIPHERALS:\n"
        "Ignore virality, engagement metrics, or unverifiable source identity. Focus only on factual alignment.\n\n"

        "7. Conclude with a verdict:\n"
        "   - 'Supported': Evidence clearly and directly confirms the core claim.\n"
        "   - 'Refuted': Evidence contradicts the claim, even partially.\n"
        "   - 'Not Enough Information': Evidence is completely absent or unrelated.\n\n"

        "Output a JSON object with exactly two keys:\n"
        "- 'label': one of 'Supported', 'Refuted', or 'Not Enough Information'\n"
        "- 'explanation': one concise sentence in Indonesian explaining the reasoning, explicitly stating whether the issue is contradiction, context mismatch, or misleading generalization.\n"
    )
    return prompt