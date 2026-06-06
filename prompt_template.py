def get_initial_prompt(text_claim, claim_image_caption, date_info=""):
    return f"""You are an expert fact-checker. Your task is to write a single, pointed question in Indonesian to investigate the core factual assertion.
    Instructions:
    1. The <claim> is your primary subject. Use the <visual_context> ONLY for additional context. Identify the core event being asserted. 

    2. META-CLAIMS & CLARIFICATIONS: 
        - If the claim is framed as a 'Klarifikasi' (Clarification), 'Bantahan' (Denial), or 'Pernyataan' (Statement), your question MUST search for the existence and content of that official statement.
        - DO NOT generate a question asking if the underlying event happened.

    3. Do not truncate, translate, or alter proper nouns, names, or compound nouns from the <claim>.

    4. DO NOT include any dates, months, years, or temporal words in your question.

    5. Do not use words like "klaim" (claim), "video", "foto", "sumber", or "bukti". Ask directly about the specific issue. Do not ask for sources, calculations, methodology, or video evidence.

    6. Keep the question under 20 words. Write it entirely in Indonesian.

    7. Write only the question — no preamble, explanation, or commentary.

    <claim>
    {text_claim}
    </claim>

    <visual_context>
    {claim_image_caption}
    </visual_context>

    <date_info>
    {date_info}
    </date_info>


    Question:"""

def get_followup_check_prompt(text_claim, claim_image_caption, qa_pairs):
    return f"""You are an expert fact-checker reviewing whether enough information has been gathered to evaluate a claim.

    Instructions:
    1. Review the unverified claim and its visual context.
    2. Read through the history of questions and answers provided in the <qa_pairs> section.
    3. Determine if the current answers provide sufficient, objective evidence to make a definitive veracity verdict, or if crucial details are still missing.

    Respond in JSON with a single field matching this exact structure:
    {{"needs_more_info": false}} if the current QA history provides enough information to make a verdict right now.
    {{"needs_more_info": true}} if you are missing vital details and need to ask more follow-up questions.

    <claim>
    {text_claim}
    </claim>

    <visual_context>
    {claim_image_caption}
    </visual_context>

    <qa_pairs>
    {qa_pairs}
    </qa_pairs>
    """

    

def get_followup_query_prompt(text_claim, claim_image_caption, qa_pairs):
    return f"""You are an expert fact-checker. Your task is to write a single follow-up question in Indonesian to further investigate the claim below, based on what has already been asked.

    Instructions:
    1. REVIEW THE HISTORY: Read the <qa_pairs> carefully to see what has already been asked and answered.
    2. STRICTLY FORBIDDEN (NO REPETITION): Do NOT ask the same question, or a rephrased version of any question, already listed in <qa_pairs>. 
    3. PIVOT: If previous questions failed to find evidence, you MUST pivot to investigate a different entity, location, person, or sub-detail mentioned in the claim or caption.
    4. The <claim> is your primary subject. Use the <visual_context> ONLY for additional context. Identify the core event being asserted.
    5. Do not truncate, translate, or alter proper nouns, names, or compound nouns from the <claim>.
    6. DO NOT include any dates, months, years, or temporal words in your question.
    7. Do not use words like "klaim" (claim), "video", "foto", "sumber", or "bukti". Ask directly about the specific issue. Do not ask for sources, calculations, methodology, or video evidence.
    8. Keep the question under 20 words. Write it entirely in Indonesian.
    9. Write only the question — no preamble, explanation, or commentary.

    <claim>
    {text_claim}
    </claim>

    <visual_context>
    {claim_image_caption}
    </visual_context>

    <qa_pairs>
    {qa_pairs}
    </qa_pairs>


    Question:"""

def get_veracity_prompt_robust(text_claim, claim_image_caption, evidences, date_info=""):
    prompt = (
        "You are a professional fact-checker tasked with verifying a claim against provided evidence.\n\n"
        "--- INSTRUCTIONS ---\n"
        "Think step by step using strict logical evaluation:\n"

        "1. RELEVANCE ASSESSMENT:\n"
        "Before evaluating truth, you must check if the provided evidence actually discusses the specific event, people, or image mentioned in the claim. \n"
        "- If the evidence is completely unrelated, off-topic, or simply fails to mention the core entities of the claim, you MUST immediately output 'Not Enough Information'.\n"
        "- Do NOT assume a claim is false just because the provided evidence fails to mention it. Absence of evidence is not evidence of falsehood.\n\n"

        "2. IDENTIFY THE CORE FACTUAL ASSERTION:\n"
        "The <claim> is your primary subject. Use the <visual_context> ONLY to better understand the context."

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
        f"{date_info}\n\n"
        
        "<claim>\n"
        f"{text_claim}\n"
        "</claim>\n\n"
        
        "<visual_context>\n"
        f"{claim_image_caption}\n"
        "</visual_context>\n\n"
        
        "<evidence>\n"
        f"{evidences}\n"
        "</evidence>\n\n"
        
    )
    return prompt

def get_stance_prompt(text_claim, claim_image_caption, question, answer, date_info=""):
    """Generates a stance prompt using the exact same 7-step logical framework as the veracity engine."""
    prompt = (
        "You are a professional fact-checker tasked with verifying a claim against provided evidence.\n\n"
        "--- INSTRUCTIONS ---\n"
        "Think step by step using strict logical evaluation:\n"

        "1. RELEVANCE ASSESSMENT:\n"
        "Before evaluating truth, you must check if the provided evidence actually discusses the specific event, people, or image mentioned in the claim. \n"
        "- If the evidence is completely unrelated, off-topic, or simply fails to mention the core entities of the claim, you MUST immediately output 'Neutral'.\n"
        "- Do NOT assume a claim is false just because the provided evidence fails to mention it. Absence of evidence is not evidence of falsehood.\n\n"

        "2. IDENTIFY THE CORE FACTUAL ASSERTION:\n"
        "The <claim> is your primary subject. Use the <visual_context> ONLY to better understand the context."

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
        "- If the evidence is aligned but too limited in scale or scope to justify the claim, without clear misleading inference → Neutral\n\n"

        "6. IGNORE PERIPHERALS:\n"
        "Ignore virality, engagement metrics, or unverifiable source identity. Focus only on factual alignment.\n\n"

        "7. Conclude with a verdict:\n"
        "   - 'Supported': Evidence clearly and directly confirms the core claim.\n"
        "   - 'Refuted': Evidence contradicts the claim, even partially.\n"
        "   - 'Neutral': Evidence on-topic but inconclusive, provides general background, or is unrelated.\n\n"

        "Output a JSON object with exactly two keys:\n"
        "- 'label': one of 'Supported', 'Refuted', or 'Neutral'\n"
        "- 'explanation': one concise sentence in Indonesian explaining the reasoning, explicitly stating whether the issue is contradiction, context mismatch, or misleading generalization.\n"
        f"{date_info}\n\n"

        "<claim>\n"
        f"{text_claim}\n"
        "</claim>\n\n"
        
        "<visual_context>\n"
        f"{claim_image_caption}\n"
        "</visual_context>\n\n"
        
        "<evidence>\n"
        f"Question: {question}\n"
        f"Answer: {answer}\n"
        "</evidence>\n\n"
        
    )
    return prompt