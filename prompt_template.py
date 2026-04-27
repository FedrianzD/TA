def get_initial_prompt(text_claim, claim_image_caption, date_info=""):
    return f"""You are an expert fact-checker. Your task is to write a single, pointed question in Indonesian to investigate the claim below.

    <claim>{text_claim}</claim>
    <image_caption>{claim_image_caption}</image_caption>
    <date_info>{date_info}</date_info>

    Instructions:
    1. Fully understand the claim before writing your question.
    2. Focus on one specific aspect — include who, what, and where as relevant. Keep the question under 20 words.
    3. Do not ask for sources, calculations, methodology, or video evidence.
    4. Do not use the word "claim". Instead, reference the specific issue directly.
    5. Write the question in Indonesian.
    6. Write only the question — no preamble, explanation, or commentary.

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
    1. Identify a gap or ambiguity not yet covered by the existing question-answer pairs.
    2. Focus on one specific aspect — include who, what, and where as relevant. Keep the question under 20 words.
    3. Do not ask for sources, calculations, methodology, or video evidence.
    4. Do not use the words "claim" or "statement". Reference the specific issue directly.
    5. Write the question in Indonesian.
    6. Write only the question — no preamble, explanation, or commentary.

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
        "Think step by step:\n"
        "1. Carefully interpret the TEXT CLAIM. Ask: what is the CORE factual assertion being made?\n"
        "   - If the claim is NEGATIVE ('X is not Y'): verify whether the negation holds, not whether X is Y.\n"
        "   - If the claim is about a STATEMENT or CLARIFICATION: verify whether that statement/clarification was made.\n"
        "2. For NEGATIVE claims: if evidence confirms someone/something else holds the attribute, "
        "   this SUPPORTS the negative claim about the original subject.\n"
        "3. Cross-reference the CORE assertion against each piece of evidence. "
        "   Ignore peripheral details such as speaker identity, personal anecdotes, or viral framing.\n"
        "4. Focus only on whether the CORE factual assertion is supported or contradicted by evidence. "
        "   Do not consider tone, format, or intent of the claim.\n"
        "5. Use 'Not Enough Information' ONLY when evidence is completely absent or entirely unrelated. "
        "   If evidence partially addresses the claim, determine whether it supports OR contradicts it — "
        "   partial evidence that contradicts the claim should still be labeled 'Refuted'.\n"
        "6. Unverifiable source identity or speaker attribution does NOT make a claim NEI — "
        "   focus on whether the factual content itself is supported or refuted.\n"
        "7. Conclude with a verdict:\n"
        "   - 'Supported': Evidence clearly and directly confirms the core claim.\n"
        "   - 'Refuted': Evidence contradicts the claim, even partially.\n"
        "   - 'Not Enough Information': Evidence is completely absent or unrelated.\n\n"
        "Output a JSON object with exactly two keys:\n"
        "- 'label': one of 'Supported', 'Refuted', or 'Not Enough Information'\n"
        "- 'explanation': one concise sentence stating why, referencing the core claim\n"
    )
    return prompt