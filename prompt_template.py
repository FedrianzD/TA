def get_initial_prompt(claim, year, country="Indonesia"):
    return f"""You are an expert fact-checker given an unverified claim that needs to be explored.

Claim: ```{claim}```
Date (your questions must be framed to be before this date): {year}
Country: {country}

You follow these Instructions:
1: You understand the entire claim.
2: You will make sure that the question is specific and focuses on one aspect of the claim (focus on one topic, should detail where, who, and what) and is very, very short.
3: You should not appeal to video evidence nor ask for calculations or methodology.
3: You must not ask for sources of data. You are only concerned with the question.
4: You are not allowed to use the word "claim". Instead, if you want to refer to the claim, you should point out the exact issue in the claim that you are phrasing your question around.
5: You must never ask for calculations or methodology.
6: Create a pointed factcheck question for the claim.

Return only a python list containing the question."""

def get_followup_check_prompt(claim, answers_list):
    return f"""You are an expert fact-checker given an unverified claim and question-answer pairs regarding the claim that needs to be explored. You follow these steps:

Claim: ```{claim}```
Question-Answer Pairs: ```{answers_list}```

Are you satisfied with the questions asked and do you have enough information to answer the claim?

If the answer to any of these questions is "Yes", then reply only with "False" or else answer, "True"."""

def get_followup_query_prompt(claim, answers_list, country="Indonesia"):
    return f"""You are given an unverified statement and question-answer pairs regarding the claim that needs to be explored. You follow these steps:

Claim: ```{claim}```
Question-Answer Pairs: ```{answers_list}```
Country: {country}

Your task is to ask a followup question to regarding the claim specifically based on the question answer pairs.

Never ask for sources or publishing.

The follow-up question must be descriptive, specific to the claim, and very short, brief, and concise.

The followup question should not appeal to video evidence nor ask for calculations or methodology.

The followup question should not be seeking to answer a previously asked question. It can however attempt to improve the question.

You are not allowed to use the word "claim" or "statement". Instead if you want to refer the claim/statement, you should point out the exact issue in the claim/statement that you are phrasing your question around.

Reply only with the followup question and nothing else."""

def get_veracity_prompt(claim, evidence_pairs):
    return f"""Veracity Prediction and Explanation

You are a well-informed and expert fact-checker.
You are provided with question-answer pairs regarding the following claim: {claim}

These are the provided questions and relevant answers to the question to verify the claim:
<{evidence_pairs}>

Based strictly on the main claim and the question-answers provided, You have to provide:

- label: the label for claim should be "Supported" if and only if the Question Answer Pairs specifically support the claim, "Refuted" if and only if the Question Answer Pairs specifically refute the claim or "Not Enough Information": if there is not enough information to answer the claim appropriately.

- explanation: and the detailed and elaborate fact-check paragraph.

please output your response in the demanded json format"""

def get_veracity_prompt_robust(claim, evidence_pairs, date_info=""):
    # prompt = (
    #     f"Anda adalah seorang pemeriksa fakta profesional. Tugas Anda adalah memverifikasi klaim dengan membandingkan input klaim terhadap bukti yang tersedia.\n\n"
    #     f"{date_info}"
    #     f"Berikut adalah pasangan pertanyaan dan jawaban yang relevan untuk memverifikasi klaim berikut: {claim}\n"
    #     f"{evidence_pairs}\n\n"
    #     "--- INSTRUKSI ---\n"
    #     "1. Gunakan TEKS KLAIM sebagai acuan utama verifikasi. Deskripsi visual hanya sebagai konteks tambahan, bukan penentu label.\n"
    #     "2. Jika bukti mendukung klaim, gunakan label 'Supported'. Jika bukti menolak klaim, gunakan label 'Refuted'.\n"
    #     "3. Jika tidak cukup informasi untuk memverifikasi klaim, gunakan label 'Not Enough Information'.\n"
    #     "4. Berikan explanation singkat dan langsung berdasarkan bukti yang disediakan. JANGAN menulis penjelasan yang panjang atau berulang-ulang.\n"
    #     "5. Tentukan label SETELAH menulis penjelasan. Pastikan label KONSISTEN dengan kesimpulan akhir penjelasanmu. Jangan mengubah kesimpulan di tengah penjelasan.\n"
    #     "6. Respond ONLY with a JSON object with keys 'label' (one of: Supported, Refuted, Not Enough Information) and 'explanation'."
    # )
    # prompt = (
    #     f"You are a professional fact-checker. Your task is to verify a claim by comparing it against the provided evidence.\n\n"
    #     f"{date_info}"
    #     f"The following question-answer pairs are relevant to verify this claim: {claim}\n"
    #     f"{evidence_pairs}\n\n"
    #     "--- INSTRUCTIONS ---\n"
    #     "1. Use the TEXT CLAIM as the primary reference for verification. Visual descriptions are supplementary context only, not a determining factor for the label.\n"
    #     "2. Write a short and direct explanation based on the provided evidence. DO NOT write long or repetitive explanations.\n"
    #     "3. Determine the label AFTER writing the explanation. Ensure the label is CONSISTENT with your final conclusion.\n"
    #     "4. If the evidence supports the claim, use label 'Supported'. If the evidence refutes the claim, use label 'Refuted'.\n"
    #     "5. If there is not enough information to verify the claim, use label 'Not Enough Information'.\n"
    #     "6. Respond ONLY with a JSON object with keys 'label' (one of: Supported, Refuted, Not Enough Information) and 'explanation'. No other text outside the JSON.\n\n"
    # )
    # return prompt

    prompt = (
        "You are a professional fact-checker tasked with verifying a claim against provided evidence.\n\n"
        f"{date_info}"
        "--- CLAIM ---\n"
        f"{claim}\n\n"
        "--- EVIDENCE ---\n"
        f"{evidence_pairs}\n\n"
        "--- INSTRUCTIONS ---\n"
        "Think step by step:\n"
        "1. Carefully interpret the TEXT CLAIM. Ask: what is the actual assertion being made?\n"
        "   - If the claim is NEGATIVE ('X is not Y'): verify whether the negation holds, not whether X is Y.\n"
        "   - If the claim is about an EVENT: verify whether the event occurred.\n"
        "   - If the claim is about a STATEMENT or CLARIFICATION: verify whether that statement/clarification was made.\n"
        "   - If the claim is a SHORT PHRASE or TITLE: interpret it as a reference to the topic it describes.\n"
        "2. For NEGATIVE claims: if evidence confirms someone/something else holds the attribute, "
        "   this SUPPORTS the negative claim about the original subject.\n"
        "3. Cross-reference the interpreted assertion against each piece of evidence.\n"
        "4. Consider whether the evidence directly supports, refutes, or is insufficient to verify the claim.\n"
        "5. Watch for cases where content may be real but used in a misleading or out-of-context manner — this should be labeled 'Refuted'.\n"
        "6. Do NOT introduce external knowledge. Base your verdict solely on the provided evidence.\n"
        "7. Conclude with a verdict:\n"
        "   - 'Supported': Evidence clearly supports the interpreted claim.\n"
        "   - 'Refuted': Evidence contradicts the claim, or the claim uses real content in a false/misleading context.\n"
        "   - 'Not Enough Information': Evidence is insufficient to verify the claim.\n\n"
        "Output a JSON object with exactly two keys:\n"
        "- 'label': one of 'Supported', 'Refuted', or 'Not Enough Information'\n"
        "- 'explanation': one concise sentence stating why, referencing the interpreted claim\n"
    )
    return prompt