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
    prompt = (
        f"Anda adalah seorang pemeriksa fakta profesional. Tugas Anda adalah memverifikasi klaim dengan membandingkan input klaim terhadap bukti yang tersedia.\n\n"
        f"{date_info}"
        f"Berikut adalah pasangan pertanyaan dan jawaban yang relevan untuk memverifikasi klaim berikut: {claim}\n"
        f"{evidence_pairs}\n\n"
        "--- INSTRUKSI ---\n"
        "1. Jika teks klaim dan deskripsi visual klaim tidak relevan, gunakan label 'Refuted'.\n"
        "2. Jika bukti mendukung klaim, gunakan label 'Supported'. Jika bukti menolak klaim, gunakan label 'Refuted'.\n"
        "3. Jika tidak cukup informasi untuk memverifikasi klaim, gunakan label 'Not Enough Information'.\n"
        "4. Berikan explanation singkat berdasarkan poin-poin bukti yang disediakan. Penjelasan harus mengacu pada bukti yang diberikan.\n"
        "5. Respond ONLY with a JSON object with keys 'label' (one of: Supported, Refuted, Not Enough Information) and 'explanation'."
    )
    return prompt