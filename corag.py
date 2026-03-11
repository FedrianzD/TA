import os
import ast
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()
os.environ.pop('SSL_CERT_FILE', None)

from prompt_template import (
    get_initial_prompt,
    get_followup_check_prompt,
    get_followup_query_prompt,
)

# --- LLM ---
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API"),
    temperature=0.1,
)

# --- Vector Store ---
import torch
_encode_kwargs = {'normalize_embeddings': True, 'batch_size': 32}
_model_kwargs = {'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
embeddings = HuggingFaceEmbeddings(
    model_name='intfloat/multilingual-e5-large-instruct',
    model_kwargs=_model_kwargs,
    encode_kwargs=_encode_kwargs,
    cache_folder="hf_cache"
)
vector_store = Chroma(
    persist_directory="./vector_store_chroma",
    embedding_function=embeddings,
)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def GenerateFirstQuestion(claim: str, year: str) -> str:
    prompt = get_initial_prompt(claim, year)
    response = llm.invoke(prompt).content.strip()
    try:
        parsed = ast.literal_eval(response)
        return parsed[0] if isinstance(parsed, list) else response
    except Exception:
        return response


def QuestionAboutImage(question: str) -> bool:
    """Returns True if the question requires inspecting an image."""
    # Reserved for future multimodal support
    return False


def ImageQA(question: str, image_context: str, image_captions: str) -> str:
    """Answer a question using image context and captions (stub)."""
    raise NotImplementedError("ImageQA is not yet implemented.")


def VectorQA(question: str, top_k: int = 5) -> tuple:
    """Retrieve relevant evidence from the vector store and answer the question.
    
    Returns:
        (answer, evidences) where evidences is a list of retrieved document strings.
    """
    query = f"query: {question}"
    docs = vector_store.similarity_search(query, k=top_k)
    evidences = [doc.page_content for doc in docs]
    evidence_text = "\n\n".join(f"[{i+1}] {e}" for i, e in enumerate(evidences))
    prompt = (
        f"Berdasarkan bukti berikut, jawab pertanyaan secara singkat dan faktual.\n\n"
        f"Pertanyaan: {question}\n\n"
        f"Bukti:\n{evidence_text}\n\n"
        f"Jawaban:"
    )
    answer = llm.invoke(prompt).content.strip()
    return answer, evidences


def FollowupCheck(question: str, answer: str, claim: str, qa_pairs: list) -> bool:
    """Returns True if a follow-up question is still needed."""
    prompt = get_followup_check_prompt(claim, qa_pairs + [(question, answer)])
    response = llm.invoke(prompt).content.strip()
    return response.strip().lower() == "true"


def FollowupQuestion(claim: str, qa_pairs: list) -> str:
    """Generate the next follow-up question based on QA history."""
    prompt = get_followup_query_prompt(claim, qa_pairs)
    return llm.invoke(prompt).content.strip()


# ---------------------------------------------------------------------------
# Algorithm 1: Chain of RAG (CoRAG)
# ---------------------------------------------------------------------------

def corag(
    claim: str,
    image_context: str = "",
    image_captions: str = "",
    year: str = "2024",
    no_of_steps: int = 3,
) -> list:
    """
    Chain of RAG (CoRAG) – Algorithm 1.

    Args:
        claim:          The unverified claim C.
        image_context:  Raw image data / URL (I).
        image_captions: Pre-generated captions for the image (IC).
        year:           Publication year used to frame questions.
        no_of_steps:    Maximum number of QA iterations.

    Returns:
        QAPairs: list of (question, answer) tuples.
    """
    Q = GenerateFirstQuestion(claim, year)
    QAPairs = []   # list of (question, answer) — used for prompt context
    steps = []     # full detail: {question, evidences, answer}
    counter = 0
    followUpNeeded = True

    while counter < no_of_steps and followUpNeeded:
        if QuestionAboutImage(Q):
            A = ImageQA(Q, image_context, image_captions)
            evidences = []
        else:
            A, evidences = VectorQA(Q)

        QAPairs.append((Q, A))
        steps.append({"question": Q, "evidences": evidences, "answer": A})

        followUpNeeded = FollowupCheck(Q, A, claim, QAPairs)

        if followUpNeeded:
            Q = FollowupQuestion(claim, QAPairs)

        counter += 1

    return steps


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_claim = "klarifikasi kepolisian terkait aturan kendaraan bermotor yang stnk-nya mati selama 2 tahun menjadi bodong."
    results = corag(test_claim, year="2018", no_of_steps=3)
    print("\n=== CoRAG Results ===")
    for i, step in enumerate(results, 1):
        print(f"\nStep {i}")
        print(f"  Q : {step['question']}")
        print(f"  A : {step['answer']}")
        print(f"  Evidence ({len(step['evidences'])} retrieved):")
        for j, ev in enumerate(step['evidences'], 1):
            print(f"    [{j}] {ev[:200]}...")
