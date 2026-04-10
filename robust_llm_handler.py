import asyncio
import time
import os
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Literal

import openai
from langchain_openai import ChatOpenAI

load_dotenv()
os.environ.pop('SSL_CERT_FILE', None)

# VISION_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct-AWQ"
# TEXT_MODEL = "Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4"
VISION_MODEL = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
TEXT_MODEL = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"

# Define a custom exception to signal the main loop to stop entirely
class FatalRateLimitError(Exception):
    pass

class VerificationResult(BaseModel):
    label: Literal["Supported", "Refuted", "Not Enough Information"]
    explanation: str

# --- HANDLER 1: VERACITY (STRUCTURED JSON) ---
class VeracityLLMHandler:
    def __init__(self, model_name=TEXT_MODEL, temperature=0.1, port=8000):
        self.llm = ChatOpenAI(
            model=model_name,
            openai_api_base=f"http://localhost:{port}/v1",
            openai_api_key="vllm-itb",
            temperature=temperature,
            max_tokens=512,
            top_p=0.85,
            extra_body={
                "top_k": 30,
                "min_p": 0.05,
                "repetition_penalty": 1.05,  # Handles repetition instead
                "chat_template_kwargs": {"enable_thinking": False},
            },
        ).with_structured_output(VerificationResult, method="json_schema")

    def invoke(self, prompt: str, row_id: str = "Unknown") -> VerificationResult:
        while True:
            try:
                return self.llm.invoke(prompt)
            except openai.RateLimitError:
                time.sleep(5) # Pake time.sleep buat sync
            except Exception as e:
                print(f"[Veracity Sync Error] Row {row_id} - {e}")
                raise e

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> VerificationResult:
        while True:
            try:
                return await self.llm.ainvoke(prompt)
            except openai.RateLimitError:
                await asyncio.sleep(5) # Pake asyncio.sleep buat async
            except Exception as e:
                print(f"[Veracity Async Error] Row {row_id} - {e}")
                raise e

# --- HANDLER 2: ROBUST TEXT (PLAIN TEXT) ---
class RobustLLMHandler:
    def __init__(self, model_name=TEXT_MODEL, temperature=0.3, port=8000):
        self.llm = ChatOpenAI(
            model=model_name,
            openai_api_base=f"http://localhost:{port}/v1",
            openai_api_key="vllm-itb",
            temperature=temperature,
            max_tokens=512,
            top_p=0.85,
            extra_body={
                "top_k": 30,
                "min_p": 0.05,
                "repetition_penalty": 1.05,  # Handles repetition instead
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )

    def invoke(self, prompt: str, row_id: str = "Unknown") -> str:
        while True:
            try:
                result = self.llm.invoke(prompt)
                return result.content.strip()
            except openai.RateLimitError:
                time.sleep(5)
            except Exception as e:
                print(f"[Text Sync Error] Row {row_id} - {e}")
                raise e

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> str:
        while True:
            try:
                result = await self.llm.ainvoke(prompt)
                return result.content.strip()
            except openai.RateLimitError:
                await asyncio.sleep(5)
            except Exception as e:
                print(f"[Text Async Error] Row {row_id} - {e}") # Sudah di-fix labelnya
                raise e
                
# --- HANDLER 3: ROBUST VISION ---
class RobustVisionHandler:
    def __init__(self, model_name=VISION_MODEL, temperature=0.5, port=8000):
        self.llm = ChatOpenAI(
            model=model_name,
            openai_api_base=f"http://localhost:{port}/v1",
            openai_api_key="vllm-itb",
            temperature=temperature,
            max_tokens=300,
            top_p=0.85,
            extra_body={
                "top_k": 30,
                "min_p": 0.05,
                "repetition_penalty": 1.05,  # Handles repetition instead
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    def invoke(self, messages: list) -> str:
        while True:
            try:
                result = self.llm.invoke(messages)
                return result.content.strip()
            except openai.RateLimitError:
                time.sleep(5) # FIX: Tidak boleh pake await di sini
            except Exception as e:
                print(f"[Vision Sync Error] {e}")
                raise e

    async def ainvoke(self, messages: list) -> str:
        while True:
            try:
                result = await self.llm.ainvoke(messages)
                return result.content.strip()
            except openai.RateLimitError:
                await asyncio.sleep(5)
            except Exception as e:
                print(f"[Vision Async Error] {e}")
                raise e


import base64

def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

if __name__ == "__main__":
# --- CONFIGURATION (Ganti sesuai nama model di server Abang) ---
    TEXT_MODEL = "Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4"
    VISION_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct-AWQ"
    SAMPLE_IMAGE = "/home/fdharma/TA/data/images/picture-1/1_picture1.png" # Ganti ke path gambar asli

    print("🚀 Memulai Integrasi Test MAD-RAGAR pada DGX...")

    # 1. Test RobustLLMHandler (Teks Biasa)
    print("\n--- [1] Testing RobustLLMHandler (Port 8000) ---")
    text_handler = RobustLLMHandler(model_name=TEXT_MODEL)
    resp_text = text_handler.invoke("Jelaskan apa itu framework RAGAR dalam 1 kalimat.", row_id="TEST-01")
    print(f"Result: {resp_text}")

    # 2. Test VeracityLLMHandler (Structured Output/JSON)
    print("\n--- [2] Testing VeracityLLMHandler (Port 8000) ---")
    veracity_handler = VeracityLLMHandler(model_name=TEXT_MODEL)
    prompt_veracity = "Klaim: Bumi itu datar. Bukti: Foto satelit menunjukkan bumi bulat. Verifikasi klaim ini!"
    resp_json = veracity_handler.invoke(prompt_veracity, row_id="TEST-02")
    print(f"Label: {resp_json.label}")
    print(f"Explanation: {resp_json.explanation}")

    # 3. Test RobustVisionHandler (Vision - Port 8001)
    print("\n--- [3] Testing RobustVisionHandler (Port 8001) ---")
    if os.path.exists(SAMPLE_IMAGE):
        vision_handler = RobustVisionHandler(model_name=VISION_MODEL)
        base64_img = encode_image_to_base64(SAMPLE_IMAGE)
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Apakah ada indikasi manipulasi atau teks yang mencurigakan di gambar ini?"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}}
                ]
            }
        ]
        
        resp_vision = vision_handler.invoke(messages)
        print(f"Vision Analysis: {resp_vision}")
    else:
        print(f"⚠️ Gambar tidak ditemukan di {SAMPLE_IMAGE}. Skip vision test.")

    print("\n✅ Semua komponen Handler terverifikasi!")