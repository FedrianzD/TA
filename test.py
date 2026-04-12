import asyncio
import time
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal, Optional

import openai
from langchain_openai import ChatOpenAI


VISION_MODEL = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
TEXT_MODEL = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"

class VerificationResult(BaseModel):
    label: Literal["Supported", "Refuted", "Not Enough Information"] = Field(
        description="The final verdict based on the evidence."
    )
    explanation: str = Field(
        description="A short, direct explanation of why the model choose that label for the verdict."
    )
    reasoning: str = Field( 
        description="The detailed step-by-step reasoning generated in Step 1."
    )

class CaptioningResult(BaseModel):
    caption: str


class VeracityLLMHandler:
    def __init__(self, model_name=TEXT_MODEL, temperature=0.1, port=8000):
        self.llm = ChatOpenAI(
            model=model_name,
            openai_api_base=f"http://localhost:{port}/v1",
            openai_api_key="vllm-itb",
            temperature=temperature,
            max_tokens=512,
            top_p=0.95,
            extra_body={
                "top_k": 20,
                "min_p": 0.05,
                "repetition_penalty": 1.05,  # Handles repetition instead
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

import json
import time
import openai
from openai import OpenAI

class RobustVisionHandler:
    def __init__(self, model_name=VISION_MODEL, temperature=0.5, port=8000):
        self.client = OpenAI(
            base_url=f"http://localhost:{port}/v1",
            api_key="vllm-itb",
        )
        self.model_name = model_name
        self.temperature = temperature

    def invoke(self, messages: list) -> dict:
        while True:
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=1024,
                    top_p=0.95,
                    extra_body={
                        "top_k": 20,
                        "min_p": 0.05,
                        "repetition_penalty": 1.05,
                        "thinking_token_budget": 512,
                    },
                )

                reasoning    = response.choices[0].message.reasoning
                raw_content  = response.choices[0].message.content
                parsed       = CaptioningResult.model_validate_json(raw_content)

                return {
                    "raw": response,
                    "reasoning": reasoning,
                    "parsed": parsed,
                    "parsing_error": None,
                }

            except openai.RateLimitError:
                time.sleep(5)
            except json.JSONDecodeError as e:
                return {
                    "raw": response,
                    "reasoning": None,
                    "parsed": None,
                    "parsing_error": f"JSON decode error: {e}",
                }
            except Exception as e:
                print(f"[Vision Sync Error] {e}")
                raise e
import base64

def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

if __name__ == "__main__":
    if os.path.exists("data/images/picture-1/51_picture1.jpg"):
        with open("data/images/picture-1/51_picture1.jpg", "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")

        # Detect MIME type from extension
        ext = os.path.splitext("data/images/picture-1/51_picture1.jpg")[-1].lower()
        mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                    ".gif": "image/gif", ".webp": "image/webp"}
        mime_type = mime_map.get(ext, "image/jpeg")
        vision_handler = RobustVisionHandler(model_name=VISION_MODEL)
        base64_img = encode_image_to_base64("data/images/picture-1/51_picture1.jpg")
        prompt_text = (
        "Analisis gambar ini sebagai sebuah KLAIM yang perlu diverifikasi. "
        f"\nDeskripsikan secara singkat (1-2 kalimat) apa yang gambar ini klaimkan atau representasikan. Jika ada sebuah judul, perhatikan judul saat membuat deskripsi. Tidak perlu mengulang judul\n\n"
        "Instruksi: Jangan memberikan penilaian benar/salah sekarang."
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
        
        resp_vision = vision_handler.invoke(messages)
        for key in resp_vision:
            print(f"{key}: {resp_vision[key]}\n\n\n")
    else:
        print(f"⚠️ Gambar tidak ditemukan di data/images/picture-1/51_picture1.jpg. Skip vision test.")