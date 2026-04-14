import asyncio
import time
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
import openai

VISION_MODEL = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
TEXT_MODEL = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"


class VerificationResult(BaseModel):
    label: Literal["Supported", "Refuted", "Not Enough Information"] = Field(
        description="The final verdict based on the evidence."
    )
    explanation: str = Field(
        description="A short, direct explanation of the verdict."
    )

class FollowUpResult(BaseModel):
    follow_up: Literal["True", "False"] = Field(
        description="Whether a follow-up question is needed based on the current evidence."
    )


def _make_clients(port: int):
    kwargs = dict(base_url=f"http://localhost:{port}/v1", api_key="vllm-itb")
    return openai.OpenAI(**kwargs), openai.AsyncOpenAI(**kwargs)


# --- HANDLER 1: VERACITY (STRUCTURED JSON) ---
class VeracityLLMHandler:
    def __init__(self, model_name=TEXT_MODEL, temperature=0.0, port=8000):
        self.model_name = model_name
        self.temperature = temperature
        self.client, self.aclient = _make_clients(port)
        self._common = dict(
            temperature=temperature,
            max_tokens=1536,
            seed=42,
            top_p=0.95,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "VerificationResult",
                    "schema": VerificationResult.model_json_schema(),
                },
            },
            extra_body={
                "top_k": 20,
                "min_p": 0.05,
                "repetition_penalty": 1.05,
                "presence_penalty": 1.5,
                "thinking_token_budget": 1024,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    def _parse(self, response) -> dict:
        """
        Parses the raw response from the API and extracts the structured content and reasoning.
        Returns a dictionary with 'parsed' (the structured result), 'reasoning' (the model's internal reasoning).
        """
        parsed = VerificationResult.model_validate_json(
            response.choices[0].message.content
        )
        return {
            "parsed": parsed,
            "reasoning": response.choices[0].message.reasoning,
        }

    def invoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        """
        Synchronous invocation of the Veracity LLM. Returns a dictionary with 'parsed' and 'reasoning'.
        """
        while True:
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    **self._common,
                )
                return self._parse(response)
            except openai.RateLimitError:
                time.sleep(5)
            except Exception as e:
                print(f"[Veracity Sync Error] Row {row_id} - {e}")
                raise e

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        """
        Asynchronous invocation of the Veracity LLM. Returns a dictionary with 'parsed' and 'reasoning'."""
        while True:
            try:
                response = await self.aclient.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    **self._common,
                )
                return self._parse(response)
            except openai.RateLimitError:
                await asyncio.sleep(5)
            except Exception as e:
                print(f"[Veracity Async Error] Row {row_id} - {e}")
                raise e

class FollowUpLLMHandler:
    def __init__(self, model_name=TEXT_MODEL, temperature=0.0, port=8000):
        self.model_name = model_name
        self.temperature = temperature
        self.client, self.aclient = _make_clients(port)
        self._common = dict(
            temperature=temperature,
            max_tokens=1536,
            seed=42,
            top_p=0.95,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "FollowUpResult",
                    "schema": FollowUpResult.model_json_schema(),
                },
            },
            extra_body={
                "top_k": 20,
                "min_p": 0.05,
                "repetition_penalty": 1.05,
                "presence_penalty": 1.5,
                "thinking_token_budget": 1024,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    def _parse(self, response) -> dict:
        """
        Parses the raw response from the API and extracts the structured content and reasoning.
        Returns a dictionary with 'parsed' (the structured result), 'reasoning' (the model's internal reasoning).
        """
        parsed = FollowUpResult.model_validate_json(
            response.choices[0].message.content
        )
        return {
            "parsed": parsed,
            "reasoning": response.choices[0].message.reasoning,
        }

    def invoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        """
        Synchronous invocation of the Veracity LLM. Returns a dictionary with 'parsed' and 'reasoning'.
        """
        while True:
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    **self._common,
                )
                return self._parse(response)
            except openai.RateLimitError:
                time.sleep(5)
            except Exception as e:
                print(f"[Veracity Sync Error] Row {row_id} - {e}")
                raise e

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        """
        Asynchronous invocation of the Veracity LLM. Returns a dictionary with 'parsed' and 'reasoning'."""
        while True:
            try:
                response = await self.aclient.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    **self._common,
                )
                return self._parse(response)
            except openai.RateLimitError:
                await asyncio.sleep(5)
            except Exception as e:
                print(f"[Veracity Async Error] Row {row_id} - {e}")
                raise e

# --- HANDLER 2: ROBUST TEXT (PLAIN TEXT) ---
class RobustLLMHandler:
    def __init__(self, model_name=TEXT_MODEL, temperature=0.0, port=8000):
        self.model_name = model_name
        self.client, self.aclient = _make_clients(port)
        self._common = dict(
            temperature=temperature,
            seed=42,
            max_tokens=1536,
            top_p=0.95,
            extra_body={
                "top_k": 20,
                "min_p": 0.05,
                "repetition_penalty": 1.05,
                "chat_template_kwargs": {"enable_thinking": False},
                "thinking_token_budget": 1024,
            },
        )

    def invoke(self, prompt: str, row_id: str = "Unknown") -> str:
        while True:
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    **self._common,
                )
                return response.choices[0].message.content.strip()
            except openai.RateLimitError:
                time.sleep(5)
            except Exception as e:
                print(f"[Text Sync Error] Row {row_id} - {e}")
                raise e

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> str:
        while True:
            try:
                response = await self.aclient.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    **self._common,
                )
                return response.choices[0].message.content.strip()
            except openai.RateLimitError:
                await asyncio.sleep(5)
            except Exception as e:
                print(f"[Text Async Error] Row {row_id} - {e}")
                raise e


# --- HANDLER 3: ROBUST VISION ---
class RobustVisionHandler:
    def __init__(self, model_name=VISION_MODEL, temperature=0.0, port=8000):
        self.model_name = model_name
        self.client, self.aclient = _make_clients(port)
        self._common = dict(
            temperature=temperature,
            max_tokens=768,
            seed=42,
            top_p=0.95,
            extra_body={
                "top_k": 20,
                "min_p": 0.05,
                "repetition_penalty": 1.05,
                "chat_template_kwargs": {"enable_thinking": False},
                "thinking_token_budget": 512,
            },
        )

    def invoke(self, messages: list) -> str:
        while True:
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    **self._common,
                )
                return response.choices[0].message.content.strip()
            except openai.RateLimitError:
                time.sleep(5)
            except Exception as e:
                print(f"[Vision Sync Error] {e}")
                raise e

    async def ainvoke(self, messages: list) -> str:
        while True:
            try:
                response = await self.aclient.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    **self._common,
                )
                return response.choices[0].message.content.strip()
            except openai.RateLimitError:
                await asyncio.sleep(5)
            except Exception as e:
                print(f"[Vision Async Error] {e}")
                raise e