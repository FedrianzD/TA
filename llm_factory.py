import asyncio
import io
import time
import os
from PIL import Image
import base64
from abc import ABC, abstractmethod
from typing import Literal
from pydantic import BaseModel, Field, AliasChoices

# --- CONFIGURATION ---
BACKEND: Literal["vllm", "ollama"] = "ollama"  # CHANGE THIS TO SWITCH BACKENDS

VISION_MODEL_VLLM = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
TEXT_MODEL_VLLM = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"

# VISION_MODEL_OLLAMA = "gemma4:e4b"
# TEXT_MODEL_OLLAMA = "gemma4:e4b"

VISION_MODEL_OLLAMA = "qwen3.5:35b"
TEXT_MODEL_OLLAMA = "qwen3.5:35b"



VLLM_PORT = 8000
OLLAMA_PORT = 11435

# --- SHARED SCHEMAS ---
class VerificationResult(BaseModel):
    explanation: str = Field(
        description="A short, direct explanation of the verdict.",
        validation_alias=AliasChoices('explanation', 'description')
    )
    label: Literal["Supported", "Refuted", "Not Enough Information"] = Field(
        description="The final verdict based on the evidence."
    )

class StanceResult(BaseModel):
    explanation: str = Field(
        description="A short, direct explanation of the stance.",
        validation_alias=AliasChoices('explanation', 'description')
    )
    label: Literal["Supported", "Refuted", "Neutral"] = Field(
        description="The stance label indicating agreement, disagreement, or neutrality with the claim."
    )

class InformationCheckResult(BaseModel):
    needs_more_info: bool = Field(
        description="True if more follow-up questions are needed to verify the claim. False if there is already enough information to make a verdict."
    )


# ============================================================================
# 1. ABSTRACT BASE CLASSES (Interfaces)
# ============================================================================
class BaseStructuredHandler(ABC):
    @abstractmethod
    def invoke(self, prompt: str, row_id: str = "Unknown") -> dict: pass
    @abstractmethod
    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> dict: pass

class BaseTextHandler(ABC):
    @abstractmethod
    def invoke(self, prompt: str, row_id: str = "Unknown") -> str: pass
    @abstractmethod
    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> str: pass

class BaseVisionHandler(ABC):
    @abstractmethod
    def invoke(self, messages: list) -> str: pass
    @abstractmethod
    async def ainvoke(self, messages: list) -> str: pass


# ============================================================================
# 2. vLLM (OPENAI) IMPLEMENTATIONS
# ============================================================================
import openai

def _make_vllm_clients(port: int):
    kwargs = dict(base_url=f"http://localhost:{port}/v1", api_key="vllm-itb")
    return openai.OpenAI(**kwargs), openai.AsyncOpenAI(**kwargs)

class VLLMVeracityHandler(BaseStructuredHandler):
    def __init__(self, model_name=TEXT_MODEL_VLLM, temperature=0.0, port=VLLM_PORT):
        self.model_name = model_name
        self.client, self.aclient = _make_vllm_clients(port)
        self._common = dict(
            temperature=temperature, max_tokens=1536, seed=42, top_p=0.95,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "VerificationResult", "schema": VerificationResult.model_json_schema()}
            },
            extra_body={"top_k": 20, "min_p": 0.05, "repetition_penalty": 1.05, "presence_penalty": 1.5, "thinking_token_budget": 1024, "chat_template_kwargs": {"enable_thinking": False}}
        )

    def _parse(self, response) -> dict:
        parsed = VerificationResult.model_validate_json(response.choices[0].message.content)
        return {"parsed": parsed, "reasoning": response.choices[0].message.reasoning}

    def invoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        while True:
            try:
                response = self.client.chat.completions.create(model=self.model_name, messages=[{"role": "user", "content": prompt}], **self._common)
                return self._parse(response)
            except openai.RateLimitError: time.sleep(5)
            except Exception as e: print(f"[Veracity Sync Error] Row {row_id} - {e}"); raise e

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        while True:
            try:
                response = await self.aclient.chat.completions.create(model=self.model_name, messages=[{"role": "user", "content": prompt}], **self._common)
                return self._parse(response)
            except openai.RateLimitError: await asyncio.sleep(5)
            except Exception as e: print(f"[Veracity Async Error] Row {row_id} - {e}"); raise e

class VLLMStanceHandler(BaseStructuredHandler):
    def __init__(self, model_name=TEXT_MODEL_VLLM, temperature=0.0, port=VLLM_PORT):
        self.model_name = model_name
        self.client, self.aclient = _make_vllm_clients(port)
        self._common = dict(
            temperature=temperature, max_tokens=1536, seed=42, top_p=0.95,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "StanceResult", "schema": StanceResult.model_json_schema()}
            },
            extra_body={"top_k": 20, "min_p": 0.05, "repetition_penalty": 1.05, "presence_penalty": 1.5, "thinking_token_budget": 1024, "chat_template_kwargs": {"enable_thinking": False}}
        )

    def _parse(self, response) -> dict:
        parsed = StanceResult.model_validate_json(response.choices[0].message.content)
        return {"parsed": parsed, "reasoning": response.choices[0].message.reasoning}

    def invoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        while True:
            try:
                response = self.client.chat.completions.create(model=self.model_name, messages=[{"role": "user", "content": prompt}], **self._common)
                return self._parse(response)
            except openai.RateLimitError: time.sleep(5)
            except Exception as e: print(f"[Stance Sync Error] Row {row_id} - {e}"); raise e

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        while True:
            try:
                response = await self.aclient.chat.completions.create(model=self.model_name, messages=[{"role": "user", "content": prompt}], **self._common)
                return self._parse(response)
            except openai.RateLimitError: await asyncio.sleep(5)
            except Exception as e: print(f"[Stance Async Error] Row {row_id} - {e}"); raise e

class VLLMFollowUpHandler(BaseStructuredHandler):
    def __init__(self, model_name=TEXT_MODEL_VLLM, temperature=0.0, port=VLLM_PORT):
        self.model_name = model_name
        self.client, self.aclient = _make_vllm_clients(port)
        self._common = dict(
            temperature=temperature, max_tokens=1536, seed=42, top_p=0.95,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "InformationCheckResult", "schema": InformationCheckResult.model_json_schema()}
            },
            extra_body={"top_k": 20, "min_p": 0.05, "repetition_penalty": 1.05, "presence_penalty": 1.5, "thinking_token_budget": 1024, "chat_template_kwargs": {"enable_thinking": False}}
        )

    def _parse(self, response) -> dict:
        parsed = InformationCheckResult.model_validate_json(response.choices[0].message.content)
        return {"parsed": parsed, "reasoning": response.choices[0].message.reasoning}

    def invoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        while True:
            try:
                response = self.client.chat.completions.create(model=self.model_name, messages=[{"role": "user", "content": prompt}], **self._common)
                return self._parse(response)
            except openai.RateLimitError: time.sleep(5)
            except Exception as e: print(f"[FollowUp Sync Error] Row {row_id} - {e}"); raise e

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        while True:
            try:
                response = await self.aclient.chat.completions.create(model=self.model_name, messages=[{"role": "user", "content": prompt}], **self._common)
                return self._parse(response)
            except openai.RateLimitError: await asyncio.sleep(5)
            except Exception as e: print(f"[FollowUp Async Error] Row {row_id} - {e}"); raise e

class VLLMRobustLLMHandler(BaseTextHandler):
    def __init__(self, model_name=TEXT_MODEL_VLLM, temperature=0.0, port=VLLM_PORT):
        self.model_name = model_name
        self.client, self.aclient = _make_vllm_clients(port)
        self._common = dict(
            temperature=temperature, seed=42, max_tokens=1536, top_p=0.95,
            extra_body={"top_k": 20, "min_p": 0.05, "repetition_penalty": 1.05, "chat_template_kwargs": {"enable_thinking": False}, "thinking_token_budget": 1024}
        )

    def invoke(self, prompt: str, row_id: str = "Unknown") -> str:
        while True:
            try:
                response = self.client.chat.completions.create(model=self.model_name, messages=[{"role": "user", "content": prompt}], **self._common)
                return response.choices[0].message.content.strip()
            except openai.RateLimitError: time.sleep(5)
            except Exception as e: print(f"[Text Sync Error] Row {row_id} - {e}"); raise e

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> str:
        while True:
            try:
                response = await self.aclient.chat.completions.create(model=self.model_name, messages=[{"role": "user", "content": prompt}], **self._common)
                return response.choices[0].message.content.strip()
            except openai.RateLimitError: await asyncio.sleep(5)
            except Exception as e: print(f"[Text Async Error] Row {row_id} - {e}"); raise e

class VLLMRobustVisionHandler(BaseVisionHandler):
    def __init__(self, model_name=VISION_MODEL_VLLM, temperature=0.0, port=VLLM_PORT):
        self.model_name = model_name
        self.client, self.aclient = _make_vllm_clients(port)
        self._common = dict(
            temperature=temperature, max_tokens=768, seed=42, top_p=0.95,
            extra_body={"top_k": 20, "min_p": 0.05, "repetition_penalty": 1.05, "chat_template_kwargs": {"enable_thinking": False}, "thinking_token_budget": 512}
        )

    def invoke(self, messages: list) -> str:
        while True:
            try:
                response = self.client.chat.completions.create(model=self.model_name, messages=messages, **self._common)
                return response.choices[0].message.content.strip()
            except openai.RateLimitError: time.sleep(5)
            except Exception as e: print(f"[Vision Sync Error] {e}"); raise e

    async def ainvoke(self, messages: list) -> str:
        while True:
            try:
                response = await self.aclient.chat.completions.create(model=self.model_name, messages=messages, **self._common)
                return response.choices[0].message.content.strip()
            except openai.RateLimitError: await asyncio.sleep(5)
            except Exception as e: print(f"[Vision Async Error] {e}"); raise e


# ============================================================================
# 3. OLLAMA (LANGCHAIN) IMPLEMENTATIONS
# ============================================================================
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

def _make_ollama_client(model: str, temperature: float, port: int, **kwargs) -> ChatOllama:
    # Dynamically extract 'format' if passed, otherwise default to None (clean text)
    format_type = kwargs.pop("format", None)

    return ChatOllama(
        model=model,
        base_url=f"http://localhost:{port}",
        temperature=temperature,
        seed=42,
        top_p=0.95,
        top_k=20,
        repeat_penalty=1.05,
        num_predict=kwargs.pop("num_predict", 1536),
        format=format_type,  # <-- Now dynamically assigned
        reasoning=False,  # was think=False — correct param name per docs

        # --- ENABLE LOGPROBS NATIVELY ---
        logprobs=kwargs.pop("logprobs", True),
        top_logprobs=kwargs.pop("top_logprobs", 3), 
        **kwargs,
    )

class OllamaVeracityHandler(BaseStructuredHandler):
    def __init__(self, model_name=TEXT_MODEL_OLLAMA, temperature=0.0, port=OLLAMA_PORT):
        self.llm = _make_ollama_client(
            model_name, temperature, port, num_predict=1536, format="json", logprobs=True, top_logprobs=3
        ).with_structured_output(VerificationResult, method="json_mode", include_raw=True)

    def _parse(self, result: dict) -> dict:
        raw      = result["raw"]                              # AIMessage
        logprobs = raw.response_metadata.get("logprobs")     # dict → safe .get()
        return {"parsed": result["parsed"], "reasoning": None, "logprobs": logprobs}

    def invoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        while True:
            try: return self._parse(self.llm.invoke(prompt))
            except Exception as e:
                if "connection refused" in str(e).lower() or "timeout" in str(e).lower(): time.sleep(5)
                else: print(f"[Veracity Sync Error] Row {row_id} - {e}"); raise e

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        while True:
            try: return self._parse(await self.llm.ainvoke(prompt))
            except Exception as e:
                if "connection refused" in str(e).lower() or "timeout" in str(e).lower(): await asyncio.sleep(5)
                else: print(f"[Veracity Async Error] Row {row_id} - {e}"); raise e

class OllamaStanceHandler(BaseStructuredHandler):
    def __init__(self, model_name=TEXT_MODEL_OLLAMA, temperature=0.0, port=OLLAMA_PORT):
        self.llm = _make_ollama_client(
            model_name, temperature, port, num_predict=1536, format="json", logprobs=True, top_logprobs=3
        ).with_structured_output(StanceResult, method="json_mode", include_raw=True)

    def _parse(self, result: dict) -> dict:
        raw      = result["raw"]                              # AIMessage
        logprobs = raw.response_metadata.get("logprobs")     # dict → safe .get()
        return {"parsed": result["parsed"], "reasoning": None, "logprobs": logprobs}

    def invoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        while True:
            try: return self._parse(self.llm.invoke(prompt))
            except Exception as e:
                if "connection refused" in str(e).lower() or "timeout" in str(e).lower(): time.sleep(5)
                else: print(f"[Stance Sync Error] Row {row_id} - {e}"); raise e

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        while True:
            try: return self._parse(await self.llm.ainvoke(prompt))
            except Exception as e:
                if "connection refused" in str(e).lower() or "timeout" in str(e).lower(): await asyncio.sleep(5)
                else: print(f"[Stance Async Error] Row {row_id} - {e}"); raise e

class OllamaFollowUpHandler(BaseStructuredHandler):
    def __init__(self, model_name=TEXT_MODEL_OLLAMA, temperature=0.0, port=OLLAMA_PORT):
        self.llm = _make_ollama_client(
            model_name, temperature, port, num_predict=256, format="json", logprobs=True, top_logprobs=3
        ).with_structured_output(InformationCheckResult, method="json_mode", include_raw=True)

    def _parse(self, result: dict) -> dict:
        raw      = result["raw"]                              # AIMessage
        logprobs = raw.response_metadata.get("logprobs")     # dict → safe .get()
        return {"parsed": result["parsed"], "reasoning": None, "logprobs": logprobs}

    def invoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        while True:
            try: return self._parse(self.llm.invoke(prompt))
            except Exception as e:
                if "connection refused" in str(e).lower() or "timeout" in str(e).lower(): time.sleep(5)
                else: print(f"[FollowUp Sync Error] Row {row_id} - {e}"); raise e

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        while True:
            try: return self._parse(await self.llm.ainvoke(prompt))
            except Exception as e:
                if "connection refused" in str(e).lower() or "timeout" in str(e).lower(): await asyncio.sleep(5)
                else: print(f"[FollowUp Async Error] Row {row_id} - {e}"); raise e

class OllamaRobustLLMHandler(BaseTextHandler):
    def __init__(self, model_name=TEXT_MODEL_OLLAMA, temperature=0.0, port=OLLAMA_PORT):
        self.llm = _make_ollama_client(model_name, temperature, port, num_predict=2048)

    def invoke(self, prompt: str, row_id: str = "Unknown") -> str:
        while True:
            try: return self.llm.invoke(prompt).content.strip()
            except Exception as e:
                if "connection refused" in str(e).lower() or "timeout" in str(e).lower(): time.sleep(5)
                else: print(f"[Text Sync Error] Row {row_id} - {e}"); raise e

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> str:
        while True:
            try: return (await self.llm.ainvoke(prompt)).content.strip()
            except Exception as e:
                if "connection refused" in str(e).lower() or "timeout" in str(e).lower(): await asyncio.sleep(5)
                else: print(f"[Text Async Error] Row {row_id} - {e}"); raise e

def preprocess_image(image_path_or_b64: str, max_size: int = 1024) -> str:
    if image_path_or_b64.startswith("data:image"):
        header, data = image_path_or_b64.split(",", 1)
        img_bytes = base64.b64decode(data)
        img = Image.open(io.BytesIO(img_bytes))
    else:
        img = Image.open(image_path_or_b64)
    
    # Convert RGBA/P to RGB before saving as JPEG
    if img.mode in ("RGBA", "P", "LA"):
        img = img.convert("RGB")
    
    if max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.LANCZOS)
    
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    encoded = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{encoded}"

class OllamaRobustVisionHandler(BaseVisionHandler):
    def __init__(self, model_name=VISION_MODEL_OLLAMA, temperature=0.0, port=OLLAMA_PORT):
        self.llm = _make_ollama_client(model_name, temperature, port, num_predict=768)
    
    def _build_message(self, messages: list) -> list:
        lc_messages = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str): lc_messages.append(HumanMessage(content=content))
            elif isinstance(content, list):
                lc_content = []
                for block in content:
                    if block.get("type") == "text": lc_content.append({"type": "text", "text": block["text"]})
                    elif block.get("type") == "image_url":
                        url = block["image_url"]["url"]
                        url = preprocess_image(url, max_size=1024)  # <-- resize here
                        lc_content.append({"type": "image_url", "image_url": {"url": url}})
                lc_messages.append(HumanMessage(content=lc_content))
        return lc_messages

    def invoke(self, messages: list) -> str:
        max_retries = 3
        attempts = 0
        
        while attempts < max_retries:
            try: 
                result = self.llm.invoke(self._build_message(messages)).content.strip()
                
                # Catch the silent failure
                if not result:
                    print(f"[Vision Sync Warning] Model returned empty string. Retrying {attempts + 1}/{max_retries}...")
                    attempts += 1
                    time.sleep(2)
                    continue
                    
                return result
                
            except Exception as e:
                if "connection refused" in str(e).lower() or "timeout" in str(e).lower(): 
                    time.sleep(5)
                else: 
                    print(f"[Vision Sync Error] {e}")
                    raise e
                    
        return "ERROR: Vision model failed to generate a caption after multiple attempts."

    async def ainvoke(self, messages: list) -> str:
        max_retries = 3
        attempts = 0
        
        while attempts < max_retries:
            try: 
                response = await self.llm.ainvoke(self._build_message(messages))
                result = response.content.strip()
                
                # Catch the silent failure
                if not result:
                    print(f"[Vision Async Warning] Model returned empty string. Retrying {attempts + 1}/{max_retries}...")
                    attempts += 1
                    await asyncio.sleep(2)
                    continue
                    
                return result
                
            except Exception as e:
                if "connection refused" in str(e).lower() or "timeout" in str(e).lower(): 
                    await asyncio.sleep(5)
                else: 
                    print(f"[Vision Async Error] {e}")
                    raise e
                    
        return "ERROR: Vision model failed to generate a caption after multiple attempts."

# ============================================================================
# 4. EXPORTED WRAPPER CLASSES (The ones you actually import and use)
# ============================================================================

class VeracityLLMHandler:
    """Wrapper class that routes to the correct backend based on the BACKEND config."""
    def __init__(self, temperature=0.0):
        if BACKEND == "vllm":
            self._handler = VLLMVeracityHandler(temperature=temperature)
        else:
            self._handler = OllamaVeracityHandler(temperature=temperature)

    def invoke(self, prompt: str, row_id: str = "Unknown"): return self._handler.invoke(prompt, row_id)
    async def ainvoke(self, prompt: str, row_id: str = "Unknown"): return await self._handler.ainvoke(prompt, row_id)

class StanceLLMHandler:
    """Wrapper class that routes to the correct backend based on the BACKEND config."""
    def __init__(self, temperature=0.0):
        if BACKEND == "vllm":
            self._handler = VLLMStanceHandler(temperature=temperature)
        else:
            self._handler = OllamaStanceHandler(temperature=temperature)

    def invoke(self, prompt: str, row_id: str = "Unknown"): return self._handler.invoke(prompt, row_id)
    async def ainvoke(self, prompt: str, row_id: str = "Unknown"): return await self._handler.ainvoke(prompt, row_id)

class FollowUpLLMHandler:
    def __init__(self, temperature=0.0):
        if BACKEND == "vllm":
            self._handler = VLLMFollowUpHandler(temperature=temperature)
        else:
            self._handler = OllamaFollowUpHandler(temperature=temperature)

    def invoke(self, prompt: str, row_id: str = "Unknown"): return self._handler.invoke(prompt, row_id)
    async def ainvoke(self, prompt: str, row_id: str = "Unknown"): return await self._handler.ainvoke(prompt, row_id)

class RobustLLMHandler:
    def __init__(self, temperature=0.0):
        if BACKEND == "vllm":
            self._handler = VLLMRobustLLMHandler(temperature=temperature)
        else:
            self._handler = OllamaRobustLLMHandler(temperature=temperature)

    def invoke(self, prompt: str, row_id: str = "Unknown"): return self._handler.invoke(prompt, row_id)
    async def ainvoke(self, prompt: str, row_id: str = "Unknown"): return await self._handler.ainvoke(prompt, row_id)

class RobustVisionHandler:
    def __init__(self, temperature=0.0):
        if BACKEND == "vllm":
            self._handler = VLLMRobustVisionHandler(temperature=temperature)
        else:
            self._handler = OllamaRobustVisionHandler(temperature=temperature)

    def invoke(self, messages: list): return self._handler.invoke(messages)
    async def ainvoke(self, messages: list): return await self._handler.ainvoke(messages)