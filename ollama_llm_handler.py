import asyncio
from pydantic import BaseModel, Field
from typing import Literal
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage


OLLAMA_BASE_URL = "http://localhost:11435"
VISION_MODEL = "gemma3:27b-it-qat"
TEXT_MODEL = "gemma3:27b-it-qat"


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


def _make_client(model: str, temperature: float, **kwargs) -> ChatOllama:
    return ChatOllama(
        model=model,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        **kwargs,
    )


# --- HANDLER 1: VERACITY (STRUCTURED JSON) ---
class VeracityLLMHandler:
    def __init__(self, model_name=TEXT_MODEL, temperature=0.3):
        self.llm = _make_client(model_name, temperature).with_structured_output(
            VerificationResult
        )

    def _parse(self, result: VerificationResult) -> dict:
        return {
            "parsed": result,
            "reasoning": None,  # Ollama doesn't expose reasoning tokens
        }

    def invoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        try:
            result = self.llm.invoke(prompt)
            return self._parse(result)
        except Exception as e:
            print(f"[Veracity Sync Error] Row {row_id} - {e}")
            raise

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        try:
            result = await self.llm.ainvoke(prompt)
            return self._parse(result)
        except Exception as e:
            print(f"[Veracity Async Error] Row {row_id} - {e}")
            raise

class FollowUpLLMHandler:
    def __init__(self, model_name=TEXT_MODEL, temperature=0.3):
        self.llm = _make_client(model_name, temperature).with_structured_output(
            FollowUpResult
        )

    def _parse(self, result: FollowUpResult) -> dict:
        return {
            "parsed": result,
            "reasoning": None,  # Ollama doesn't expose reasoning tokens
        }

    def invoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        try:
            result = self.llm.invoke(prompt)
            return self._parse(result)
        except Exception as e:
            print(f"[Veracity Sync Error] Row {row_id} - {e}")
            raise

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> dict:
        try:
            result = await self.llm.ainvoke(prompt)
            return self._parse(result)
        except Exception as e:
            print(f"[Veracity Async Error] Row {row_id} - {e}")
            raise


# --- HANDLER 2: ROBUST TEXT (PLAIN TEXT) ---
class RobustLLMHandler:
    def __init__(self, model_name=TEXT_MODEL, temperature=0.3):
        self.llm = _make_client(model_name, temperature)

    def invoke(self, prompt: str, row_id: str = "Unknown") -> str:
        try:
            response = self.llm.invoke(prompt)
            return response.content.strip()
        except Exception as e:
            print(f"[Text Sync Error] Row {row_id} - {e}")
            raise

    async def ainvoke(self, prompt: str, row_id: str = "Unknown") -> str:
        try:
            response = await self.llm.ainvoke(prompt)
            return response.content.strip()
        except Exception as e:
            print(f"[Text Async Error] Row {row_id} - {e}")
            raise


# --- HANDLER 3: ROBUST VISION ---
class RobustVisionHandler:
    def __init__(self, model_name=VISION_MODEL, temperature=0.5):
        self.llm = _make_client(model_name, temperature)

    def _build_message(self, messages: list) -> list:
        """
        Converts OpenAI-style message dicts to LangChain HumanMessages.
        Supports text and image_url content blocks.
        """
        lc_messages = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                lc_messages.append(HumanMessage(content=content))
            elif isinstance(content, list):
                # Multi-modal: mix of text and image_url blocks
                lc_content = []
                for block in content:
                    if block.get("type") == "text":
                        lc_content.append({"type": "text", "text": block["text"]})
                    elif block.get("type") == "image_url":
                        url = block["image_url"]["url"]
                        if url.startswith("data:"):
                            # base64 encoded image
                            media_type, b64 = url.split(";base64,")
                            media_type = media_type.replace("data:", "")
                            lc_content.append({
                                "type": "image_url",
                                "image_url": {"url": url},
                            })
                        else:
                            lc_content.append({
                                "type": "image_url",
                                "image_url": {"url": url},
                            })
                lc_messages.append(HumanMessage(content=lc_content))
        return lc_messages

    def invoke(self, messages: list) -> str:
        try:
            lc_messages = self._build_message(messages)
            response = self.llm.invoke(lc_messages)
            return response.content.strip()
        except Exception as e:
            print(f"[Vision Sync Error] {e}")
            raise

    async def ainvoke(self, messages: list) -> str:
        try:
            lc_messages = self._build_message(messages)
            response = await self.llm.ainvoke(lc_messages)
            return response.content.strip()
        except Exception as e:
            print(f"[Vision Async Error] {e}")
            raise