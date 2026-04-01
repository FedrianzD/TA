import time
import os
from dotenv import load_dotenv
import groq as groq_sdk
from langchain_groq import ChatGroq
from pydantic import BaseModel
from typing import Literal

load_dotenv()
os.environ.pop('SSL_CERT_FILE', None)

# Define a custom exception to signal the main loop to stop entirely
class FatalRateLimitError(Exception):
    pass

class VerificationResult(BaseModel):
    label: Literal["Supported", "Refuted", "Not Enough Information"]
    explanation: str

class VeracityLLMHandler:
    def __init__(self, model_name, temperature=0.1):
        """Initializes the Groq LLM with structured output."""
        raw_llm = ChatGroq(
            model=model_name,
            api_key=os.getenv("GROQ_API"),
            temperature=temperature,
        )
        self.llm = raw_llm.with_structured_output(VerificationResult, method="json_schema")

    def invoke(self, prompt: str, row_id: str = "Unknown") -> VerificationResult:
        """Invokes the LLM and handles rate limits and JSON parsing failures."""
        while True:
            try:
                # 1. Standard Attempt
                result: VerificationResult = self.llm.invoke(prompt)
                return result

            except groq_sdk.RateLimitError as e:
                # 2. Rate Limit Handling
                retry_after = 60
                try:
                    retry_after = int(float(e.response.headers.get("retry-after", 60)))
                except Exception:
                    pass
                
                if retry_after > 300:
                    print(f"[Rate limit] Row {row_id} — retry-after {retry_after}s exceeds 5 minutes. Stopping.")
                    raise FatalRateLimitError(f"Rate limit retry too long: {retry_after}s")
                
                print(f"[Rate limit] Row {row_id} — retry-after {retry_after}s. Sleeping...")
                time.sleep(retry_after + 1)

            except Exception as e:
                # If it's not a rate limit, and we couldn't recover the JSON, raise the error to skip the row
                print(f"[LLM Error] Row {row_id} - {type(e).__name__}: {e}")
                raise e
            
class RobustLLMHandler:
    def __init__(self, model_name="openai/gpt-oss-120b", temperature=0.1):
        """Initializes the Groq LLM for standard, unstructured text output."""
        self.llm = ChatGroq(
            model=model_name,
            api_key=os.getenv("GROQ_API"),
            temperature=temperature,
        )

    def invoke(self, prompt, row_id: str = "Unknown") -> str:
        """Invokes the LLM and handles rate limits safely, returning a string."""
        while True:
            try:
                result = self.llm.invoke(prompt)
                return result.content.strip()

            except groq_sdk.RateLimitError as e:
                retry_after = 60
                try:
                    retry_after = int(float(e.response.headers.get("retry-after", 60)))
                except Exception:
                    pass
                
                if retry_after > 300:
                    print(f"[Rate limit] Normal LLM — retry-after {retry_after}s exceeds 5 minutes. Stopping.")
                    raise FatalRateLimitError(f"Rate limit retry too long: {retry_after}s")
                
                print(f"[Rate limit] Normal LLM — retry-after {retry_after}s. Sleeping...")
                time.sleep(retry_after + 1)
                
            except Exception as e:
                print(f"[Text LLM Error] Row {row_id} - {type(e).__name__}: {e}")
                raise e

class RobustVisionHandler:
    def __init__(self, model_name="meta-llama/llama-4-scout-17b-16e-instruct", temperature=0.1):
        """Initializes the Groq LLM for standard text/vision generation."""
        self.llm = ChatGroq(
            model=model_name,
            api_key=os.getenv("GROQ_API"),
            temperature=temperature,
        )

    def invoke(self, messages: list) -> str:
        """Invokes the vision LLM and handles rate limits."""
        while True:
            try:
                # Standard invoke for plain text
                result = self.llm.invoke(messages)
                return result.content.strip()

            except groq_sdk.RateLimitError as e:
                # Rate Limit Handling
                retry_after = 60
                try:
                    retry_after = int(float(e.response.headers.get("retry-after", 60)))
                except Exception:
                    pass
                
                if retry_after > 300:
                    print(f"[Rate limit] Vision generation — retry-after {retry_after}s exceeds 5 minutes. Stopping.")
                    raise FatalRateLimitError(f"Rate limit retry too long: {retry_after}s")
                
                print(f"[Rate limit] Vision generation — retry-after {retry_after}s. Sleeping...")
                time.sleep(retry_after + 1)
                
            except Exception as e:
                # For vision, if it's not a rate limit, just print and return empty string to skip safely
                print(f"[Vision LLM Error] {type(e).__name__}: {e}")
                return ""