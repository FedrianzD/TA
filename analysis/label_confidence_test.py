import asyncio
import json
import math
import os
import sys

# This script lives in analysis/ but imports pipeline modules from ../src
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from llm_factory import VeracityLLMHandler



llm = VeracityLLMHandler()


def find_label_confidence(logprobs: list, target_label: str) -> float | None:
    """
    Scan the logprobs token list and find the confidence of a target label,
    handling multi-token splits.
    
    logprobs: list of Logprob objects from response_metadata["logprobs"]
    target_label: the string you want to find, e.g. "vegetable"
    """
    tokens = [entry.token for entry in logprobs]
    lps    = [entry.logprob for entry in logprobs]
    
    target = target_label.lower()
    
    for i, token in enumerate(tokens):
        accumulated = token.lower().strip('"')
        log_sum = lps[i]
        
        if accumulated == target:
            return math.exp(log_sum)
        
        # Try extending with subsequent tokens
        for j in range(i + 1, min(i + 5, len(tokens))):
            accumulated += tokens[j].lower().strip('"')
            log_sum += lps[j]
            if accumulated == target:
                return math.exp(log_sum)
    
    return None

async def check_fruit_veg_herb(input_item: str):
    messages = [
        {"role": "system", "content": "Output a JSON object with exactly two keys:\n"
        "- 'explanation': one concise sentence in Indonesian explaining the reasoning, explicitly stating whether the issue is contradiction, context mismatch, or misleading generalization.\n"
        "- 'label': one of 'Supported', 'Refuted', or 'Not Enough Information'\n"},
        {"role": "user", "content": f"The sun rises in the north."}
    ]

    response = await llm.ainvoke(messages)


    parsed   = response["parsed"]
    logprobs = response["logprobs"]

    return response.keys(), parsed, logprobs

async def main():
    print("=" * 70)
    print("Running Multi-Class Evaluation with Confidence Metric Processing")
    print("=" * 70)
    
    # Scenario A: Culinary vs Botanical edge case
    keys, parsed, logprobs = await check_fruit_veg_herb("Tomato")
    print(f"\n[Keys in response]: {keys}")
    print("\n[Result for Tomato]:")
    print(parsed)
    logprobs_serializable = (
    [entry.model_dump() for entry in logprobs] if logprobs else None
    )
    print(f"\n[Logprobs for Tomato]: {json.dumps(logprobs_serializable, indent=2)}")
    print(f"\n[Confidence for 'vegetable']: {find_label_confidence(logprobs, 'Not Enough Information')}")
if __name__ == "__main__":
    asyncio.run(main())