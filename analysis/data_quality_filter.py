import json
import os
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate


class DataQualityCheck(BaseModel):
    is_fact_checker_report: bool = Field(
        description=(
            "True if the content is written by a fact-checker debunking or confirming a claim "
            "(keywords: 'informasi ini salah', 'hasil penelusuran', 'hoax'). "
            "False if it is a raw claim or news article."
        )
    )


llm = ChatOllama(
    model="qwen3.5:35b",
    temperature=0.0,
    reasoning=False,
).with_structured_output(DataQualityCheck)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a data quality filter for a machine learning dataset of claims.

We want RAW claims and news articles only.

Flag as True (bad data) if the content:
- Is written by a fact-checker debunking or verifying a claim
- Contains phrases like "Berdasarkan penelusuran", "informasi ini salah", "Artikel ini hoax"
- Reads as a correction or verification of another claim

Flag as False (good data) if the content:
- Is a raw claim, rumor, or news article
- Does not contain fact-checking language

When in doubt, flag as True.

You MUST respond with only a JSON object in this exact format:
{{"is_fact_checker_report": true}}
or
{{"is_fact_checker_report": false}}"""),
    ("human", "Title: {title}\nContent: {content}"),
])

chain = prompt | llm


def analyze(data: dict) -> DataQualityCheck:
    content = data.get("content") or ""
    title = data.get("title") or ""

    if not content and not title:
        raise ValueError("Both title and content are empty or missing")

    return chain.invoke({
        "title": title,
        "content": content,
    })


# --- RESUME LOGIC ---

flagged_data_to_review = []
clean_data = []
failed_items = []
processed_ids = set()

if os.path.exists("flagged_for_review.json"):
    with open("flagged_for_review.json", "r", encoding="utf-8") as f:
        flagged_data_to_review = json.load(f)
        processed_ids.update(
            item["id"] for item in flagged_data_to_review if "id" in item
        )

if os.path.exists("clean_dataset.json"):
    with open("clean_dataset.json", "r", encoding="utf-8") as f:
        clean_data = json.load(f)
        processed_ids.update(
            item["id"] for item in clean_data if "id" in item
        )

with open("data/json/clean_dataset.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total items:     {len(data)}")
print(f"Already done:    {len(processed_ids)}")
print(f"Remaining:       {len(data) - len(processed_ids)}\n")

# --- MAIN LOOP ---

SAVE_EVERY = 10

processed_count = 0

try:
    for item in data:
        if "id" not in item:
            print(f"Skipping item with no ID: {item.get('title', '???')}")
            failed_items.append(item)
            continue

        item_id = item["id"]

        if item_id in processed_ids:
            continue

        print(f"Processing ID: {item_id}...")

        try:
            result = analyze(item)

            processed_item = item.copy()
            processed_item["is_fact_checker_report"] = result.is_fact_checker_report

            if result.is_fact_checker_report:
                flagged_data_to_review.append(processed_item)
            else:
                clean_data.append(processed_item)

        except Exception as e:
            print(f"Error on ID {item_id}: {e}")
            failed_item = item.copy()
            failed_item["error_reason"] = str(e)
            failed_items.append(failed_item)

        processed_count += 1
        if processed_count % SAVE_EVERY == 0:
            with open("flagged_for_review.json", "w", encoding="utf-8") as f:
                json.dump(flagged_data_to_review, f, indent=4, ensure_ascii=False)
            with open("clean_dataset.json", "w", encoding="utf-8") as f:
                json.dump(clean_data, f, indent=4, ensure_ascii=False)
            print(f"  Progress saved ({processed_count} items processed)")

except KeyboardInterrupt:
    print("\nPaused by user. Saving progress...")

finally:
    print("\nSaving files...")

    with open("flagged_for_review.json", "w", encoding="utf-8") as f:
        json.dump(flagged_data_to_review, f, indent=4, ensure_ascii=False)

    with open("clean_dataset.json", "w", encoding="utf-8") as f:
        json.dump(clean_data, f, indent=4, ensure_ascii=False)

    if failed_items:
        with open("failed_items.json", "w", encoding="utf-8") as f:
            json.dump(failed_items, f, indent=4, ensure_ascii=False)

    print(f"Flagged: {len(flagged_data_to_review)}")
    print(f"Clean:   {len(clean_data)}")
    if failed_items:
        print(f"Failed:  {len(failed_items)}")