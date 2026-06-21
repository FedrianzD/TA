import json


# with open("data/naive/Qwen 3.5 35B Ollama/dev_set/final_run_2/json_artifacts_dev_scenario_2_top_5/13.json") as f:
#     data = json.load(f)

# print(data["prompt_used"])

with open("data/corag_ablation/Qwen 3.5 35B Ollama/dev_set/final_run_2/json_artifacts_top_5_steps_5/22.json") as f:
    data = json.load(f)

print(data["llm_logs"][-1]['prompt'])