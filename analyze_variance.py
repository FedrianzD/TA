import pandas as pd
from pathlib import Path
from collections import Counter

# ==============================================================================
# 1. CONFIGURATION
# Set this to the specific Timestamp folder you want to analyze
# Example: "data/corag/Qwen 3.5 35B/dev_set/content/20260420_021407"
# ==============================================================================
TIMESTAMP_DIR = Path("data/corag/Qwen 3.5 35B/dev_set/content/20260421_021454")

# The specific file name you are looking for inside the run-1, run-2 folders
TARGET_FILENAME = "corag_results_top_5_steps_6.csv"

def find_flickering_rows():
    if not TIMESTAMP_DIR.exists():
        print(f"❌ Error: Directory '{TIMESTAMP_DIR}' does not exist.")
        return

    all_runs_data = []

    # 2. Load the predictions from all run folders
    for run_folder in sorted(TIMESTAMP_DIR.glob("run-*")):
        file_path = run_folder / TARGET_FILENAME
        if file_path.exists():
            df = pd.read_csv(file_path)
            
            # Keep only the essential columns for comparison
            # (We keep 'text_claim' and 'binary_label' for context)
            df_subset = df[['id', 'pred_label', 'text_claim', 'binary_label']].copy()
            df_subset['run_name'] = run_folder.name
            all_runs_data.append(df_subset)
        else:
            print(f"⚠️ Warning: {TARGET_FILENAME} not found in {run_folder.name}")

    if not all_runs_data:
        print("❌ No data found. Check your paths.")
        return

    # 3. Combine all runs into a single DataFrame
    combined_df = pd.concat(all_runs_data, ignore_index=True)

    # 4. Group by 'id' and analyze the predictions
    flicker_analysis = []
    grouped = combined_df.groupby('id')
    
    for claim_id, group in grouped:
        predictions = group['pred_label'].tolist()
        unique_preds = set(predictions)

        # If there is more than 1 unique prediction, it's a flickering row!
        if len(unique_preds) > 1:
            # Grab the context (true label and text are identical across runs)
            claim_text = group['text_claim'].iloc[0]
            true_label = group['binary_label'].iloc[0]

            # Count how many times each label was predicted
            # Result looks like: {'Supported': 3, 'Refuted': 2}
            pred_counts = dict(Counter(predictions))

            flicker_analysis.append({
                'ID': claim_id,
                'True Label': true_label,
                'Vote Split': str(pred_counts),
                'Claim Text': claim_text
            })

    # 5. Format and Output the Results
    if flicker_analysis:
        flicker_df = pd.DataFrame(flicker_analysis)
        
        print("\n" + "="*80)
        print(f" 🚨 Found {len(flicker_df)} Flickering Rows out of {len(grouped)} total claims 🚨".center(80))
        print("="*80 + "\n")

        # Print a quick summary to the console
        for index, row in flicker_df.iterrows():
            print(f"ID: {row['ID']} | True Label: {row['True Label']} | Split: {row['Vote Split']}")
            
            # Print just the first 100 characters of the claim so the terminal doesn't flood
            short_claim = str(row['Claim Text']).replace('\n', ' ')[:100]
            print(f"Claim: {short_claim}...\n" + "-"*80)

        # Save to CSV for your deep-dive investigation
        output_file = TIMESTAMP_DIR / "flickering_rows_report.csv"
        flicker_df.to_csv(output_file, index=False)
        print(f"\n✅ Saved full details to: {output_file}")
        print("💡 Tip: Open this CSV, copy the ID, and check the 'json_artifacts' folder to see what evidence confused the model!")
        
    else:
        print("\n🎯 Incredible! Zero flickering rows found. The model was 100% consistent across all runs.")

if __name__ == "__main__":
    find_flickering_rows()