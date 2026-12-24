from matplotlib import pyplot as plt
import seaborn as sns
import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings
import torch
from langchain_chroma import Chroma
from tqdm.auto import tqdm


# --- Embeddings (Only need to load this once) ---
_encode_kwargs = {'normalize_embeddings': True, 'batch_size': 32}
_model_kwargs = {'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
embeddings = HuggingFaceEmbeddings(
    model_name='intfloat/multilingual-e5-large-instruct',
    model_kwargs=_model_kwargs,
    encode_kwargs=_encode_kwargs,
    cache_folder="hf_cache",
)

# Load Dataset
df = pd.read_csv('data/dev_set.csv') 
total_claims = len(df)

# --- NEW: Define Vector Stores AND their specific Top-K lists ---
vector_stores_to_test = {
    "Chunk_1000": {
        "path": "./vector_store_chroma_1000",
        "top_k_list": [1, 3, 5, 7]   # Lower K because chunks are bigger
    },
    "Chunk_500": {
        "path": "./vector_store_chroma_500",
        "top_k_list": [2, 6, 10, 14]  # Higher K because chunks are smaller
    }
}

final_results = []

# --- OUTER LOOP: Iterate over Vector Stores ---
for vs_name, vs_config in vector_stores_to_test.items():
    vs_path = vs_config["path"]
    top_k_values = vs_config["top_k_list"]
    
    print(f"\n{'='*60}")
    print(f"EVALUATING: {vs_name} (Testing K-values: {top_k_values})")
    print(f"{'='*60}")
    
    # 1. Load the specific vector store
    vector_store = Chroma(
        persist_directory=vs_path,
        embedding_function=embeddings,
    )

    # 2. Recalculate Ground Truth Chunk counts
    print(f"Pre-calculating Ground Truth Chunk counts for {vs_name}...")
    all_metadata = vector_store._collection.get(include=['metadatas'])['metadatas']
    gt_chunk_map = pd.DataFrame(all_metadata)['original_id'].astype(str).str.strip().value_counts().to_dict()
    print(f"Map created for {len(gt_chunk_map)} unique documents.\n")

    # --- INNER LOOP: Iterate over THIS database's specific Top-K values ---
    for current_top_k in top_k_values:
        successful_recalls = 0
        total_chunk_recall = 0.0
        total_precision = 0.0
        total_mrr = 0.0
        
        for index, row in tqdm(df.iterrows(), total=total_claims, desc=f"{vs_name} k={current_top_k}"):
            text_claim = str(row['title']) + " " + str(row['content'])
            claim_id = str(row['id']).strip() 

            # --- EXECUTE TEXT-ONLY RETRIEVAL ---
            query = f"Instruct: Retrieve evidence helpful to verify the claim.\n\nQuery:\n{text_claim}"
            docs = vector_store.similarity_search(query, k=current_top_k)

            # --- RETRIEVAL METRICS CALCULATION ---
            retrieved_docs = [str(doc.metadata.get("original_id", "")).strip() for doc in docs]
            
            if retrieved_docs:
                # Chunk-Level Recall
                total_gt_chunks = gt_chunk_map.get(claim_id, 1) 
                found_gt_chunks = retrieved_docs.count(claim_id)
                successful_recalls += min(found_gt_chunks, 1)
                
                row_chunk_recall = min(found_gt_chunks / total_gt_chunks, 1.0)
                total_chunk_recall += row_chunk_recall

                # MRR CALCULATION
                reciprocal_rank = 0.0
                for rank, doc_id in enumerate(retrieved_docs, start=1):
                    if doc_id == claim_id:
                        reciprocal_rank = 1.0 / rank
                        break 
                total_mrr += reciprocal_rank

                row_precision = found_gt_chunks / current_top_k
                total_precision += row_precision

        # --- STORE FINAL METRICS ---
        avg_hit = successful_recalls / total_claims if total_claims else 0.0
        avg_recall = total_chunk_recall / total_claims if total_claims else 0.0
        avg_precision = total_precision / total_claims if total_claims else 0.0
        avg_mrr = total_mrr / total_claims if total_claims else 0.0

        # Calculate Avg F1 Score safely
        if (avg_precision + avg_recall) > 0:
            avg_f1 = 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall)
        else:
            avg_f1 = 0.0
        
        if vs_name == "Chunk_1000":
            chunk_size = 1000
        else:
            chunk_size = 500
        
        final_results.append({
            "Vector Store": vs_name,
            "Chunk_Size": chunk_size,
            "Top-K": current_top_k,
            "Avg Hit": round(avg_hit, 4),
            "Avg Recall": round(avg_recall, 4),
            "Avg Precision": round(avg_precision, 4),
            "Avg F1": round(avg_f1, 4),  # New column added here
            "Avg MRR": round(avg_mrr, 4)
        })

# --- FINAL RESULTS DATAFRAME ---
print("\n" + "="*75)
print("FINAL COMPARISON RESULTS")
print("="*75)
results_df = pd.DataFrame(final_results)
results_df["char_count"] = results_df["Chunk_Size"] * results_df["Top-K"]

# --- NEW: Compute BOTH Absolute Incremental Gain and Cumulative Baseline Return ---
processed_groups = []
for chunk_size, group in results_df.groupby("Chunk_Size"):
    # Sort chronologically by continuous character footprint budget
    group = group.sort_values(by="char_count").copy()
    
    # Static anchors for Cumulative metrics calculation
    anchor_mrr = group.iloc[0]['Avg MRR']
    anchor_chars = group.iloc[0]['char_count']
    
    abs_gains = []
    inc_efficiencies = []
    cum_gains = []
    cum_efficiencies = []
    
    last_inc_idx = 0  # Dynamic pointer tracker for localized step-back logic
    
    for i in range(len(group)):
        current_mrr = group.iloc[i]['Avg MRR']
        current_chars = group.iloc[i]['char_count']
        
        if i == 0:
            abs_gains.append(0.0)
            inc_efficiencies.append(0.0)
            cum_gains.append(0.0)
            cum_efficiencies.append(0.0)
        else:
            # 1. Cumulative Logic (always measures against absolute first entry)
            cum_delta_mrr = current_mrr - anchor_mrr
            cum_delta_chars = current_chars - anchor_chars
            cum_gains.append(round(cum_delta_mrr, 4))
            cum_efficiencies.append(round((cum_delta_mrr / cum_delta_chars) * 1000, 5))
            
            # 2. Incremental Logic (compares against last observed active increase)
            base_mrr = group.iloc[last_inc_idx]['Avg MRR']
            if current_mrr > base_mrr:
                delta_mrr = current_mrr - base_mrr
                delta_chars = current_chars - group.iloc[last_inc_idx]['char_count']
                abs_gains.append(round(delta_mrr, 4))
                inc_efficiencies.append(round((delta_mrr / delta_chars) * 1000, 5))
                last_inc_idx = i  # Update baseline position
            else:
                abs_gains.append(0.0)
                inc_efficiencies.append(0.0)
                
    group["Absolute MRR Gain"] = abs_gains
    group["Incremental Efficiency Rate"] = inc_efficiencies
    group["Cumulative MRR Gain"] = cum_gains
    group["Cumulative Efficiency Rate"] = cum_efficiencies
    processed_groups.append(group)

# Re-combine processed metrics
results_df = pd.concat(processed_groups)

# --- FINAL RESULTS DATAFRAME OUTPUT ---
print("\n" + "="*115)
print("FINAL COMPARISON RESULTS (WITH ALL CHARACTER METRICS)")
print("="*115)
results_df = results_df.sort_values(by=["Avg MRR", 'Avg Hit', "Avg Precision"], ascending=[False, False, False])

# Configure Pandas output to show all columns beautifully
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
print(results_df.to_string(index=False))


# --- SEABORN VISUALIZATION GENERATION ---
df = results_df.copy()
df = df.sort_values(by="char_count").reset_index(drop=True)

# Set standard whitegrid style
sns.set_theme(style="whitegrid")

bbox_props = dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.85)

# ---------------------------------------------------------------------------
# PLOT 1: MRR Curve
# ---------------------------------------------------------------------------
fig1, ax1 = plt.subplots(figsize=(10, 7))

sns.lineplot(
    ax=ax1, data=df, x="char_count", y="Avg MRR", hue="Chunk_Size", style="Chunk_Size",
    markers=True, dashes=False, palette="Set1", linewidth=2.5, markersize=8
)
ax1.set_title("Mean Reciprocal Rank (MRR) vs. Character Count\n", fontsize=12, fontweight='bold', pad=12)
ax1.set_xlabel("Total Character Count (Chunk Size × Top-K)", fontsize=11)
ax1.set_ylabel("Avg MRR Score", fontsize=11)
ax1.get_legend().set_title("Configuration")
ax1.set_ylim(0.742, 0.788)

for idx, row in df.iterrows():
    if row['Chunk_Size'] == 1000:
        xy_text_offset = (0, 20)
        v_align = 'bottom'
    else:
        xy_text_offset = (0, -20)
        v_align = 'top'

    ax1.annotate(
        f"K={row['Top-K']}\n({row['Avg MRR']:.4f})", (row['char_count'], row['Avg MRR']),
        textcoords="offset points", xytext=xy_text_offset,
        ha='center', va=v_align, fontsize=8.5, fontweight='bold', bbox=bbox_props
    )

plt.tight_layout()
plt.savefig("results/mrr_comparison.png", dpi=300)
plt.close()

# ---------------------------------------------------------------------------
# PLOT 2: F1 Score Curve
# ---------------------------------------------------------------------------
fig2, ax2 = plt.subplots(figsize=(10, 7))

sns.lineplot(
    ax=ax2, data=df, x="char_count", y="Avg F1", hue="Chunk_Size", style="Chunk_Size",
    markers=True, dashes=False, palette="Set1", linewidth=2.5, markersize=8
)
ax2.set_title("F1 Score vs. Character Count\n", fontsize=12, fontweight='bold', pad=12)
ax2.set_xlabel("Total Character Count (Chunk Size × Top-K)", fontsize=11)
ax2.set_ylabel("Avg F1 Score", fontsize=11)
ax2.get_legend().set_title("Configuration")
ax2.set_ylim(0.160, 0.560)

for idx, row in df.iterrows():
    if row['Chunk_Size'] == 1000:
        xy_text_offset = (0, 10)
        v_align = 'bottom'
    else:
        xy_text_offset = (0, -10)
        v_align = 'top'

    ax2.annotate(
        f"K={row['Top-K']}\n({row['Avg F1']:.4f})", (row['char_count'], row['Avg F1']),
        textcoords="offset points", xytext=xy_text_offset,
        ha='center', va=v_align, fontsize=8.5, fontweight='bold', bbox=bbox_props
    )

plt.tight_layout()
plt.savefig("results/f1_comparison.png", dpi=300)
plt.close()