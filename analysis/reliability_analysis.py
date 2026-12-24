import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from statsmodels.stats.contingency_tables import mcnemar

RNG_SEED = 42
N_BOOT = 1000
LABELS = ["Supported", "Refuted"]

df_corag = pd.read_csv("results/corag_dynamic_test_predictions.csv")
df_naive = pd.read_csv("results/naive_scenario1_test_predictions.csv")

merged_df = pd.merge(
    df_corag[["id", "binary_label", "corag_pred_dynamic"]],
    df_naive[["id", "naive_pred"]],
    on="id",
    how="inner",
)

merged_df["corag_correct"] = merged_df["corag_pred_dynamic"] == merged_df["binary_label"]
merged_df["naive_correct"] = merged_df["naive_pred"] == merged_df["binary_label"]

y_true = merged_df["binary_label"].to_numpy()
corag_pred = merged_df["corag_pred_dynamic"].to_numpy()
naive_pred = merged_df["naive_pred"].to_numpy()
n = len(merged_df)

print(f"Merged test set size: n = {n}\n")


def macro_f1(yt, yp):
    return f1_score(yt, yp, labels=LABELS, average="macro", zero_division=0)


def accuracy(yt, yp):
    return float(np.mean(yt == yp))


# ---------------------------------------------------------------
# 1. Bootstrap 95% CI (n_boot=1000) over the test-set predictions
# ---------------------------------------------------------------
rng = np.random.default_rng(RNG_SEED)

boot = {
    "corag_f1": np.empty(N_BOOT),
    "naive_f1": np.empty(N_BOOT),
    "corag_acc": np.empty(N_BOOT),
    "naive_acc": np.empty(N_BOOT),
}

for i in range(N_BOOT):
    idx = rng.integers(0, n, n)
    yt = y_true[idx]
    cp = corag_pred[idx]
    np_ = naive_pred[idx]
    boot["corag_f1"][i] = macro_f1(yt, cp)
    boot["naive_f1"][i] = macro_f1(yt, np_)
    boot["corag_acc"][i] = accuracy(yt, cp)
    boot["naive_acc"][i] = accuracy(yt, np_)


def ci95(arr):
    return np.percentile(arr, 2.5), np.percentile(arr, 97.5)


print("=== Bootstrap 95% CI (n_boot=1000, resample size = test set) ===")
print(f"Adapted CoRAG Macro F1 : point={macro_f1(y_true, corag_pred):.4f}  "
      f"95% CI=({ci95(boot['corag_f1'])[0]:.4f}, {ci95(boot['corag_f1'])[1]:.4f})")
print(f"Naïve RAG Macro F1    : point={macro_f1(y_true, naive_pred):.4f}  "
      f"95% CI=({ci95(boot['naive_f1'])[0]:.4f}, {ci95(boot['naive_f1'])[1]:.4f})")
print(f"Adapted CoRAG Accuracy : point={accuracy(y_true, corag_pred):.4f}  "
      f"95% CI=({ci95(boot['corag_acc'])[0]:.4f}, {ci95(boot['corag_acc'])[1]:.4f})")
print(f"Naïve RAG Accuracy    : point={accuracy(y_true, naive_pred):.4f}  "
      f"95% CI=({ci95(boot['naive_acc'])[0]:.4f}, {ci95(boot['naive_acc'])[1]:.4f})")

f1_lo, f1_hi = ci95(boot["naive_f1"])
f1_lo2, f1_hi2 = ci95(boot["corag_f1"])
acc_lo, acc_hi = ci95(boot["naive_acc"])
acc_lo2, acc_hi2 = ci95(boot["corag_acc"])
f1_overlap = not (f1_hi < f1_lo2 or f1_hi2 < f1_lo)
acc_overlap = not (acc_hi < acc_lo2 or acc_hi2 < acc_lo)
print(f"\nMacro F1 CIs overlap: {f1_overlap}")
print(f"Accuracy CIs overlap: {acc_overlap}")

# ---------------------------------------------------------------
# 2. McNemar's test
# ---------------------------------------------------------------
a = int(((merged_df["naive_correct"]) & (merged_df["corag_correct"])).sum())
b = int(((merged_df["naive_correct"]) & (~merged_df["corag_correct"])).sum())
c = int(((~merged_df["naive_correct"]) & (merged_df["corag_correct"])).sum())
d = int(((~merged_df["naive_correct"]) & (~merged_df["corag_correct"])).sum())

contingency_table = [[a, b], [c, d]]
result = mcnemar(contingency_table, exact=False, correction=True)

print("\n=== Contingency Table ===")
print(f"Both Correct (a): {a}")
print(f"Naïve Correct / CoRAG Wrong (b): {b}")
print(f"CoRAG Correct / Naïve Wrong (c): {c}")
print(f"Both Wrong (d): {d}")

print("\n=== McNemar's Test ===")
print(f"Statistic: {result.statistic:.4f}")
print(f"P-value: {result.pvalue:.4e}")

# ---------------------------------------------------------------
# 3. Cohen's h (effect size for the accuracy difference)
# ---------------------------------------------------------------
p_corag = accuracy(y_true, corag_pred)
p_naive = accuracy(y_true, naive_pred)


def cohens_h(p1, p2):
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))


h = cohens_h(p_corag, p_naive)

print("\n=== Cohen's h (Accuracy: Adapted CoRAG vs Naïve RAG) ===")
print(f"Adapted CoRAG Accuracy: {p_corag:.4f}")
print(f"Naïve RAG Accuracy   : {p_naive:.4f}")
print(f"Cohen's h: {h:.4f}")

abs_h = abs(h)
if abs_h < 0.2:
    magnitude = "negligible"
elif abs_h < 0.5:
    magnitude = "small"
elif abs_h < 0.8:
    magnitude = "medium"
else:
    magnitude = "large"
print(f"Effect size magnitude: {magnitude}")
