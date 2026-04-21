import pickle
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 1. Load Baseline (Lab 6) Artifacts
try:
    with open("eng_hindi_artifacts.pkl", "rb") as f:
        lab6_artifacts = pickle.load(f)
    lab6_history = lab6_artifacts["history"]
except FileNotFoundError:
    print("Error: Missing eng_hindi_artifacts.pkl from Lab 6.")
    exit()

try:
    with open("task2_results.json", "r") as f:
        lab6_results = json.load(f)
    lab6_bleu = lab6_results.get("bleu_score", "N/A")
except FileNotFoundError:
    print("Error: Missing task2_results.json from Lab 6.")
    lab6_bleu = "N/A"

# 2. Load Attention (Lab 7) Artifacts
try:
    with open("eng_hindi_attention_artifacts.pkl", "rb") as f:
        lab7_artifacts = pickle.load(f)
    lab7_history = lab7_artifacts["history"]
except FileNotFoundError:
    print("Error: Missing eng_hindi_attention_artifacts.pkl. Run training first.")
    exit()

# 3. Plot Comparisons Side-by-Side
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Loss Plot
ax1.plot(lab6_history["val_loss"], label="Lab 6: Baseline Val Loss", linestyle="--", color="blue")
ax1.plot(lab7_history["val_loss"], label="Lab 7: Attention Val Loss", linewidth=2, color="blue")
ax1.set_title("Validation Loss Comparison")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.legend()

# Accuracy Plot
ax2.plot(lab6_history["val_accuracy"], label="Lab 6: Baseline Val Acc", linestyle="--", color="orange")
ax2.plot(lab7_history["val_accuracy"], label="Lab 7: Attention Val Acc", linewidth=2, color="orange")
ax2.set_title("Validation Accuracy Comparison")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy")
ax2.legend()

fig.tight_layout()
fig.savefig("Lab7_Comparative_Metrics.png", dpi=150)
print("Saved comparative plot to Lab7_Comparative_Metrics.png")

# 4. Console Output for Report
print("\n--- METRICS FOR DOCUMENT SUBMISSION ---")
print(f"Lab 6 (Baseline) BLEU Score: {lab6_bleu}")
print("Lab 6 (Baseline) Final Val Loss:", lab6_history['val_loss'][-1])
print("Lab 7 (Attention) Final Val Loss:", lab7_history['val_loss'][-1])
print("---------------------------------------")