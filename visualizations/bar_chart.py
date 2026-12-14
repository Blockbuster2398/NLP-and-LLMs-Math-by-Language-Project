from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parents[1]
results_path = project_root / "visualizations" / "data" / "presentation_results.csv"

results = pd.read_csv(results_path)

baseline = results.loc[
    results["model"] == "gemma-3-12b"
].copy()

baseline["accuracy_percent"] = baseline["accuracy"] * 100
baseline = baseline.sort_values("accuracy_percent", ascending=False)

language_names = {
    "gsm8k-en": "English",
    "gsm8k-eo": "Esperanto",
    "gsm8k-es": "Spanish",
    "gsm8k-hmn": "Hmong",
    "gsm8k-ig": "Igbo",
    "gsm8k-la": "Latin",
    "gsm8k-nl": "Dutch",
    "gsm8k-zh": "Chinese",
}

baseline["language"] = baseline["dataset"].map(language_names)


fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    baseline["language"],
    baseline["accuracy_percent"],
    color="#2478B4",
)

ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=11)

ax.set_title(
    "Gemma 3 12B: Accuracy Before Fine-Tuning",
    fontsize=15,
    pad=15,
)
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_ylim(0, 100)
ax.tick_params(axis="both", labelsize=11)

ax.set_axisbelow(True)
ax.grid(axis="y", alpha=0.2)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout(rect=(0, 0.05, 1, 1))
plt.show()
