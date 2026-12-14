from pathlib import Path
from matplotlib.patches import Rectangle

import pandas as pd
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parents[1]
results_path = project_root / "visualizations" / "data" / "presentation_results.csv"

# Change to "default" to plot the other learning-rate setting.
LEARNING_RATE = "low"
if LEARNING_RATE not in {"low", "default"}:
    raise ValueError('LEARNING_RATE must be "low" or "default".')

results = pd.read_csv(results_path)

finetuned = results.loc[
    results["learning_rate_setting"] == LEARNING_RATE
].copy()

language_names = {
    "en": "English",
    "eo": "Esperanto",
    "es": "Spanish",
    "hmn": "Hmong",
    "ig": "Igbo",
    "la": "Latin",
    "nl": "Dutch",
    "zh": "Chinese",
}

baseline = results.loc[
    results["model"] == "gemma-3-12b"
].copy()

baseline["testing_language"] = (
    baseline["dataset"].str.removeprefix("gsm8k-").map(language_names)
)

baseline_accuracy = baseline.set_index("testing_language")["accuracy"]


finetuned["training_language"] = (
    finetuned["model"]
    .str.removeprefix("gemma-3-12b-ft-")
    .str.removesuffix("-lr5e-5").map(language_names)
)

finetuned["testing_language"] = (
    finetuned["dataset"].str.removeprefix("gsm8k-").map(language_names)
)

accuracy_matrix = finetuned.pivot(
    index="training_language",
    columns="testing_language",
    values="accuracy",
)

change_matrix = accuracy_matrix.subtract(
    baseline_accuracy,
    axis="columns",
) * 100

#Drawing the heat map
fig, ax = plt.subplots(figsize=(13, 10))

heatmap = ax.imshow(
    change_matrix,
    cmap="RdBu",
    vmin=-35,
    vmax=35,
)

for row, training_language in enumerate(change_matrix.index):
    col = change_matrix.columns.get_loc(training_language)

    outline = Rectangle(
        (col - 0.5, row - 0.5),
        width=1,
        height=1,
        fill=False,
        edgecolor="black",
        linewidth=2,
    )

    ax.add_patch(outline)


ax.set_xticks(
    range(len(change_matrix.columns)),
    labels=change_matrix.columns,
)
ax.set_yticks(
    range(len(change_matrix.index)),
    labels=change_matrix.index,
)

ax.set_xlabel("Testing language", fontsize=16, fontweight="bold", labelpad=12)
ax.set_ylabel("Fine-tuning language", fontsize=16, fontweight="bold", labelpad=12)
ax.set_title(
    f"Accuracy Change After Fine-Tuning ({LEARNING_RATE.title()} Learning Rate)",
    fontsize=20,
    fontweight="bold",
    pad=20,
)
ax.tick_params(axis="both", labelsize=12)
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

colorbar = fig.colorbar(
    heatmap,
    ax=ax,
)
colorbar.set_label(
    "Accuracy change (percentage points)",
    fontsize=14,
    fontweight="bold",
    labelpad=12,
)
colorbar.ax.tick_params(labelsize=12)

for row in range(len(change_matrix.index)):
    for col in range(len(change_matrix.columns)):
        value = change_matrix.iloc[row, col]

        ax.text(
            col,
            row,
            f"{value:+.1f}",
            ha="center",
            va="center",
            color="white" if abs(value) >= 20 else "black",
            fontsize=12,
        )

plt.show()
