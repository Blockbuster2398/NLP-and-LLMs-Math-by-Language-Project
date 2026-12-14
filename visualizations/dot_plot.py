from pathlib import Path

import pandas as pd


LANGUAGE_NAMES = {
    "en": "English",
    "eo": "Esperanto",
    "es": "Spanish",
    "hmn": "Hmong",
    "ig": "Igbo",
    "la": "Latin",
    "nl": "Dutch",
    "zh": "Chinese",
}


def calculate_transfer(results):
    #Calculate average accuracy amont 7 other languages
    baseline = results.loc[
        results["learning_rate_setting"] == "baseline"
    ].set_index("dataset")["accuracy"]

    finetuned = results.loc[
        results["learning_rate_setting"].isin(["default", "low"])
    ].copy()

    finetuned["training_language"] = (
        finetuned["model"]
        .str.removeprefix("gemma-3-12b-ft-")
        .str.removesuffix("-lr5e-5")
    )
    finetuned["testing_language"] = (
        finetuned["dataset"].str.removeprefix("gsm8k-")
    )

    # Match each row to the baseline for its TESTING language.
    finetuned["baseline_accuracy"] = finetuned["dataset"].map(baseline)
    if finetuned["baseline_accuracy"].isna().any():
        raise ValueError("A testing language is missing its baseline accuracy.")

    finetuned["change_pp"] = (
        finetuned["accuracy"] - finetuned["baseline_accuracy"]
    ) * 100

    cross_lingual = finetuned.loc[
        finetuned["training_language"] != finetuned["testing_language"]
    ]

    for language in LANGUAGE_NAMES:
        for setting in ["default", "low"]:
            group = cross_lingual.loc[
                (cross_lingual["training_language"] == language)
                & (cross_lingual["learning_rate_setting"] == setting)
            ]
            if len(group) != 7 or group["testing_language"].nunique() != 7:
                raise ValueError(f"Expected seven test languages for {language}/{setting}.")

    summary = cross_lingual.groupby(
        ["training_language", "learning_rate_setting"]
    )["change_pp"].mean().unstack("learning_rate_setting")

    return summary.reindex(index=LANGUAGE_NAMES, columns=["default", "low"])


def main():
    import matplotlib.pyplot as plt

    project_root = Path(__file__).resolve().parents[1]
    results_path = (
        project_root / "visualizations" / "data" / "presentation_results.csv"
    )
    summary = calculate_transfer(pd.read_csv(results_path))

    fig, ax = plt.subplots(figsize=(12, 8), layout="constrained")
    positions = range(len(summary))

    ax.hlines(
        y=positions,
        xmin=summary.min(axis=1),
        xmax=summary.max(axis=1),
        color="gray",
        linewidth=2,
        zorder=2,
    )

    for setting, label, color, offset in [
        ("default", "Default learning rate", "#C65D14", 12),
        ("low", "Low learning rate", "#2478B4", -18),
    ]:
        ax.scatter(
            summary[setting], positions,
            label=label, color=color, s=95, zorder=3,
        )
        for row, value in enumerate(summary[setting]):
            ax.annotate(
                f"{value:+.1f}",
                xy=(value, row),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center", va="center",
                fontsize=11, color=color, fontweight="bold",
            )

    ax.axvline(0, color="dimgray", linestyle="--", linewidth=1.5)
    ax.set_yticks(positions, labels=[LANGUAGE_NAMES[code] for code in summary.index])
    ax.set_ylim(len(summary) - 0.4, -0.6)
    ax.set_xlim(min(summary.min().min(), 0) - 2, max(summary.max().max(), 0) + 2)

    fig.suptitle(
        "Does a Lower Learning Rate Improve Cross-Lingual Transfer?",
        fontsize=18, fontweight="bold",
    )
    ax.set_xlabel(
        "Average accuracy change from baseline (percentage points)",
        fontsize=14, fontweight="bold", labelpad=12,
    )
    ax.set_ylabel("Fine-tuning language", fontsize=14, fontweight="bold", labelpad=12)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=11)

    plt.show()


if __name__ == "__main__":
    main()
