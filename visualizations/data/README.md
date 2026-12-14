# Presentation data

`presentation_results.csv` contains the accuracy inputs manually transcribed from
the user's Google Sheet screenshot supplied in this chat (image filename:
`codex-clipboard-fd9ca15d-163e-475e-8d6f-76f07fa66322.png`). It is a snapshot of
the visible benchmarking tables, not a live Google Sheets connection.

The user designated the Sheet as the authoritative source for the presentation.
The original `Benchmarking/benchmark_results.csv` and raw model outputs are
unchanged. Benchmark scripts should continue using their original results file.

## Contents

- 8 base-model accuracies shared by both settings (`baseline`).
- 64 default-learning-rate accuracies (`default`).
- 64 low-learning-rate accuracies (`low`).

`accuracy` is a fraction between 0 and 1, copied at the precision visible in the
screenshot. Most values have two decimal places; three default-setting English
test accuracies show three decimal places (0.822, 0.711, 0.711), retained here.
Trailing zeros are not significant. The exact default learning rate is not
specified in the screenshot; the low-setting model labels retain `lr5e-5` to
match the project naming convention.

Counts (`correct`, `total`) are omitted because the screenshot does not provide
them. No counts were inferred from the original CSV or rounded accuracies.
Training loss, test loss, token counts, and the displayed change tables are not
included. Charts calculate change as `(fine-tuned accuracy - baseline accuracy)
* 100`, in percentage points, rather than storing redundant change values.

Both `bar_chart.py` and `heat_maps.py` read this presentation file. In
`heat_maps.py`, set `LEARNING_RATE` to `"low"` or `"default"` to select a setting.
If the Sheet is revised, update this snapshot from the new source and rerun the
charts. Exporting the Sheet as CSV is preferable for future full-precision updates.
