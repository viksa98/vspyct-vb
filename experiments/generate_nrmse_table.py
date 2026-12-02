"""Generate an Excel table with NRMSE scores from benchmark results.

NRMSE = RMSE / (y_max - y_min) for each dataset.
Target ranges are fetched from OpenML.
"""

import json
import numpy as np
import pandas as pd
import openml

RESULTS_FILE = "experiments/results/benchmark_results_20260206_162848.json"
OUTPUT_FILE = "experiments/results/nrmse_table_20260206.xlsx"

METHODS = ["pct", "pct_ens", "spyct", "spyct_ens", "vspyct", "vspyct_gp"]
METHOD_LABELS = {
    "pct": "PCT",
    "pct_ens": "PCT-Ens",
    "spyct": "SPYCT",
    "spyct_ens": "SPYCT-Ens",
    "vspyct": "VSPYCT",
    "vspyct_gp": "VSPYCT-GP",
}


def get_target_range(task_id: int) -> float:
    """Load dataset from OpenML and return y_max - y_min."""
    task = openml.tasks.get_task(task_id)
    dataset = task.get_dataset()
    _, y, _, _ = dataset.get_data(target=dataset.default_target_attribute)
    y = pd.to_numeric(y, errors="coerce").dropna()
    return float(y.max() - y.min())


def main():
    with open(RESULTS_FILE) as f:
        data = json.load(f)

    results = data["results"]
    rows = []

    for entry in results:
        task_id = entry["task_id"]
        dataset_name = entry["dataset_name"]
        print(f"Processing {dataset_name} (task {task_id})...")

        y_range = get_target_range(task_id)
        print(f"  y range = {y_range:.4f}")

        row = {"Dataset": dataset_name}
        for method in METHODS:
            if method in entry and entry[method] is not None:
                rmse = entry[method]["rmse_mean"]
                nrmse = rmse / y_range if y_range > 0 else np.nan
                row[METHOD_LABELS[method]] = round(nrmse, 4)
            else:
                row[METHOD_LABELS[method]] = np.nan
        rows.append(row)

    df = pd.DataFrame(rows)

    # Sort by dataset name
    df = df.sort_values("Dataset").reset_index(drop=True)

    # Write to Excel with formatting
    with pd.ExcelWriter(OUTPUT_FILE, engine="xlsxwriter") as writer:
        df.to_excel(writer, sheet_name="NRMSE", index=False)

        workbook = writer.book
        worksheet = writer.sheets["NRMSE"]

        # Header format
        header_fmt = workbook.add_format({
            "bold": True,
            "bg_color": "#4472C4",
            "font_color": "white",
            "border": 1,
            "align": "center",
        })
        for col_num, col_name in enumerate(df.columns):
            worksheet.write(0, col_num, col_name, header_fmt)

        # Number format for NRMSE values
        num_fmt = workbook.add_format({"num_format": "0.0000", "border": 1, "align": "center"})
        text_fmt = workbook.add_format({"border": 1})
        bold_num_fmt = workbook.add_format({
            "num_format": "0.0000", "border": 1, "align": "center",
            "bold": True, "bg_color": "#E2EFDA",
        })

        # Write data with best-per-row highlighting
        for row_idx in range(len(df)):
            worksheet.write(row_idx + 1, 0, df.iloc[row_idx, 0], text_fmt)
            values = df.iloc[row_idx, 1:].values
            valid = [v for v in values if not np.isnan(v)]
            best = min(valid) if valid else None
            for col_idx in range(1, len(df.columns)):
                val = df.iloc[row_idx, col_idx]
                if np.isnan(val):
                    worksheet.write(row_idx + 1, col_idx, "", num_fmt)
                elif best is not None and val == best:
                    worksheet.write(row_idx + 1, col_idx, val, bold_num_fmt)
                else:
                    worksheet.write(row_idx + 1, col_idx, val, num_fmt)

        # Auto-fit column widths
        worksheet.set_column(0, 0, 30)
        worksheet.set_column(1, len(df.columns) - 1, 14)

    print(f"\nSaved to {OUTPUT_FILE}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
