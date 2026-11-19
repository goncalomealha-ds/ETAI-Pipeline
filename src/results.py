"""
Saving each run's results to disk.

Printing to the terminal is fine while you're watching it happen, but it's gone the moment you scroll past it or close the window. This module writes the full report to a timestamped file in `results/` instead, so you can open it again later, or compare two runs side by side after changing something in config.yaml.
"""
import os
import pandas as pd
from datetime import datetime


def save_run(results_dir: str, config: dict, report_text: str) -> str:
    """
    Writes one run's full report to a timestamped .txt file inside
    `results_dir` (created automatically if it doesn't exist yet) and
    returns the path that was written.
    """
    os.makedirs(results_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(results_dir, f"run_{timestamp}.txt")

    # Extract feature selection configuration
    fs_config = config.get("feature_selection", {})
    fs_enabled = fs_config.get("enabled", False)
    fs_line = (
        f"Feature selection: enabled={fs_enabled} (min_votes={fs_config.get('min_votes', 2)})\n"
        if fs_enabled
        else "Feature selection: enabled=False\n"
    )

    # Extract imputation configuration (New addition based on missing values module)
    imputation_cfg = config.get("preprocessing", {}).get("imputation", {})
    numeric_strategy = imputation_cfg.get("numeric_strategy", "median")
    categorical_strategy = imputation_cfg.get("categorical_strategy", "most_frequent")
    imputation_line = f"Imputation: numeric={numeric_strategy}, categorical={categorical_strategy}\n"

    header = (
        f"Run: {timestamp}\n"
        f"Model: {config['model']['type']}  params={config['model']['params']}\n"
        f"{fs_line}"
        f"{imputation_line}"
        f"Test size: {config['test_set']['size']}  "
        f"random_state: {config['test_set']['random_state']}\n"
        + "=" * 60 + "\n\n"
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write(header + report_text)

    return path


def save_scores(path: str, row: dict) -> pd.DataFrame:
    """Appends one run to the CSV at `path` (created if needed) and returns all runs."""
    runs = pd.read_csv(path, dtype={"run": str}) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs.to_csv(path, index=False)
    return runs