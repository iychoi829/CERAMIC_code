import os
from typing import Dict, List

import pandas as pd


def save_survival_predictions(
    path_prefix: str, split: str, survival_predictions: Dict[str, List]
) -> None:
    """Save survival prediction data to CSV (same format as v1)."""
    output_dir = os.path.join(path_prefix, "survival_predictions")
    os.makedirs(output_dir, exist_ok=True)

    split_dict = survival_predictions.get(split, None)
    if split_dict is None:
        # Nothing to save
        return

    # Gracefully handle cases where no entries were collected
    hazards = split_dict.get("hazard", [])
    times = split_dict.get("time", [])
    events = split_dict.get("event", [])
    patient_ids = split_dict.get("patient_id", [])

    if len(hazards) == 0:
        print(f"No survival predictions collected for split '{split}', skipping CSV save.")
    else:
        df = pd.DataFrame(
            {
                "hazard_ratio": hazards,
                "survival_time": times,
                "event": events,
            }
        )

        if patient_ids:
            df["patient_id"] = patient_ids

        output_file = os.path.join(output_dir, f"survival_predictions_{split}.csv")
        df.to_csv(output_file, index=False)
        print(f"Saved survival predictions for {split} to {output_file}")

    # Reset to the original structure for subsequent epochs
    survival_predictions[split] = {
        "hazard": [],
        "time": [],
        "event": [],
        "patient_id": [],
    }


def save_training_logs(log_dir: str, training_logs: List[Dict]) -> None:
    """Save training logs to CSV (same format as v1)."""
    log_df = pd.DataFrame(training_logs)

    required_columns = [
        "epoch",
        "train_survival_loss",
        "val_survival_loss",
        "val_c_index",
        "val_hazard_time_corr",
    ]
    for col in required_columns:
        if col not in log_df.columns:
            log_df[col] = None

    log_df = log_df[required_columns]

    log_file = os.path.join(log_dir, "training_logs.csv")
    log_df.to_csv(log_file, index=False)
    print(f"Saved training logs to {log_file}")
    print("\nLast few rows of training logs:")
    print(log_df.tail())

