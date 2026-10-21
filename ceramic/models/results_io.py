"""Write final test metrics next to the TensorBoard logs so runs can be aggregated without parsing stdout."""
import json
import os


def dump_test_metrics(module, metrics: dict, filename: str = "test_metrics.json") -> None:
    log_dir = getattr(getattr(module, "logger", None), "log_dir", None)
    if not log_dir:
        return
    try:
        os.makedirs(log_dir, exist_ok=True)
        clean = {k: (float(v) if v is not None else None) for k, v in metrics.items()
                 if isinstance(v, (int, float)) or v is None}
        with open(os.path.join(log_dir, filename), "w") as f:
            json.dump(clean, f, indent=2)
    except Exception as exc:  # never let bookkeeping kill a run
        print(f"[results_io] could not write {filename}: {exc}")
