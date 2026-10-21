from typing import Dict

import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score


def _concordance_index(event_times: np.ndarray,
                       predicted_scores: np.ndarray,
                       event_observed: np.ndarray) -> float:
    """Harrell's concordance index (C-index) — vectorized NumPy implementation.

    Equivalent to lifelines.utils.concordance_index but without the dependency.

    Args:
        event_times: array of survival times
        predicted_scores: array of predicted scores (higher = longer survival)
        event_observed: binary array (1 = event, 0 = censored)

    Returns:
        C-index in [0, 1]. 0.5 = random, 1.0 = perfect concordance.
    """
    # Only consider pairs where the shorter-time subject had an event
    event_mask = event_observed.astype(bool)
    n = len(event_times)

    # For each event subject i, compare with all j where time_j > time_i
    # or (time_j == time_i and event_j == 1)
    concordant = 0.0
    discordant = 0.0
    tied_risk = 0.0

    # Get indices of subjects with events, sorted by time for early termination
    event_idx = np.where(event_mask)[0]

    for i in event_idx:
        t_i = event_times[i]
        s_i = predicted_scores[i]

        # Comparable pairs: time_j > time_i, or (time_j == time_i and event_j == 0 excluded)
        mask_later = event_times > t_i
        mask_same_event = (event_times == t_i) & event_mask & (np.arange(n) != i)
        comparable = mask_later | mask_same_event

        if not np.any(comparable):
            continue

        scores_j = predicted_scores[comparable]
        concordant += np.sum(scores_j > s_i)
        discordant += np.sum(scores_j < s_i)
        tied_risk += 0.5 * np.sum(scores_j == s_i)

    total = concordant + discordant + tied_risk
    if total == 0:
        return 0.5
    return concordant / total


def calculate_survival_metrics(
    predictions: np.ndarray, times: np.ndarray, events: np.ndarray
) -> Dict[str, float]:
    """Calculate C-index and hazard-time correlation."""
    metrics: Dict[str, float] = {}

    if len(events[events == 1]) > 0:
        try:
            # Higher predicted score = longer survival, so negate log_hazard
            c_index = _concordance_index(times, -predictions, events)
            metrics["concordance_index"] = c_index
        except Exception as e:
            print(f"Error calculating concordance index: {e}")

    event_indices = events == 1
    if np.any(event_indices) and len(events[event_indices]) > 1:
        event_times = times[event_indices]
        event_preds = predictions[event_indices]
        try:
            correlation = np.corrcoef(event_times, -event_preds)[0, 1]
            metrics["hazard_time_correlation"] = correlation
        except Exception as e:
            print(f"Error calculating correlation: {e}")

    return metrics


def calculate_classification_metrics(
    logits: np.ndarray, labels: np.ndarray
) -> Dict[str, float]:
    """Calculate classification metrics: AUC (macro), F1 (macro), Accuracy.

    Args:
        logits: [N, num_classes] raw logits from the model
        labels: [N] integer class labels

    Returns:
        Dict with keys: auc_macro, f1_macro, accuracy
    """
    metrics: Dict[str, float] = {}

    # Iter1: cast to float64 to avoid fp16 softmax overflow that makes
    # probabilities not sum to 1.0 (sklearn rejects them otherwise).
    logits = np.asarray(logits, dtype=np.float64)

    # Predicted classes
    preds = np.argmax(logits, axis=1)

    # Accuracy
    try:
        metrics["accuracy"] = float(accuracy_score(labels, preds))
    except Exception as e:
        print(f"Error calculating accuracy: {e}")

    # F1 macro
    try:
        metrics["f1_macro"] = float(f1_score(labels, preds, average="macro",
                                              zero_division=0))
    except Exception as e:
        print(f"Error calculating F1: {e}")

    # AUC macro (one-vs-rest) — requires softmax probabilities
    try:
        unique_labels = np.unique(labels)
        if len(unique_labels) >= 2:
            # Softmax to get probabilities
            exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

            num_classes = logits.shape[1]
            if num_classes == 2:
                # Binary: use probability of positive class (class 1)
                metrics["auc_macro"] = float(
                    roc_auc_score(labels, probs[:, 1])
                )
            elif len(unique_labels) == num_classes:
                metrics["auc_macro"] = float(
                    roc_auc_score(labels, probs, multi_class="ovr",
                                  average="macro")
                )
            else:
                # Not all classes present — compute per-class AUC manually
                from sklearn.preprocessing import label_binarize
                lb = label_binarize(labels, classes=list(range(num_classes)))
                aucs = []
                for c in unique_labels:
                    if lb[:, c].sum() > 0 and lb[:, c].sum() < len(lb):
                        aucs.append(float(roc_auc_score(lb[:, c], probs[:, c])))
                metrics["auc_macro"] = float(np.mean(aucs)) if aucs else 0.5
        else:
            metrics["auc_macro"] = 0.5
    except Exception as e:
        print(f"Error calculating AUC: {e}")
        metrics["auc_macro"] = 0.5

    return metrics
