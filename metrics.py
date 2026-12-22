"""Metrics used to compare the models."""

from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)


def calculate_metrics(y_true, y_pred, y_prob):
    """Compare predictions with the real diagnosis.

    y_true - real diagnosis (0 = healthy, 1 = sick)
    y_pred - diagnosis predicted by the model
    y_prob - predicted probability of being sick (needed for AUC)
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    auc = None
    if len(set(y_true)) == 2:
        auc = float(roc_auc_score(y_true, y_prob))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc": auc,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),  # healthy, predicted healthy
        "fp": int(fp),  # healthy, predicted sick
        "fn": int(fn),  # sick, predicted healthy
        "tp": int(tp),  # sick, predicted sick
    }


def print_metrics(title, metrics):
    """Print the most important metrics in one line."""
    auc = "-" if metrics["auc"] is None else f"{metrics['auc']:.3f}"
    print(f"{title:<42} accuracy {metrics['accuracy']:.3f} | AUC {auc} | F1 {metrics['f1']:.3f} | "
          f"precision {metrics['precision']:.3f} | sensitivity {metrics['sensitivity']:.3f}")
