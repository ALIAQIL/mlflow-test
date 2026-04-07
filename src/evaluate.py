"""
Module d'evaluation des performances du modele de classification.

Calcule les metriques standards : accuracy, precision, recall, f1_score, roc_auc.
"""

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true,
    y_pred,
    y_proba,
) -> dict[str, float]:
    """Calcule les metriques de classification.

    Args:
        y_true: Vraies etiquettes (0/1).
        y_pred: Predictions binaires issues de predict().
        y_proba: Probabilites de la classe positive issues de predict_proba()[:,1].

    Returns:
        Dictionnaire contenant accuracy, precision, recall, f1_score, roc_auc.
    """
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
    }
