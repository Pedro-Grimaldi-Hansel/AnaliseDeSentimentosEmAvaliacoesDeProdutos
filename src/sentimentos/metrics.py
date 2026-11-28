from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)


def macro_f1_fast(y, predicted):
    scores = []
    for cls in (0, 1):
        tp = np.sum((y == cls) & (predicted == cls))
        fp = np.sum((y != cls) & (predicted == cls))
        fn = np.sum((y == cls) & (predicted != cls))
        scores.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(scores))


def bootstrap_f1(y, predicted, repetitions=1000, seed=42):
    y, predicted = np.asarray(y), np.asarray(predicted)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repetitions):
        idx = rng.integers(0, len(y), len(y))
        values.append(macro_f1_fast(y[idx], predicted[idx]))
    return np.quantile(values, [0.025, 0.975]).tolist()


def evaluate(y, predicted, scores, repetitions=1000, seed=42):
    y, predicted, scores = np.asarray(y), np.asarray(predicted), np.asarray(scores)
    if not (len(y) == len(predicted) == len(scores)):
        raise ValueError("Comprimentos de previsoes e rotulos divergem")
    if not np.isfinite(scores).all():
        raise ValueError("Scores invalidos")
    return {
        "n_test": len(y), "accuracy": float(accuracy_score(y, predicted)),
        "precision_positive": float(precision_score(y, predicted, zero_division=0)),
        "recall_positive": float(recall_score(y, predicted, zero_division=0)),
        "f1_positive": float(f1_score(y, predicted, zero_division=0)),
        "f1_negative": float(f1_score(y, predicted, pos_label=0, zero_division=0)),
        "f1_macro": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, predicted, average="weighted", zero_division=0)),
        "auc_roc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
        "classification_report": classification_report(y, predicted, labels=[0, 1],
            target_names=["negativo", "positivo"], output_dict=True, zero_division=0),
        "f1_macro_ci95": bootstrap_f1(y, predicted, repetitions, seed),
    }


def paired_bootstrap_delta(y, first, second, repetitions=1000, seed=42):
    y, first, second = np.asarray(y), np.asarray(first), np.asarray(second)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(repetitions):
        idx = rng.integers(0, len(y), len(y))
        deltas.append(macro_f1_fast(y[idx], first[idx]) - macro_f1_fast(y[idx], second[idx]))
    return {"delta_f1_macro": macro_f1_fast(y, first) - macro_f1_fast(y, second),
            "ci95": np.quantile(deltas, [0.025, 0.975]).tolist()}
