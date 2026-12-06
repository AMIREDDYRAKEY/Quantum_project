"""Canonical, explicitly labelled classification evaluation utilities.

Every model-facing metric payload in the project should be produced through
``compute_classification_metrics``. In particular, the module never leaves
the averaging method implicit: macro and support-weighted precision, recall,
and F1 are always stored under distinct keys.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


ClassLabelLookup = Optional[Union[Sequence[Any], Mapping[Any, Any]]]


def _display_label(label: Any, class_labels: ClassLabelLookup) -> str:
    """Return a stable human-readable label without assuming encoded classes."""
    if isinstance(class_labels, Mapping):
        return str(class_labels.get(label, label))

    if class_labels is not None and isinstance(label, (int, np.integer)):
        labels = list(class_labels)
        if 0 <= int(label) < len(labels):
            return str(labels[int(label)])

    return str(label)


def verify_metric_invariants(
    metrics: Mapping[str, Any], *, atol: float = 1e-12
) -> Dict[str, bool]:
    """Check mathematical invariants expected for single-label classification.

    The checks are intentionally returned as data so benchmark artifacts can
    record the verification result as well as tests asserting it. Weighted
    recall equals accuracy for ordinary single-label classification when both
    are evaluated on the same labels and samples.
    """
    matrix = np.asarray(metrics["confusion_matrix"], dtype=float)
    total = float(matrix.sum())
    accuracy_from_matrix = float(np.trace(matrix) / total) if total else 0.0

    return {
        "weighted_recall_equals_accuracy": bool(
            np.isclose(
                float(metrics["recall_weighted"]),
                float(metrics["accuracy"]),
                atol=atol,
            )
        ),
        "confusion_matrix_accuracy_matches": bool(
            np.isclose(accuracy_from_matrix, float(metrics["accuracy"]), atol=atol)
        ),
        "confusion_matrix_counts_all_samples": bool(
            int(round(total)) == int(metrics["evaluated_samples"])
        ),
        "all_metrics_are_finite": bool(
            all(
                np.isfinite(float(metrics[key]))
                for key in (
                    "accuracy",
                    "balanced_accuracy",
                    "precision_macro",
                    "recall_macro",
                    "f1_macro",
                    "precision_weighted",
                    "recall_weighted",
                    "f1_weighted",
                )
            )
        ),
    }


def assert_metric_invariants(metrics: Mapping[str, Any], *, atol: float = 1e-12) -> None:
    """Raise a clear error when a canonical evaluation payload is inconsistent."""
    checks = verify_metric_invariants(metrics, atol=atol)
    failures = [name for name, passed in checks.items() if not passed]
    if failures:
        raise ValueError(f"Metric invariant failure(s): {', '.join(failures)}")


def compute_classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    class_labels: ClassLabelLookup = None,
    labels: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Build the canonical classification metrics payload.

    Args:
        y_true: Observed labels from one held-out split.
        y_pred: Predictions for the same samples.
        class_labels: Optional encoded-class-to-display-name lookup.
        labels: Optional explicit evaluation label order. When omitted, every
            label present in either input is evaluated in sorted unique order.

    Returns:
        A JSON-serializable payload containing explicitly labelled macro and
        weighted metrics, balanced accuracy, per-class recall, the confusion
        matrix, and the sklearn classification report. The legacy aliases
        ``precision``, ``recall``, and ``f1_score`` are retained only for
        compatibility and always mean the explicitly named weighted values.
    """
    truth = np.asarray(y_true).reshape(-1)
    predictions = np.asarray(y_pred).reshape(-1)
    if truth.size == 0:
        raise ValueError("Cannot evaluate an empty set of classification labels.")
    if truth.shape != predictions.shape:
        raise ValueError(
            "y_true and y_pred must contain the same number of labels "
            f"(got {truth.size} and {predictions.size})."
        )

    if labels is None:
        evaluation_labels = np.unique(np.concatenate((truth, predictions)))
    else:
        evaluation_labels = np.asarray(labels).reshape(-1)
    if evaluation_labels.size == 0:
        raise ValueError("At least one evaluation label is required.")

    label_values = evaluation_labels.tolist()
    label_names = [_display_label(label, class_labels) for label in label_values]
    report = classification_report(
        truth,
        predictions,
        labels=label_values,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(truth, predictions, labels=label_values).astype(int).tolist()

    metrics: Dict[str, Any] = {
        "evaluation_metric_version": "canonical-v1",
        "evaluation_averaging": {
            "macro": "Unweighted mean across evaluated classes.",
            "weighted": "Support-weighted mean across evaluated classes.",
            "zero_division": 0,
        },
        "evaluated_samples": int(truth.size),
        "evaluated_label_values": [str(label) for label in label_values],
        "class_labels": label_names,
        "accuracy": float(accuracy_score(truth, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
        "precision_macro": float(
            precision_score(truth, predictions, labels=label_values, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(truth, predictions, labels=label_values, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(truth, predictions, labels=label_values, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(truth, predictions, labels=label_values, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(truth, predictions, labels=label_values, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(truth, predictions, labels=label_values, average="weighted", zero_division=0)
        ),
        "per_class_recall": {
            label_name: float(report[label_name]["recall"])
            for label_name in label_names
        },
        "confusion_matrix": matrix,
        "classification_report": report,
    }

    # Existing core clients consumed weighted values from the core models.
    # Preserve those keys while stating their semantics explicitly.
    metrics.update(
        {
            "precision": metrics["precision_weighted"],
            "recall": metrics["recall_weighted"],
            "f1_score": metrics["f1_weighted"],
            "legacy_metric_aliases": {
                "precision": "precision_weighted",
                "recall": "recall_weighted",
                "f1_score": "f1_weighted",
            },
        }
    )
    metrics["metric_invariants"] = verify_metric_invariants(metrics)
    return metrics
