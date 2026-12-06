"""Tests for the canonical metric schema and its mathematical invariants."""
import numpy as np

from backend.core.evaluation import (
    assert_metric_invariants,
    compute_classification_metrics,
    verify_metric_invariants,
)


def test_canonical_metrics_are_explicit_and_consistent():
    y_true = np.array([0, 0, 0, 1])
    y_pred = np.array([0, 0, 1, 1])

    metrics = compute_classification_metrics(
        y_true,
        y_pred,
        class_labels=["negative", "positive"],
    )

    assert metrics["evaluation_metric_version"] == "canonical-v1"
    assert metrics["accuracy"] == 0.75
    assert metrics["recall_weighted"] == metrics["accuracy"]
    assert np.isclose(metrics["balanced_accuracy"], (2 / 3 + 1.0) / 2)
    assert metrics["per_class_recall"] == {"negative": 2 / 3, "positive": 1.0}
    assert metrics["legacy_metric_aliases"]["f1_score"] == "f1_weighted"
    assert all(verify_metric_invariants(metrics).values())
    assert_metric_invariants(metrics)
