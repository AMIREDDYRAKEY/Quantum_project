"""Generate reproducible QKNN benchmark and validation artifacts.

This runner is deliberately CPU-only and uses PennyLane ``default.qubit``.
It separates held-out test evaluation from training-only adaptive selection,
records both macro and support-weighted metrics, and never selects a seed for
presentation after seeing the result. Five predeclared seeds are used because
they keep the final-year demonstration validation lightweight and repeatable.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Permit direct execution from the documented Code Files project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import BENCHMARK_DIR
from backend.core.adaptive_hybrid_qknn import AdaptiveHybridQKNN
from backend.core.classical_knn import ClassicalKNNBaseline
from backend.core.data_manager import DataManager
from backend.core.evaluation import compute_classification_metrics
from backend.core.quantum_circuits import get_circuit_metadata
from backend.core.quantum_knn import QuantumKNNClassifier


PREDETERMINED_SEEDS = (7, 19, 42, 53, 71, 83, 97, 109, 131, 149)
REFERENCE_SEED = 42
DATASETS = ("iris", "wine", "rain", "indian_liver")
QUANTUM_MAPS = ("z", "zz", "pauli", "hybrid", "paper_hybrid")
CANDIDATE_K = (1, 3, 5, 7)
ARTIFACT_VERSION = "canonical-v2"


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _timed_model_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Expose consistent seconds-level timing without rounding away raw data."""
    train_ms = float(result.get("training_time_ms", 0.0))
    inference_ms = float(result.get("inference_time_ms", 0.0))
    result["prediction_time_seconds"] = round(inference_ms / 1000.0, 6)
    result["total_computation_time_seconds"] = round((train_ms + inference_ms) / 1000.0, 6)
    return result


def _majority_baseline(
    y_train: np.ndarray, y_test: np.ndarray, class_labels: Sequence[str]
) -> Dict[str, Any]:
    values, counts = np.unique(y_train, return_counts=True)
    majority_label = int(values[np.argmax(counts)])
    predictions = np.full(len(y_test), majority_label, dtype=int)
    metrics = compute_classification_metrics(y_test, predictions, class_labels=class_labels)
    return {
        "model_type": "Majority_Class_Baseline",
        "model_key": "majority_class_baseline",
        "selected_training_majority_class": majority_label,
        "selection_scope": "training_partition_only",
        "k": None,
        "feature_map": None,
        **metrics,
        "training_time_ms": 0.0,
        "inference_time_ms": 0.0,
        "prediction_time_seconds": 0.0,
        "total_computation_time_seconds": 0.0,
        "y_true": y_test.tolist(),
        "y_pred": predictions.tolist(),
    }


def _evaluate_single_split(seed: int, include_ablation: bool = False) -> Dict[str, Any]:
    """Evaluate all required models on leakage-free 80:20 splits for one seed."""
    manager = DataManager(random_state=seed)
    seed_results: Dict[str, Any] = {}

    for dataset_name in DATASETS:
        data = manager.split_and_preprocess(
            dataset_name,
            test_size=0.20,
            n_features=4 if dataset_name != "iris" else None,
            angle_scale=True,
            random_state=seed,
        )
        labels = data["class_labels"]
        n_wires = int(data["X_train_angles"].shape[1])
        y_train = data["y_train"]
        y_test = data["y_test"]
        models: Dict[str, Dict[str, Any]] = {}

        models["majority_class_baseline"] = _majority_baseline(y_train, y_test, labels)

        classical = ClassicalKNNBaseline(n_neighbors=3, metric="euclidean")
        models["classical_knn"] = _timed_model_result(
            classical.evaluate(data["X_train"], y_train, data["X_test"], y_test, class_labels=labels)
        )
        models["classical_knn"]["model_key"] = "classical_knn"
        models["classical_knn"]["feature_map"] = None

        for feature_map in QUANTUM_MAPS:
            model = QuantumKNNClassifier(
                feature_map=feature_map,
                n_neighbors=3,
                n_wires=n_wires,
                depth=1,
            )
            key = f"quantum_knn_{feature_map}"
            models[key] = _timed_model_result(
                model.evaluate(
                    data["X_train_angles"],
                    y_train,
                    data["X_test_angles"],
                    y_test,
                    class_labels=labels,
                )
            )
            models[key]["model_key"] = key

        adaptive = AdaptiveHybridQKNN(
            candidate_feature_maps=list(QUANTUM_MAPS),
            candidate_k=list(CANDIDATE_K),
            weighted=True,
            weighting_scheme="auto",
            n_wires=n_wires,
            depth=1,
            cv_folds=3,
            random_state=seed,
        )
        models["adaptive_hybrid_qknn"] = _timed_model_result(
            adaptive.evaluate(
                data["X_train_angles"],
                y_train,
                data["X_test_angles"],
                y_test,
                class_labels=labels,
                X_train_features=data["X_train"],
                X_test_features=data["X_test"],
            )
        )
        models["adaptive_hybrid_qknn"]["model_key"] = "adaptive_hybrid_qknn"
        models["adaptive_hybrid_qknn"]["selection_scope"] = "loocv_on_training_partition_only"

        dataset_result: Dict[str, Any] = {
            "evaluation_configuration": {
                "artifact_version": ARTIFACT_VERSION,
                "dataset": dataset_name,
                "random_seed": seed,
                "split": "stratified 80:20 train:test",
                "test_size": 0.20,
                "preprocessing_fit_scope": "training_partition_only",
                "feature_selection": "ANOVA f_classif on training partition only" if dataset_name != "iris" else "all four native Iris features",
                "quantum_angle_projection": "2 * arctan(standard_scaled_feature)",
                "quantum_backend": "PennyLane default.qubit statevector simulator",
                "n_wires": n_wires,
                "fixed_k": 3,
                "adaptive_candidate_k": list(CANDIDATE_K),
                "adaptive_candidate_feature_maps": list(QUANTUM_MAPS),
                "adaptive_selection_scope": "LOOCV over map, K, bandwidth, and training-only Fisher scaling",
                "fidelity_weighting": "adaptive CV-selected fidelity or inverse-distance weighting",
            },
            "data_quality": {
                "total_records": data["total_records"],
                "train_records": data["n_train"],
                "test_records": data["n_test"],
                "duplicate_records_detected_before_split": data["cleaning_log"]["duplicates_detected"],
                "missing_values_detected_before_split": data["cleaning_log"]["missing_values_detected"],
                "selected_features": data["selected_features"],
            },
            **models,
        }

        if include_ablation:
            dataset_result["ablation"] = _run_ablation(
                data, labels, n_wires, seed, models["adaptive_hybrid_qknn"], models["quantum_knn_hybrid"]
            )
        seed_results[dataset_name] = dataset_result

    return seed_results


def _run_adaptive_variant(
    name: str,
    data: Mapping[str, Any],
    labels: Sequence[str],
    n_wires: int,
    seed: int,
    candidate_maps: Sequence[str],
    candidate_k: Sequence[int],
    weighted: bool,
) -> Dict[str, Any]:
    model = AdaptiveHybridQKNN(
        candidate_feature_maps=list(candidate_maps),
        candidate_k=list(candidate_k),
        weighted=weighted,
        weighting_scheme="fidelity",
        n_wires=n_wires,
        depth=1,
        cv_folds=3,
        random_state=seed,
        cv_strategy="kfold",
        optimize_encoding=False,
    )
    result = _timed_model_result(
        model.evaluate(
            data["X_train_angles"],
            data["y_train"],
            data["X_test_angles"],
            data["y_test"],
            class_labels=labels,
        )
    )
    result["ablation_variant"] = name
    result["model_key"] = name
    return result


def _run_ablation(
    data: Mapping[str, Any],
    labels: Sequence[str],
    n_wires: int,
    seed: int,
    complete_result: Mapping[str, Any],
    fixed_hybrid_result: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Run a lightweight component ablation on the fixed reference split."""
    fixed = copy.deepcopy(dict(fixed_hybrid_result))
    fixed["ablation_variant"] = "fixed_feature_map_fixed_k"
    fixed["model_key"] = "fixed_feature_map_fixed_k"
    fixed["weighted"] = False
    fixed["selection_scope"] = "no_adaptation"

    results = {"fixed_feature_map_fixed_k": fixed}
    results["adaptive_k_only"] = _run_adaptive_variant(
        "adaptive_k_only", data, labels, n_wires, seed, ["hybrid"], CANDIDATE_K, False
    )
    results["adaptive_feature_map_only"] = _run_adaptive_variant(
        "adaptive_feature_map_only", data, labels, n_wires, seed, QUANTUM_MAPS, [3], False
    )
    results["fidelity_weighted_voting_only"] = _run_adaptive_variant(
        "fidelity_weighted_voting_only", data, labels, n_wires, seed, ["hybrid"], [3], True
    )
    complete = copy.deepcopy(dict(complete_result))
    complete["ablation_variant"] = "complete_ah_qknn"
    complete["model_key"] = "complete_ah_qknn"
    results["complete_ah_qknn"] = complete
    return results


def _iter_model_rows(seed: int, dataset_results: Mapping[str, Any]) -> Iterable[Dict[str, Any]]:
    metric_keys = (
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "prediction_time_seconds",
        "total_computation_time_seconds",
    )
    for dataset_name, results in dataset_results.items():
        config = results["evaluation_configuration"]
        for model_key, value in results.items():
            if not isinstance(value, Mapping) or "accuracy" not in value:
                continue
            row = {
                "dataset": dataset_name,
                "random_seed": seed,
                "model_key": model_key,
                "model_type": value.get("model_type"),
                "feature_map": value.get("feature_map") or value.get("best_feature_map"),
                "k": value.get("k") or value.get("best_k"),
                "quantum_backend": config["quantum_backend"],
                "n_wires": config["n_wires"],
                "test_size": config["test_size"],
            }
            row.update({key: value.get(key) for key in metric_keys})
            row["metric_invariants_passed"] = all(value.get("metric_invariants", {}).values())
            yield row


def _summarize_seed_results(all_seed_results: Mapping[int, Mapping[str, Any]]) -> Dict[str, Any]:
    aggregates: Dict[str, Dict[str, Any]] = {}
    metric_names = (
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "prediction_time_seconds",
        "total_computation_time_seconds",
    )
    for dataset_name in DATASETS:
        aggregates[dataset_name] = {}
        keys = [
            key
            for key, value in all_seed_results[REFERENCE_SEED][dataset_name].items()
            if isinstance(value, Mapping) and "accuracy" in value
        ]
        for model_key in keys:
            individual = []
            for seed, seed_results in all_seed_results.items():
                result = seed_results[dataset_name][model_key]
                individual.append({"seed": seed, **{metric: result[metric] for metric in metric_names}})
            aggregate: Dict[str, Any] = {
                "model_type": all_seed_results[REFERENCE_SEED][dataset_name][model_key].get("model_type"),
                "feature_map": all_seed_results[REFERENCE_SEED][dataset_name][model_key].get("feature_map"),
                "individual_seed_results": individual,
                "seed_count": len(individual),
            }
            for metric in metric_names:
                values = np.asarray([row[metric] for row in individual], dtype=float)
                aggregate[f"{metric}_mean"] = float(np.mean(values))
                aggregate[f"{metric}_std"] = float(np.std(values, ddof=0))
            aggregates[dataset_name][model_key] = aggregate
    return aggregates


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    materialized = list(rows)
    if not materialized:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(materialized[0].keys()))
        writer.writeheader()
        writer.writerows(materialized)


def _generate_charts(reference: Mapping[str, Any], multi_seed: Mapping[str, Any]) -> None:
    figures_dir = BENCHMARK_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    model_keys = ("classical_knn", "quantum_knn_z", "quantum_knn_zz", "quantum_knn_pauli", "quantum_knn_hybrid", "quantum_knn_paper_hybrid", "adaptive_hybrid_qknn")
    labels = ("Classical", "Z", "ZZ", "Pauli", "Hybrid", "Paper Hybrid", "AH-QKNN")
    x = np.arange(len(DATASETS))
    width = 0.11

    for metric, filename, title, y_label in (
        ("accuracy", "accuracy_comparison.png", "Held-out accuracy by model", "Accuracy (%)"),
        ("f1_macro", "f1_score_comparison.png", "Held-out macro F1 by model", "Macro F1 (%)"),
    ):
        fig, ax = plt.subplots(figsize=(13, 6))
        for index, (key, label) in enumerate(zip(model_keys, labels)):
            values = [reference[dataset][key][metric] * 100 for dataset in DATASETS]
            ax.bar(x + (index - 3) * width, values, width, label=label)
        ax.set_xticks(x, [name.replace("_", " ").title() for name in DATASETS])
        ax.set_ylabel(y_label)
        ax.set_title(title + " (reference seed 42)")
        ax.legend(ncol=4, fontsize=8)
        ax.set_ylim(0, 105)
        fig.tight_layout()
        fig.savefig(figures_dir / filename, dpi=220)
        plt.close(fig)

    delta = [
        (reference[dataset]["adaptive_hybrid_qknn"]["f1_macro"] - reference[dataset]["quantum_knn_hybrid"]["f1_macro"]) * 100
        for dataset in DATASETS
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#15803d" if value >= 0 else "#b91c1c" for value in delta]
    ax.bar([name.replace("_", " ").title() for name in DATASETS], delta, color=colors)
    ax.axhline(0, color="#334155", linewidth=1)
    ax.set_ylabel("Macro F1 difference (percentage points)")
    ax.set_title("AH-QKNN minus fixed Hybrid: reference seed 42")
    fig.tight_layout()
    fig.savefig(figures_dir / "ah_qknn_improvement_delta.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ah_values = multi_seed["aggregates"]
    means = [ah_values[dataset]["adaptive_hybrid_qknn"]["f1_macro_mean"] * 100 for dataset in DATASETS]
    stds = [ah_values[dataset]["adaptive_hybrid_qknn"]["f1_macro_std"] * 100 for dataset in DATASETS]
    ax.bar([name.replace("_", " ").title() for name in DATASETS], means, yerr=stds, capsize=5, color="#0e7490")
    ax.set_ylabel("Macro F1 (%)")
    ax.set_title("AH-QKNN macro F1 across five predetermined seeds")
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(figures_dir / "ah_qknn_multiseed_macro_f1.png", dpi=220)
    plt.close(fig)

    # Replace the former sample confusion-matrix charts with held-out matrices
    # from the canonical reference artifact.
    selected_matrices = (
        ("classical_knn", "Classical KNN"),
        ("quantum_knn_hybrid", "Existing Hybrid"),
        ("quantum_knn_paper_hybrid", "Paper Hybrid"),
        ("adaptive_hybrid_qknn", "AH-QKNN"),
    )
    for dataset in DATASETS:
        figure, axes = plt.subplots(2, 2, figsize=(11, 9))
        class_names = reference[dataset]["classical_knn"]["class_labels"]
        for axis, (model_key, display_name) in zip(axes.flat, selected_matrices):
            matrix = np.asarray(reference[dataset][model_key]["confusion_matrix"])
            image = axis.imshow(matrix, cmap="Blues")
            axis.set_title(
                f"{display_name}\nMacro F1 {reference[dataset][model_key]['f1_macro'] * 100:.1f}%",
                pad=10,
            )
            axis.set_xticks(range(len(class_names)), class_names, rotation=20, ha="right", fontsize=8)
            axis.set_yticks(range(len(class_names)), class_names, fontsize=8)
            axis.set_xlabel("Predicted")
            axis.set_ylabel("Actual")
            threshold = matrix.max() / 2 if matrix.size else 0
            for row_index in range(matrix.shape[0]):
                for column_index in range(matrix.shape[1]):
                    axis.text(
                        column_index,
                        row_index,
                        str(matrix[row_index, column_index]),
                        ha="center",
                        va="center",
                        color="white" if matrix[row_index, column_index] > threshold else "#0f172a",
                    )
        figure.suptitle(
            f"Canonical held-out confusion matrices: {dataset.replace('_', ' ').title()} (seed 42)",
            fontsize=15,
        )
        figure.subplots_adjust(top=0.86, wspace=0.35, hspace=0.50)
        figure.savefig(figures_dir / f"confusion_matrices_{dataset}.png", dpi=220)
        plt.close(figure)

    circuit_metadata = [get_circuit_metadata(feature_map, n_qubits=4, depth=1) for feature_map in QUANTUM_MAPS]
    x_positions = np.arange(len(circuit_metadata))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x_positions - 0.18, [item["total_gates"] for item in circuit_metadata], 0.36, label="Total gates")
    ax.bar(x_positions + 0.18, [item["entangling_gates"] for item in circuit_metadata], 0.36, label="CNOT gates")
    ax.set_xticks(x_positions, [item["feature_map"].replace("_", " ").title() for item in circuit_metadata], rotation=20, ha="right")
    ax.set_ylabel("Gate count")
    ax.set_title("Four-qubit circuit complexity by feature map")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "quantum_circuit_complexity.png", dpi=220)
    plt.close(fig)

    ablation_keys = (
        "fixed_feature_map_fixed_k",
        "adaptive_k_only",
        "adaptive_feature_map_only",
        "fidelity_weighted_voting_only",
        "complete_ah_qknn",
    )
    ablation_labels = ("Fixed", "Adaptive K", "Adaptive map", "Fidelity vote", "Complete AH")
    fig, ax = plt.subplots(figsize=(13, 6))
    ablation_width = 0.14
    for index, (key, label) in enumerate(zip(ablation_keys, ablation_labels)):
        values = [reference[dataset]["ablation"][key]["f1_macro"] * 100 for dataset in DATASETS]
        ax.bar(x + (index - 2) * ablation_width, values, ablation_width, label=label)
    ax.set_xticks(x, [name.replace("_", " ").title() for name in DATASETS])
    ax.set_ylabel("Macro F1 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("AH-QKNN component ablation on held-out reference split")
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(figures_dir / "ah_qknn_ablation_macro_f1.png", dpi=220)
    plt.close(fig)


def _paper_comparison() -> Dict[str, Any]:
    paper_path = BENCHMARK_DIR / "paper_table3_results.json"
    published = json.loads(paper_path.read_text(encoding="utf-8"))
    return {
        "reference": published["reference"],
        "published_table_iii_values": published["table_iii_results"],
        "interpretation": {
            "published_values_preserved": True,
            "paper_metric_averaging": "Table III does not label averaging. Figure 8 confirms Rain Combined values match support-weighted metrics.",
            "rain_combined_confusion_matrix": [[16, 0], [4, 0]],
            "rain_combined_recalculated": {
                "accuracy": 0.8,
                "precision_weighted": 0.64,
                "recall_weighted": 0.8,
                "f1_weighted": 0.7111,
                "finding": "The published Combined classifier predicts only the majority No Rain class; published Pauli precision and F1 are higher.",
            },
            "indian_liver_combined_confusion_matrix": [[15, 15], [23, 64]],
            "indian_liver_combined_recalculated_accuracy": 0.6752,
            "indian_liver_finding": "The published Hybrid accuracy is 0.75 while the displayed Figure 8 matrix implies approximately 0.6752.",
            "comparison_limit": "Exact paper reproduction is not claimed because experimental subset selection, random state, and complete gate parameterization are not specified.",
        },
    }


def run_final_validation(seeds: Sequence[int] = PREDETERMINED_SEEDS) -> Dict[str, Any]:
    """Generate canonical benchmark, multi-seed, ablation, and chart artifacts."""
    selected_seeds = tuple(int(seed) for seed in seeds)
    if REFERENCE_SEED not in selected_seeds:
        raise ValueError(f"The reference seed {REFERENCE_SEED} must be included in {selected_seeds}.")

    started = time.perf_counter()
    all_seed_results: Dict[int, Dict[str, Any]] = {}
    for seed in selected_seeds:
        print(f"Running seed {seed} across {len(DATASETS)} datasets...")
        all_seed_results[seed] = _evaluate_single_split(seed, include_ablation=seed == REFERENCE_SEED)

    reference = all_seed_results[REFERENCE_SEED]
    reference_rows = list(_iter_model_rows(REFERENCE_SEED, reference))
    all_rows = [row for seed, result in all_seed_results.items() for row in _iter_model_rows(seed, result)]
    aggregates = _summarize_seed_results(all_seed_results)
    elapsed = time.perf_counter() - started

    common_metadata = {
        "artifact_version": ARTIFACT_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_backend": "PennyLane default.qubit on CPU",
        "predeclared_random_seeds": list(selected_seeds),
        "reference_seed": REFERENCE_SEED,
        "datasets": list(DATASETS),
        "feature_maps": list(QUANTUM_MAPS),
        "evaluation_metric_contract": "canonical-v1: explicitly named macro and support-weighted precision, recall, and F1; accuracy, balanced accuracy, per-class recall, confusion matrices, and invariant checks.",
        "total_execution_seconds": round(elapsed, 3),
    }
    _write_json(
        BENCHMARK_DIR / "live_experiment_results.json",
        {"artifact_metadata": common_metadata, "datasets": reference},
    )
    _write_csv(BENCHMARK_DIR / "live_experiment_results.csv", reference_rows)
    _write_json(
        BENCHMARK_DIR / "multiseed_experiment_results.json",
        {"artifact_metadata": common_metadata, "aggregates": aggregates, "per_seed_results": all_seed_results},
    )
    _write_csv(BENCHMARK_DIR / "multiseed_experiment_results.csv", all_rows)
    _write_json(
        BENCHMARK_DIR / "ablation_results.json",
        {
            "artifact_metadata": {**common_metadata, "scope": "lightweight ablation on fixed reference seed 42"},
            "datasets": {dataset: reference[dataset]["ablation"] for dataset in DATASETS},
        },
    )
    ablation_rows = []
    for dataset in DATASETS:
        for key, result in reference[dataset]["ablation"].items():
            ablation_rows.append(
                {
                    "dataset": dataset,
                    "random_seed": REFERENCE_SEED,
                    "ablation_variant": key,
                    "accuracy": result["accuracy"],
                    "balanced_accuracy": result["balanced_accuracy"],
                    "f1_macro": result["f1_macro"],
                    "f1_weighted": result["f1_weighted"],
                    "prediction_time_seconds": result["prediction_time_seconds"],
                    "total_computation_time_seconds": result["total_computation_time_seconds"],
                    "best_feature_map": result.get("best_feature_map") or result.get("feature_map"),
                    "best_k": result.get("best_k") or result.get("k"),
                }
            )
    _write_csv(BENCHMARK_DIR / "ablation_results.csv", ablation_rows)
    _write_json(BENCHMARK_DIR / "paper_comparison.json", _paper_comparison())
    _generate_charts(reference, {"aggregates": aggregates})
    print(f"Validation artifacts written in {elapsed:.1f} seconds to {BENCHMARK_DIR}")
    return {"metadata": common_metadata, "aggregates": aggregates, "reference": reference}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        nargs="*",
        type=int,
        default=list(PREDETERMINED_SEEDS),
        help="Predetermined split seeds; must include 42 for the API reference artifact.",
    )
    args = parser.parse_args()
    run_final_validation(args.seeds)


if __name__ == "__main__":
    main()
