"""
Fair-Tuning Benchmark: Classical KNN vs Quantum KNN (PennyLane)
================================================================

Both models get the SAME treatment, so the comparison is honest:

* Same outer evaluation: Stratified K-Fold (default 5 folds) on the real data.
  The reported accuracy is always measured on the held-out outer fold.
* Same tuning budget/procedure: an inner Stratified 3-fold CV that uses ONLY the
  outer-training data picks the hyper-parameters (no test leakage).
* Same preprocessing: median imputation + standard scaling fitted on the
  training fold only; one-hot encoding of categorical columns.

Search spaces
-------------
Classical KNN : k, uniform / inverse-distance voting, euclidean / manhattan,
                all features or the same top-q ANOVA features the quantum model sees.
Quantum KNN   : feature map (Z, ZZ, Pauli, Hybrid, Paper-Hybrid), qubit count
                (4 or one qubit per feature, max 10), circuit depth (data
                re-uploading 1 or 2), angle scale, k, uniform / fidelity-weighted voting.
                Distance = 1 - |<phi(x)|phi(x')>|^2 computed from PennyLane
                `default.qubit` statevectors (identical to QuantumSimilarityEngine,
                evaluated with parameter broadcasting for speed).

Nothing is hard-coded: every number in the output comes from running the models.

Usage (from the Quantum_project folder):
    python -m backend.scripts.fair_tuning_benchmark                # all datasets
    python -m backend.scripts.fair_tuning_benchmark --datasets iris wine diabetes
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, pairwise_distances
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

from backend.core.quantum_circuits import get_feature_map

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAMPLE_DIR = os.path.join(ROOT, "sample_datasets")
OUT_DIR = os.path.join(ROOT, "backend", "data", "benchmark_results")

K_GRID = [1, 3, 5, 7, 9, 11, 15]
QUANTUM_MAPS = ["z", "zz", "pauli", "hybrid", "paper_hybrid"]
ANGLE_SCALES = [0.5, 1.0, 2.0]
DEPTHS = [1, 2]
MAX_QUBITS = 10
BASELINE_QUBITS = 4


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def _from_frame(df: pd.DataFrame, target: str) -> Tuple[np.ndarray, np.ndarray]:
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    df = df.dropna(axis=1, how="all").dropna(subset=[target])
    y = LabelEncoder().fit_transform(df[target].astype(str).str.strip())
    X = df.drop(columns=[target])
    X = pd.get_dummies(X, drop_first=True, dummy_na=False).astype(float)
    return X.to_numpy(dtype=float), y


def load_datasets(names: List[str] | None) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name, loader in [("iris", load_iris), ("wine", load_wine), ("breast_cancer", load_breast_cancer)]:
        d = loader()
        data[name] = (d.data.astype(float), d.target)

    csvs = {
        "crop_recommendation": "Crop_recommendation.csv",
        "agriculture_crop": "agriculture_crop_recommendation.csv",
        "diabetes": "diabetes.csv",
        "heart": "heart.csv",
        "loan": "loan_train.csv",
        "social_engagement": "social_consumer_engagement.csv",
        "student_performance": "student_performance.csv",
    }
    for name, fname in csvs.items():
        path = os.path.join(SAMPLE_DIR, fname)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, encoding="utf-8-sig")
        df = df.dropna(axis=1, how="all")
        data[name] = _from_frame(df, df.columns[-1])

    if names:
        data = {k: v for k, v in data.items() if k in names}
    return data


# --------------------------------------------------------------------------- #
# KNN voting from a precomputed distance matrix (shared by both models)
# --------------------------------------------------------------------------- #
def knn_vote(dist: np.ndarray, y_train: np.ndarray, k: int, weighting: str,
             n_classes: int, order: np.ndarray | None = None) -> np.ndarray:
    if order is None:
        order = np.argsort(dist, axis=1, kind="stable")
    nn = order[:, :k]
    rows = np.arange(dist.shape[0])[:, None]
    d = dist[rows, nn]
    if weighting == "uniform":
        w = np.ones_like(d)
    elif weighting == "fidelity":           # quantum: weight = fidelity = 1 - D_Q
        w = 1.0 - d
    else:                                    # inverse distance
        w = 1.0 / (d + 1e-9)
    votes = np.zeros((dist.shape[0], n_classes))
    np.add.at(votes, (np.repeat(rows, k, axis=1), y_train[nn]), w)
    return votes.argmax(axis=1)


def best_knn_config(dist_full: np.ndarray, y: np.ndarray, inner_splits, weightings,
                    n_classes: int) -> Tuple[float, int, str]:
    """Inner-CV over k and voting scheme on a train x train distance matrix."""
    scores = {(k, w): [] for k in K_GRID for w in weightings}
    for tr, va in inner_splits:
        D = dist_full[np.ix_(va, tr)]
        order = np.argsort(D, axis=1, kind="stable")
        for k in K_GRID:
            if k > len(tr):
                continue
            for w in weightings:
                pred = knn_vote(D, y[tr], k, w, n_classes, order)
                scores[(k, w)].append(accuracy_score(y[va], pred))
    best = max(((np.mean(v), -k, w) for (k, w), v in scores.items() if v))
    return best[0], -best[1], best[2]


# --------------------------------------------------------------------------- #
# Quantum statevectors (PennyLane default.qubit, broadcast over samples)
# --------------------------------------------------------------------------- #
_QNODE_CACHE: Dict[Tuple[str, int, int], object] = {}


def quantum_states(angles: np.ndarray, fmap: str, n_wires: int, depth: int) -> np.ndarray:
    key = (fmap, n_wires, depth)
    if key not in _QNODE_CACHE:
        dev = qml.device("default.qubit", wires=n_wires)
        func = get_feature_map(fmap)
        wires = list(range(n_wires))

        @qml.qnode(dev)
        def circuit(feats):
            func(feats, wires=wires, depth=depth)
            return qml.state()

        _QNODE_CACHE[key] = circuit
    # Transposed so features[i] is the i-th feature for every sample -> broadcasting
    return np.asarray(_QNODE_CACHE[key](angles.T), dtype=np.complex128)


def quantum_distance(Sa: np.ndarray, Sb: np.ndarray) -> np.ndarray:
    fid = np.abs(Sa @ Sb.conj().T) ** 2
    return np.clip(1.0 - fid, 0.0, 1.0)


def to_angles(Xs: np.ndarray, scale: float) -> np.ndarray:
    # Same bounded mapping as DataPreprocessor (2*arctan), with a tunable bandwidth
    return scale * 2.0 * np.arctan(Xs)


# --------------------------------------------------------------------------- #
# One outer fold
# --------------------------------------------------------------------------- #
def run_fold(Xtr, ytr, Xte, yte, n_classes, seed) -> Dict[str, Dict]:
    imp = SimpleImputer(strategy="median").fit(Xtr)
    Xtr, Xte = imp.transform(Xtr), imp.transform(Xte)
    keep = np.nanstd(Xtr, axis=0) > 0
    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    n_feat = Xtr.shape[1]

    min_class = np.bincount(ytr).min()
    inner = list(StratifiedKFold(n_splits=max(2, min(3, min_class)), shuffle=True,
                                 random_state=seed).split(Xtr, ytr))

    qubit_options = sorted({min(BASELINE_QUBITS, n_feat), min(n_feat, MAX_QUBITS)})

    def select(q):
        if q >= n_feat:
            return Xtr, Xte
        sel = SelectKBest(f_classif, k=q).fit(Xtr, ytr)
        return sel.transform(Xtr), sel.transform(Xte)

    feature_views = {q: select(q) for q in qubit_options}
    if n_feat not in feature_views:
        feature_views[n_feat] = (Xtr, Xte)

    res: Dict[str, Dict] = {}

    def score(name, pred, cfg, t0):
        res[name] = {
            "accuracy": accuracy_score(yte, pred),
            "f1": f1_score(yte, pred, average="weighted", zero_division=0),
            "config": cfg,
            "seconds": round(time.perf_counter() - t0, 2),
        }

    # ---- 1. Classical KNN, default (k=3, euclidean, all features) -------------
    t0 = time.perf_counter()
    D = pairwise_distances(Xte, Xtr)
    score("classical_default", knn_vote(D, ytr, 3, "uniform", n_classes),
          {"k": 3, "metric": "euclidean", "weights": "uniform", "features": n_feat}, t0)

    # ---- 2. Quantum KNN, project default (Hybrid, 4 qubits, depth 1, k=3) -----
    t0 = time.perf_counter()
    q0 = min(BASELINE_QUBITS, n_feat)
    A_tr, A_te = (to_angles(v, 1.0) for v in feature_views[q0])
    S_tr, S_te = quantum_states(A_tr, "hybrid", q0, 1), quantum_states(A_te, "hybrid", q0, 1)
    score("quantum_default", knn_vote(quantum_distance(S_te, S_tr), ytr, 3, "uniform", n_classes),
          {"feature_map": "hybrid", "qubits": q0, "depth": 1, "scale": 1.0, "k": 3, "weights": "uniform"}, t0)

    # ---- 3. Classical KNN, tuned ------------------------------------------------
    t0 = time.perf_counter()
    best = (-1.0, None)
    for q, metric in itertools.product(sorted(feature_views), ["euclidean", "manhattan"]):
        Ftr, _ = feature_views[q]
        cv, k, w = best_knn_config(pairwise_distances(Ftr, metric=metric), ytr, inner,
                                   ["uniform", "distance"], n_classes)
        if cv > best[0]:
            best = (cv, {"features": q, "metric": metric, "k": k, "weights": w})
    cfg = best[1]
    Ftr, Fte = feature_views[cfg["features"]]
    D = pairwise_distances(Fte, Ftr, metric=cfg["metric"])
    score("classical_tuned", knn_vote(D, ytr, cfg["k"], cfg["weights"], n_classes),
          {**cfg, "inner_cv_acc": round(best[0], 4)}, t0)

    # ---- 4. Quantum KNN, tuned --------------------------------------------------
    t0 = time.perf_counter()
    best = (-1.0, None)
    for q, fmap, depth, scale in itertools.product(qubit_options, QUANTUM_MAPS, DEPTHS, ANGLE_SCALES):
        Ftr, _ = feature_views[q]
        S = quantum_states(to_angles(Ftr, scale), fmap, q, depth)
        cv, k, w = best_knn_config(quantum_distance(S, S), ytr, inner,
                                   ["uniform", "fidelity"], n_classes)
        if cv > best[0]:
            best = (cv, {"feature_map": fmap, "qubits": q, "depth": depth, "scale": scale,
                         "k": k, "weights": w})
    cfg = best[1]
    Ftr, Fte = feature_views[cfg["qubits"]]
    S_tr = quantum_states(to_angles(Ftr, cfg["scale"]), cfg["feature_map"], cfg["qubits"], cfg["depth"])
    S_te = quantum_states(to_angles(Fte, cfg["scale"]), cfg["feature_map"], cfg["qubits"], cfg["depth"])
    score("quantum_tuned", knn_vote(quantum_distance(S_te, S_tr), ytr, cfg["k"], cfg["weights"], n_classes),
          {**cfg, "inner_cv_acc": round(best[0], 4)}, t0)
    return res


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    models = ["classical_default", "quantum_default", "classical_tuned", "quantum_tuned"]
    folds_path = os.path.join(OUT_DIR, "fair_tuning_folds.csv")
    summary_path = os.path.join(OUT_DIR, "fair_tuning_summary.json")
    # Results are merged per dataset, so the benchmark can be run in batches.
    all_rows = pd.read_csv(folds_path).to_dict("records") if os.path.exists(folds_path) else []
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else []

    def save():
        pd.DataFrame(all_rows).to_csv(folds_path, index=False)
        with open(summary_path, "w") as fh:
            json.dump(summary, fh, indent=2, default=float)

    for name, (X, y) in load_datasets(args.datasets).items():
        n_classes = int(y.max()) + 1
        n_splits = min(args.folds, int(np.bincount(y).min()))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
        t0 = time.perf_counter()
        fold_res = []
        all_rows = [r for r in all_rows if r["dataset"] != name]
        summary = [r for r in summary if r["dataset"] != name]
        for f, (tr, te) in enumerate(skf.split(X, y)):
            r = run_fold(X[tr], y[tr], X[te], y[te], n_classes, args.seed + f)
            fold_res.append(r)
            for m in models:
                all_rows.append({"dataset": name, "fold": f, "model": m,
                                 "accuracy": r[m]["accuracy"], "f1": r[m]["f1"],
                                 "config": json.dumps(r[m]["config"])})
        row = {"dataset": name, "samples": len(y), "features": X.shape[1], "classes": n_classes,
               "folds": n_splits}
        for m in models:
            acc = np.array([fr[m]["accuracy"] for fr in fold_res])
            f1 = np.array([fr[m]["f1"] for fr in fold_res])
            row[f"{m}_acc"], row[f"{m}_acc_std"] = acc.mean(), acc.std()
            row[f"{m}_f1"] = f1.mean()
        qt = np.array([fr["quantum_tuned"]["accuracy"] for fr in fold_res])
        ct = np.array([fr["classical_tuned"]["accuracy"] for fr in fold_res])
        row["tuned_gap"] = (qt - ct).mean()
        row["quantum_fold_wins"] = int((qt > ct).sum())
        row["ties"] = int((qt == ct).sum())
        row["quantum_selected"] = [fr["quantum_tuned"]["config"] for fr in fold_res]
        summary.append(row)
        save()
        print(f"{name:22s} classical(def)={row['classical_default_acc']:.4f} "
              f"quantum(def)={row['quantum_default_acc']:.4f} | "
              f"classical(tuned)={row['classical_tuned_acc']:.4f} "
              f"quantum(tuned)={row['quantum_tuned_acc']:.4f} "
              f"gap={row['tuned_gap']:+.4f}  [{time.perf_counter() - t0:.0f}s]", flush=True)

    print(f"\nSaved results to {OUT_DIR}")


if __name__ == "__main__":
    main()
