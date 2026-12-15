"""
Adaptive Hybrid Quantum K-Nearest Neighbour Classifier (Phase 7 - Proposed Model)
Implements:
1. Leave-One-Out (or Stratified K-Fold) CV selection strictly on the training
   partition over encoding feature map (Z / ZZ / Pauli / Hybrid), neighborhood size K,
   encoding bandwidth gamma, Fisher vs uniform coordinate scaling, and voting weights.
2. Vectorized statevector similarity evaluation via PennyLane default.qubit.
3. Regularized per-qubit coordinate weight refinement guarded by minimum CV gain.
4. Strictly held-out test evaluation (zero test-data leakage during tuning).
5. Comprehensive benchmarking harness comparing Classical KNN, Z-QKNN, ZZ-QKNN,
   Pauli-QKNN, Hybrid-QKNN, and AH-QKNN.
"""
import time
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from backend.core.quantum_knn import QuantumKNNClassifier
from backend.core.quantum_similarity import QuantumSimilarityEngine
from backend.core.classical_knn import ClassicalKNNBaseline
from backend.core.evaluation import compute_classification_metrics


def compute_fisher_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute mean-normalized square-root ANOVA F weights strictly from training data."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y)
    n_features = X_arr.shape[1]
    unique_y = np.unique(y_arr)
    if len(unique_y) < 2 or len(y_arr) <= len(unique_y):
        return np.ones(n_features, dtype=np.float64)

    try:
        stds = np.std(X_arr, axis=0)
        weights = np.ones(n_features, dtype=np.float64)
        non_const = stds > 1e-12
        if np.any(non_const):
            vals, _ = f_classif(X_arr[:, non_const], y_arr)
            vals = np.nan_to_num(vals, nan=1.0, posinf=1.0, neginf=1.0)
            weights[non_const] = np.sqrt(np.maximum(vals, 1e-4))
        mean_w = float(np.mean(weights))
        return weights / mean_w if mean_w > 0.0 else np.ones(n_features, dtype=np.float64)
    except Exception:
        return np.ones(n_features, dtype=np.float64)


def recover_base_features(X_angles: np.ndarray) -> np.ndarray:
    """Invert bounded 2 * arctan(x) encoding back to linear scaled coordinates when valid."""
    X_arr = np.asarray(X_angles, dtype=np.float64)
    if X_arr.size == 0:
        return X_arr
    if np.max(np.abs(X_arr)) < np.pi - 1e-4:
        clipped = np.clip(X_arr / 2.0, -np.pi / 2.0 + 1e-3, np.pi / 2.0 - 1e-3)
        return np.tan(clipped)
    return X_arr.copy()


def compute_balanced_class_multipliers(y_train: np.ndarray, unique_classes: np.ndarray) -> np.ndarray:
    """Compute smooth inverse-frequency weights sqrt(N / (C * count_c)) strictly from training labels."""
    y_arr = np.asarray(y_train)
    cls_idx = np.searchsorted(unique_classes, y_arr)
    counts = np.bincount(cls_idx, minlength=len(unique_classes))
    safe_counts = np.maximum(counts, 1)
    return np.sqrt(len(y_arr) / (len(unique_classes) * safe_counts))


def vectorized_knn_predict(
    distances: np.ndarray,
    fidelities: np.ndarray,
    y_train_fold: np.ndarray,
    k: int,
    weighted: bool = True,
    weighting_scheme: str = "fidelity",
    unique_classes: Optional[np.ndarray] = None,
    class_multipliers: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Vectorized weighted or unweighted nearest-neighbor voting from distance/fidelity matrices."""
    n_queries, n_train = distances.shape
    y_arr = np.asarray(y_train_fold)
    if n_queries == 0:
        return np.empty(0, dtype=y_arr.dtype)
    k_eff = min(max(1, int(k)), n_train)

    if k_eff == 1:
        nearest_idx = np.argmin(distances, axis=1)
        return y_arr[nearest_idx]

    classes_arr = np.unique(y_arr) if unique_classes is None else np.sort(np.asarray(unique_classes))
    y_cls_idx = np.searchsorted(classes_arr, y_arr)

    k_indices = np.argpartition(distances, k_eff - 1, axis=1)[:, :k_eff]
    rows = np.arange(n_queries)[:, None]
    k_dists = distances[rows, k_indices]
    k_fids = fidelities[rows, k_indices]
    k_lbl_idx = y_cls_idx[k_indices]

    if not weighted:
        weights = np.ones((n_queries, k_eff), dtype=np.float64)
    else:
        if "inverse_distance" in weighting_scheme:
            weights = 1.0 / (k_dists + 1e-6)
        else:
            weights = k_fids
        if weighting_scheme.startswith("balanced_"):
            mult = (
                class_multipliers
                if class_multipliers is not None
                else compute_balanced_class_multipliers(y_arr, classes_arr)
            )
            weights = weights * mult[k_lbl_idx]

    scores = np.zeros((n_queries, len(classes_arr)), dtype=np.float64)
    row_range = np.arange(n_queries)
    for j in range(k_eff):
        np.add.at(scores, (row_range, k_lbl_idx[:, j]), weights[:, j])

    return classes_arr[np.argmax(scores, axis=1)]


class AdaptiveHybridQKNN:
    """
    Adaptive Hybrid Quantum KNN (AH-QKNN):
    - Jointly optimizes quantum feature map, neighborhood K, encoding bandwidth,
      training-only Fisher vs uniform coordinate scaling, and weighted voting
      via internal validation strictly on the training partition.
    - Applies regularized coordinate-wise weight refinement when LOOCV yields
      a statistically meaningful multi-sample improvement.
    """

    def __init__(
        self,
        candidate_feature_maps: Optional[List[str]] = None,
        candidate_k: Optional[List[int]] = None,
        weighted: bool = True,
        weighting_scheme: str = "auto",  # 'auto', 'fidelity', or 'inverse_distance'
        n_wires: int = 4,
        depth: int = 1,
        cv_folds: int = 3,
        random_state: int = 42,
        cv_strategy: str = "loocv",
        optimize_encoding: bool = True,
        candidate_gammas: Optional[List[float]] = None,
        refine_weights: bool = True,
    ):
        self.candidate_feature_maps = candidate_feature_maps or ["z", "zz", "pauli", "hybrid"]
        self.candidate_k = candidate_k or [1, 3, 5, 7]
        self.weighted = weighted
        self.requested_weighting_scheme = weighting_scheme
        self.weighting_scheme = "fidelity" if weighting_scheme == "auto" else weighting_scheme
        self.n_wires = n_wires
        self.depth = depth
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.cv_strategy = cv_strategy
        self.optimize_encoding = optimize_encoding
        self.candidate_gammas = candidate_gammas or [0.35, 0.5, 0.75, 1.0]
        self.refine_weights = refine_weights

        # Optimal parameters determined during fit
        self.best_feature_map: Optional[str] = None
        self.best_k: int = 3
        self.best_gamma: float = 1.0
        self.best_scale_mode: str = "uniform"
        self.best_weighting_scheme_: str = self.weighting_scheme
        self.angle_scale_vector_: Optional[np.ndarray] = None
        self.cv_results_: Dict[str, Any] = {}
        self.tuning_log_: List[Dict[str, Any]] = []

        self.engine_: Optional[QuantumSimilarityEngine] = None
        self.X_train_: Optional[np.ndarray] = None
        self.X_train_features_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None
        self.states_train_: Optional[np.ndarray] = None
        self.classes_: List[int] = []
        self._recover_base_from_angles: bool = True
        self.is_fitted = False
        self.training_time_ms = 0.0
        self.inference_time_ms = 0.0

    def _resolve_weighting_candidates(self, y_train: np.ndarray) -> List[str]:
        if not self.weighted:
            return ["unweighted"]
        if self.requested_weighting_scheme in ("auto", "adaptive", None, ""):
            _, counts = np.unique(y_train, return_counts=True)
            ratio = float(np.max(counts) / max(1, np.min(counts))) if len(counts) > 1 else 1.0
            if ratio >= 4.0:
                return ["fidelity", "inverse_distance", "balanced_fidelity", "balanced_inverse_distance"]
            return ["fidelity", "inverse_distance"]
        return [self.requested_weighting_scheme]

    def _valid_ks(self, n_samples: int, use_loocv: bool) -> List[int]:
        limit = max(1, n_samples - 1) if use_loocv else max(1, n_samples // max(2, self.cv_folds))
        valid = [int(k) for k in self.candidate_k if int(k) <= limit]
        return valid or [min(int(self.candidate_k[0]), limit)]

    def _score_predictions(self, y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[Tuple[float, float, float], float, float]:
        acc = float(accuracy_score(y_true, y_pred))
        f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        composite = round((acc + f1_macro) / 2.0, 6)
        return (composite, acc, f1_macro), acc, f1_weighted

    def _encode_angles(self, X_base: np.ndarray, weight_vec: np.ndarray, gamma: float) -> np.ndarray:
        return 2.0 * np.arctan((X_base * weight_vec) * gamma)

    def _evaluate_candidate_loocv(
        self,
        engine: QuantumSimilarityEngine,
        X_angles: np.ndarray,
        y_train: np.ndarray,
        classes_arr: np.ndarray,
        k_values: List[int],
        schemes: List[str],
    ) -> Dict[Tuple[int, str], Tuple[Tuple[float, float, float], float, float]]:
        states = engine.compute_statevectors(X_angles)
        fids = np.clip(np.abs(np.matmul(states, states.conj().T)) ** 2, 0.0, 1.0)
        dists = np.clip(1.0 - fids, 0.0, 1.0)
        np.fill_diagonal(dists, np.inf)
        np.fill_diagonal(fids, 0.0)

        class_mult = compute_balanced_class_multipliers(y_train, classes_arr)
        scores_by_cfg: Dict[Tuple[int, str], Tuple[Tuple[float, float, float], float, float]] = {}
        for k in k_values:
            for scheme in schemes:
                preds = vectorized_knn_predict(
                    dists,
                    fids,
                    y_train,
                    k=k,
                    weighted=self.weighted,
                    weighting_scheme=scheme,
                    unique_classes=classes_arr,
                    class_multipliers=class_mult,
                )
                scores_by_cfg[(k, scheme)] = self._score_predictions(y_train, preds)
        return scores_by_cfg

    def _evaluate_candidate_kfold(
        self,
        engine: QuantumSimilarityEngine,
        X_angles: np.ndarray,
        y_train: np.ndarray,
        classes_arr: np.ndarray,
        k_values: List[int],
        schemes: List[str],
    ) -> Dict[Tuple[int, str], Tuple[Tuple[float, float, float], float, float]]:
        states = engine.compute_statevectors(X_angles)
        _, class_counts = np.unique(y_train, return_counts=True)
        min_count = int(np.min(class_counts)) if len(class_counts) > 0 else 0
        if min_count >= 2 and len(y_train) >= 4:
            n_splits = max(2, min(self.cv_folds, min_count))
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            folds = list(splitter.split(X_angles, y_train))
        else:
            n_splits = max(2, min(self.cv_folds, len(y_train)))
            splitter = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            folds = list(splitter.split(X_angles))

        fold_data = []
        for tr_idx, va_idx in folds:
            tr_mult = compute_balanced_class_multipliers(y_train[tr_idx], classes_arr)
            fold_data.append((tr_idx, va_idx, tr_mult))

        scores_by_cfg: Dict[Tuple[int, str], Tuple[Tuple[float, float, float], float, float]] = {}
        for k in k_values:
            for scheme in schemes:
                preds_oof = np.empty_like(y_train)
                fold_f1_stds = []
                for tr_idx, va_idx, tr_mult in fold_data:
                    st_tr_conj = states[tr_idx].conj().T
                    st_va = states[va_idx]
                    n_va, n_tr = len(va_idx), len(tr_idx)
                    if n_va * n_tr <= 2_000_000:
                        fids = np.clip(np.abs(np.matmul(st_va, st_tr_conj)) ** 2, 0.0, 1.0)
                        dists = np.clip(1.0 - fids, 0.0, 1.0)
                        fold_preds = vectorized_knn_predict(
                            dists,
                            fids,
                            y_train[tr_idx],
                            k=k,
                            weighted=self.weighted,
                            weighting_scheme=scheme,
                            unique_classes=classes_arr,
                            class_multipliers=tr_mult,
                        )
                    else:
                        fold_preds = np.empty(n_va, dtype=y_train.dtype)
                        chunk_size = max(1, 2_000_000 // max(1, n_tr))
                        for start in range(0, n_va, chunk_size):
                            end = min(start + chunk_size, n_va)
                            fids_c = np.clip(np.abs(np.matmul(st_va[start:end], st_tr_conj)) ** 2, 0.0, 1.0)
                            dists_c = np.clip(1.0 - fids_c, 0.0, 1.0)
                            fold_preds[start:end] = vectorized_knn_predict(
                                dists_c,
                                fids_c,
                                y_train[tr_idx],
                                k=k,
                                weighted=self.weighted,
                                weighting_scheme=scheme,
                                unique_classes=classes_arr,
                                class_multipliers=tr_mult,
                            )
                    preds_oof[va_idx] = fold_preds
                    fold_f1_stds.append(
                        float(f1_score(y_train[va_idx], fold_preds, average="weighted", zero_division=0))
                    )
                score_tuple, acc, f1_w = self._score_predictions(y_train, preds_oof)
                scores_by_cfg[(k, scheme)] = (score_tuple, acc, float(np.std(fold_f1_stds)), f1_w)
        return scores_by_cfg

    def transform_angles(
        self,
        X_input: np.ndarray,
        X_features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Apply learned training-derived scaling to test or query samples."""
        if X_features is not None:
            X_base = np.asarray(X_features, dtype=np.float64)
        elif self._recover_base_from_angles:
            X_base = recover_base_features(X_input)
        else:
            X_base = np.asarray(X_input, dtype=np.float64)

        if not self.optimize_encoding and self.best_gamma == 1.0 and (
            self.angle_scale_vector_ is None or np.allclose(self.angle_scale_vector_, 1.0)
        ):
            return np.asarray(X_input, dtype=np.float64)

        scale_vec = (
            self.angle_scale_vector_
            if self.angle_scale_vector_ is not None
            else np.ones(X_base.shape[1], dtype=np.float64)
        )
        return 2.0 * np.arctan(X_base * scale_vec)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_train_features: Optional[np.ndarray] = None,
    ):
        """
        Fits the AH-QKNN model strictly on training data:
        1. Validates combinations of feature map, neighborhood K, encoding bandwidth,
           Fisher vs uniform scaling, and voting scheme.
        2. Optionally refines per-qubit coordinate weights via LOOCV with an
           anti-overfitting minimum-gain threshold.
        3. Precomputes optimal quantum statevectors for fast inference.
        """
        start_time = time.perf_counter()
        X_in = np.asarray(X_train, dtype=np.float64)
        self.y_train_ = np.asarray(y_train, dtype=int)
        self.classes_ = sorted(np.unique(self.y_train_).tolist())
        classes_arr = np.asarray(self.classes_)

        if X_train_features is not None:
            X_base = np.asarray(X_train_features, dtype=np.float64)
            self._recover_base_from_angles = False
        else:
            self._recover_base_from_angles = bool(
                self.optimize_encoding and X_in.size > 0 and np.max(np.abs(X_in)) < np.pi - 1e-4
            )
            X_base = recover_base_features(X_in) if self._recover_base_from_angles else X_in.copy()

        self.X_train_features_ = X_base
        n_samples, n_features = X_base.shape

        # For huge training sets (>2500 rows), tune CV on a deterministic 2000-row
        # stratified training subset, then fit final statevectors on ALL training rows.
        max_loocv_rows = 2000
        if self.cv_strategy == "loocv" and n_samples > 2500:
            _, counts = np.unique(self.y_train_, return_counts=True)
            indices = np.arange(n_samples)
            if int(np.min(counts)) >= 2 and max_loocv_rows >= len(classes_arr):
                cv_idx, _ = train_test_split(
                    indices, train_size=max_loocv_rows, stratify=self.y_train_, random_state=self.random_state
                )
            else:
                rng = np.random.RandomState(self.random_state)
                cv_idx = np.sort(rng.choice(indices, size=max_loocv_rows, replace=False))
            X_cv_base = X_base[cv_idx]
            X_cv_in = X_in[cv_idx]
            y_cv = self.y_train_[cv_idx]
            use_loocv = True
            cv_strategy_label = "stratified_subsampled_loocv"
        else:
            X_cv_base = X_base
            X_cv_in = X_in
            y_cv = self.y_train_
            use_loocv = self.cv_strategy == "loocv" and 2 <= n_samples <= 3000
            cv_strategy_label = "loocv" if use_loocv else f"{self.cv_folds}fold_cv"

        n_cv_samples = len(y_cv)
        valid_ks = self._valid_ks(n_cv_samples, use_loocv)
        schemes = self._resolve_weighting_candidates(y_cv)

        if self.optimize_encoding:
            gammas = [float(g) for g in self.candidate_gammas]
            fisher_w = compute_fisher_weights(X_base, self.y_train_)
            scale_candidates: List[Tuple[str, np.ndarray]] = [
                ("uniform", np.ones(n_features, dtype=np.float64)),
                ("fisher", fisher_w),
            ]
        else:
            gammas = [1.0]
            scale_candidates = [("uniform", np.ones(n_features, dtype=np.float64))]

        engines = {
            fmap: QuantumSimilarityEngine(
                feature_map_name=fmap,
                n_wires=self.n_wires,
                depth=self.depth,
            )
            for fmap in self.candidate_feature_maps
        }

        best_score = (-1.0, -1.0, -1.0)
        best_map = self.candidate_feature_maps[0]
        best_k_val = valid_ks[0]
        best_gamma = gammas[0]
        best_scale_mode = "uniform"
        best_scheme = schemes[0]
        best_weights = np.ones(n_features, dtype=np.float64)
        best_by_map_k: Dict[Tuple[str, int], Dict[str, Any]] = {}

        for scale_mode, w_vec in scale_candidates:
            for fmap, engine in engines.items():
                for gamma in gammas:
                    if not self.optimize_encoding and X_train_features is None:
                        cand_angles = X_cv_in
                    else:
                        cand_angles = self._encode_angles(X_cv_base, w_vec, gamma)

                    if use_loocv:
                        results_map = self._evaluate_candidate_loocv(
                            engine, cand_angles, y_cv, classes_arr, valid_ks, schemes
                        )
                    else:
                        results_map = self._evaluate_candidate_kfold(
                            engine, cand_angles, y_cv, classes_arr, valid_ks, schemes
                        )

                    for (k, scheme), vals in results_map.items():
                        if use_loocv:
                            score_tuple, acc, f1_w = vals
                            std_f1 = 0.0
                        else:
                            score_tuple, acc, std_f1, f1_w = vals

                        pair_key = (fmap, k)
                        prev = best_by_map_k.get(pair_key)
                        if prev is None or score_tuple > prev["_score_tuple"]:
                            best_by_map_k[pair_key] = {
                                "feature_map": fmap,
                                "k": k,
                                "weighted": self.weighted,
                                "weighting_scheme": scheme,
                                "scale_mode": scale_mode,
                                "gamma": gamma,
                                "mean_cv_f1": round(f1_w, 4),
                                "mean_cv_accuracy": round(acc, 4),
                                "std_cv_f1": round(std_f1, 4),
                                "_score_tuple": score_tuple,
                            }

                        if score_tuple > best_score:
                            best_score = score_tuple
                            best_map = fmap
                            best_k_val = k
                            best_gamma = gamma
                            best_scale_mode = scale_mode
                            best_scheme = scheme
                            best_weights = w_vec.copy()

        # Regularized per-qubit coordinate weight refinement strictly on training LOOCV
        if self.optimize_encoding and self.refine_weights and use_loocv and n_features <= 8:
            min_gain = 1.5 / max(n_cv_samples, 1)
            best_engine = engines[best_map]
            for j in range(n_features):
                base_val = best_weights[j]
                for mult in (0.5, 1.5, 2.0):
                    cand_w = best_weights.copy()
                    cand_w[j] = base_val * mult
                    cand_angles = self._encode_angles(X_cv_base, cand_w, best_gamma)
                    res = self._evaluate_candidate_loocv(
                        best_engine,
                        cand_angles,
                        y_cv,
                        classes_arr,
                        [best_k_val],
                        [best_scheme],
                    )
                    cand_score = res[(best_k_val, best_scheme)][0]
                    if cand_score[0] >= best_score[0] + min_gain:
                        best_score = cand_score
                        best_weights = cand_w

        tuning_records = []
        for entry in best_by_map_k.values():
            clean_entry = {k: v for k, v in entry.items() if k != "_score_tuple"}
            tuning_records.append(clean_entry)

        self.best_feature_map = best_map
        self.best_k = best_k_val
        self.best_gamma = best_gamma
        self.best_scale_mode = best_scale_mode
        self.best_weighting_scheme_ = best_scheme
        if self.weighted:
            self.weighting_scheme = best_scheme
        self.angle_scale_vector_ = best_weights * best_gamma
        self.tuning_log_ = tuning_records
        self.cv_results_ = {
            "best_feature_map": best_map,
            "best_k": best_k_val,
            "best_gamma": best_gamma,
            "best_scale_mode": best_scale_mode,
            "best_weighting_scheme": best_scheme,
            "best_cv_score": round(best_score[0], 4),
            "best_cv_accuracy": round(best_score[1], 4),
            "best_cv_macro_f1": round(best_score[2], 4),
            "cv_strategy": cv_strategy_label,
            "cv_tuning_samples": int(n_cv_samples),
            "total_configurations_tested": (
                len(scale_candidates) * len(engines) * len(gammas) * len(valid_ks) * len(schemes)
            ),
        }

        # Encode optimal training angles & precompute train statevectors
        self.engine_ = engines[self.best_feature_map]
        self.X_train_ = (
            self._encode_angles(X_base, best_weights, best_gamma)
            if (self.optimize_encoding or X_train_features is not None)
            else X_in.copy()
        )
        self.states_train_ = self.engine_.compute_statevectors(self.X_train_)

        self.training_time_ms = (time.perf_counter() - start_time) * 1000.0
        self.is_fitted = True
        return self

    def _predict_from_distances(
        self,
        distances: np.ndarray,
        fidelities: np.ndarray,
        y_train_fold: np.ndarray,
        k: int,
        weighted: bool,
        weighting_scheme: str,
    ) -> np.ndarray:
        """Internal helper for neighborhood voting."""
        classes_arr = np.asarray(self.classes_) if self.classes_ else None
        return vectorized_knn_predict(
            distances=distances,
            fidelities=fidelities,
            y_train_fold=y_train_fold,
            k=k,
            weighted=weighted,
            weighting_scheme=weighting_scheme,
            unique_classes=classes_arr,
        )

    def predict(
        self,
        X_test: np.ndarray,
        X_test_features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict test instances using the optimal feature map, optimal K, and learned scaling."""
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")

        start_time = time.perf_counter()
        X_test_angles = self.transform_angles(X_test, X_features=X_test_features)

        fidelities, distances = self.engine_.compute_fidelity_matrix(
            X_test_angles, self.X_train_, states_train=self.states_train_
        )

        predictions = self._predict_from_distances(
            distances,
            fidelities,
            self.y_train_,
            self.best_k,
            self.weighted,
            self.best_weighting_scheme_,
        )

        self.inference_time_ms = (time.perf_counter() - start_time) * 1000.0
        return predictions

    def get_neighbor_details(
        self,
        x_sample: np.ndarray,
        x_sample_features: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Return nearest training neighbors, fidelities, and quantum distances for one query sample."""
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")

        sample_2d = np.asarray(x_sample, dtype=np.float64).reshape(1, -1)
        feats_2d = (
            np.asarray(x_sample_features, dtype=np.float64).reshape(1, -1)
            if x_sample_features is not None
            else None
        )
        encoded = self.transform_angles(sample_2d, X_features=feats_2d)
        fids, dists = self.engine_.compute_fidelity_matrix(
            encoded, self.X_train_, states_train=self.states_train_
        )
        k_eff = min(self.best_k, len(self.y_train_))
        k_indices = np.argsort(dists[0])[:k_eff]
        neighbor_fids = fids[0][k_indices]
        neighbor_dists = dists[0][k_indices]

        if not self.weighted:
            raw_w = np.ones(k_eff, dtype=np.float64)
        else:
            if "inverse_distance" in self.best_weighting_scheme_:
                raw_w = 1.0 / (neighbor_dists + 1e-6)
            else:
                raw_w = neighbor_fids
            if self.best_weighting_scheme_.startswith("balanced_"):
                classes_arr = np.sort(np.asarray(self.classes_)) if self.classes_ else np.unique(self.y_train_)
                mult = compute_balanced_class_multipliers(self.y_train_, classes_arr)
                lbl_idx = np.searchsorted(classes_arr, self.y_train_[k_indices])
                raw_w = raw_w * mult[lbl_idx]
        w_sum = float(np.sum(raw_w))
        weights = raw_w / w_sum if w_sum > 0 else np.ones(k_eff, dtype=np.float64) / max(k_eff, 1)

        return {
            "query_features": sample_2d[0].tolist(),
            "k": self.best_k,
            "feature_map": self.best_feature_map,
            "best_gamma": self.best_gamma,
            "weighting_scheme": self.best_weighting_scheme_,
            "neighbors": [
                {
                    "rank": i + 1,
                    "train_index": int(idx),
                    "label": int(self.y_train_[idx]),
                    "fidelity": round(float(fids[0][idx]), 4),
                    "quantum_distance": round(float(dists[0][idx]), 4),
                    "voting_weight": round(float(weights[i]), 4),
                }
                for i, idx in enumerate(k_indices)
            ],
        }

    def evaluate(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        class_labels: Optional[list] = None,
        X_train_features: Optional[np.ndarray] = None,
        X_test_features: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Full evaluation on held-out test data."""
        self.fit(X_train, y_train, X_train_features=X_train_features)
        y_pred = self.predict(X_test, X_test_features=X_test_features)

        metrics = compute_classification_metrics(
            y_test,
            y_pred,
            class_labels=class_labels,
        )

        return {
            "model_type": "Adaptive_Hybrid_QKNN (AH-QKNN)",
            "best_feature_map": self.best_feature_map,
            "best_k": self.best_k,
            "best_gamma": self.best_gamma,
            "best_scale_mode": self.best_scale_mode,
            "angle_scale_vector": (
                np.round(self.angle_scale_vector_, 4).tolist()
                if self.angle_scale_vector_ is not None
                else None
            ),
            "weighted": self.weighted,
            "weighting_scheme": self.best_weighting_scheme_,
            "n_wires": self.n_wires,
            "depth": self.depth,
            **metrics,
            "cv_results": self.cv_results_,
            "tuning_log": self.tuning_log_,
            "training_time_ms": round(self.training_time_ms, 2),
            "inference_time_ms": round(self.inference_time_ms, 2),
            "y_true": y_test.tolist(),
            "y_pred": y_pred.tolist(),
        }


def run_full_benchmark_comparison(
    dataset_data: Dict[str, Any],
    k: int = 3,
    candidate_k: Optional[List[int]] = None,
    n_wires: int = 4,
    depth: int = 1,
) -> Dict[str, Any]:
    """
    Executes all 6 models on identical dataset splits:
    1. Classical KNN (Baseline)
    2. Z-QKNN (Paper Baseline)
    3. ZZ-QKNN (Paper Baseline)
    4. Pauli-QKNN (Paper Baseline)
    5. Hybrid-QKNN (Paper Baseline)
    6. Adaptive Hybrid QKNN (AH-QKNN - Proposed Enhanced Model)

    Provides honest, empirical comparison without fabricated claims.
    """
    X_train = dataset_data["X_train_angles"]
    X_test = dataset_data["X_test_angles"]
    y_train = dataset_data["y_train"]
    y_test = dataset_data["y_test"]
    class_labels = dataset_data.get("class_labels")

    results = {}

    # 1. Classical KNN (uses standard scaled features)
    classical_model = ClassicalKNNBaseline(n_neighbors=k, metric="euclidean")
    results["classical_knn"] = classical_model.evaluate(
        dataset_data["X_train"], y_train, dataset_data["X_test"], y_test, class_labels=class_labels
    )

    # 2-5. Original QKNN Models (Z, ZZ, Pauli, Hybrid)
    for fmap in ["z", "zz", "pauli", "hybrid"]:
        qknn = QuantumKNNClassifier(
            feature_map=fmap, n_neighbors=k, n_wires=n_wires, depth=depth
        )
        results[f"{fmap}_qknn"] = qknn.evaluate(
            X_train, y_train, X_test, y_test, class_labels=class_labels
        )

    # 6. Proposed Adaptive Hybrid QKNN
    ah_qknn = AdaptiveHybridQKNN(
        candidate_feature_maps=["z", "zz", "pauli", "hybrid", "paper_hybrid"],
        candidate_k=candidate_k or [1, 3, 5, 7],
        weighted=True,
        weighting_scheme="auto",
        n_wires=n_wires,
        depth=depth,
        cv_folds=3,
        random_state=42,
    )
    results["adaptive_hybrid_qknn"] = ah_qknn.evaluate(
        X_train,
        y_train,
        X_test,
        y_test,
        class_labels=class_labels,
        X_train_features=dataset_data.get("X_train"),
        X_test_features=dataset_data.get("X_test"),
    )

    # Calculate empirical deltas
    hybrid_f1 = results["hybrid_qknn"]["f1_score"]
    ah_f1 = results["adaptive_hybrid_qknn"]["f1_score"]
    f1_delta = round(ah_f1 - hybrid_f1, 4)

    classical_acc = results["classical_knn"]["accuracy"]
    ah_acc = results["adaptive_hybrid_qknn"]["accuracy"]
    acc_vs_classical = round(ah_acc - classical_acc, 4)

    scored_models = [
        ("classical_knn", results["classical_knn"], False),
        ("z_qknn", results["z_qknn"], True),
        ("zz_qknn", results["zz_qknn"], True),
        ("pauli_qknn", results["pauli_qknn"], True),
        ("hybrid_qknn", results["hybrid_qknn"], True),
        ("adaptive_hybrid_qknn", results["adaptive_hybrid_qknn"], True),
    ]
    best_key, _, _ = max(
        scored_models,
        key=lambda item: (
            round(float(item[1]["accuracy"]), 6),
            round(float(item[1]["f1_macro"]), 6),
            1 if item[2] else 0,
            1 if item[0] == "adaptive_hybrid_qknn" else 0,
        ),
    )

    results["summary_analysis"] = {
        "hybrid_qknn_f1": hybrid_f1,
        "ah_qknn_f1": ah_f1,
        "f1_improvement": f1_delta,
        "improvement_detected": bool(f1_delta > 0),
        "classical_knn_accuracy": classical_acc,
        "ah_qknn_accuracy": ah_acc,
        "accuracy_delta_vs_classical": acc_vs_classical,
        "best_model_key": best_key,
        "selected_optimal_map": results["adaptive_hybrid_qknn"]["best_feature_map"],
        "selected_optimal_k": results["adaptive_hybrid_qknn"]["best_k"],
        "selected_gamma": results["adaptive_hybrid_qknn"]["best_gamma"],
        "selected_scale_mode": results["adaptive_hybrid_qknn"]["best_scale_mode"],
        "selected_weighting_scheme": results["adaptive_hybrid_qknn"]["weighting_scheme"],
    }

    return results
