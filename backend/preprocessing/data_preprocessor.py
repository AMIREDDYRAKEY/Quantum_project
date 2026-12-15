"""
Comprehensive Tabular Preprocessing Pipeline
Zero-leakage train-split-first preprocessing: imputation, categorical encoding,
constant feature pruning, scaling, dimensionality reduction, class imbalance analysis,
and quantum angle mapping. Handles numerical, categorical, small, large, balanced,
imbalanced, binary, and multiclass datasets uniformly.
"""
from typing import Dict, Any, List, Tuple, Optional, Union
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.decomposition import PCA
from backend.services.dataset_service import DatasetService


def _safe_split(
    X: pd.DataFrame,
    y: np.ndarray,
    test_size: Optional[float] = None,
    train_size: Optional[int] = None,
    random_state: int = 42,
    warnings_list: Optional[List[str]] = None,
    label: str = "train-test split",
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, bool]:
    """Perform stratified split when valid, gracefully handling rare classes or tiny datasets."""
    n_samples = len(y)
    _, counts = np.unique(y, return_counts=True)
    n_classes = len(counts)
    min_class_count = int(np.min(counts)) if len(counts) > 0 else 0

    if train_size is not None:
        eff_train = min(max(1, int(train_size)), n_samples - 1)
        eff_test = n_samples - eff_train
        can_stratify = min_class_count >= 2 and eff_train >= n_classes and eff_test >= n_classes
        split_kwargs = {"train_size": eff_train}
    else:
        eff_ratio = float(test_size if test_size is not None else 0.20)
        eff_test_count = int(np.ceil(n_samples * eff_ratio))
        if eff_test_count >= n_samples:
            eff_test_count = max(1, n_samples // 2)
        eff_train_count = n_samples - eff_test_count
        can_stratify = min_class_count >= 2 and eff_test_count >= n_classes and eff_train_count >= n_classes
        split_kwargs = {"test_size": eff_test_count}

    if can_stratify:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, stratify=y, random_state=random_state, **split_kwargs
        )
        return X_tr, X_te, y_tr, y_te, True

    if warnings_list is not None:
        warnings_list.append(
            f"Used non-stratified fallback for {label} (minimum class count={min_class_count}, classes={n_classes}, samples={n_samples})."
        )
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, stratify=None, random_state=random_state, **split_kwargs
    )
    return X_tr, X_te, y_tr, y_te, False


def _sanitize_feature_columns(X_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Standardize dtypes (bool->float, numeric coercion, inf->NaN) without fitting statistics."""
    sanitized = pd.DataFrame(index=X_raw.index)
    col_types: Dict[str, str] = {}

    for col in X_raw.columns:
        series = X_raw[col]
        if pd.api.types.is_bool_dtype(series):
            sanitized[col] = series.astype(np.float64)
            col_types[col] = "numeric"
        elif pd.api.types.is_numeric_dtype(series):
            vals = pd.to_numeric(series, errors="coerce").astype(np.float64)
            sanitized[col] = vals.replace([np.inf, -np.inf], np.nan)
            col_types[col] = "numeric"
        else:
            # Coerce numeric-like strings only if every non-null entry parses cleanly
            non_null = series.dropna()
            if len(non_null) > 0:
                coerced = pd.to_numeric(non_null, errors="coerce")
                if coerced.notna().all():
                    full_coerced = pd.to_numeric(series, errors="coerce").astype(np.float64)
                    sanitized[col] = full_coerced.replace([np.inf, -np.inf], np.nan)
                    col_types[col] = "numeric"
                    continue
            sanitized[col] = series.where(series.notna(), np.nan)
            col_types[col] = "categorical"

    return sanitized, col_types


def _fit_and_transform_split(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    col_types: Dict[str, str],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float], Dict[str, Dict[str, Any]]]:
    """Fit imputers and categorical encoders strictly on X_train_raw, transforming both splits."""
    X_train_clean = pd.DataFrame(index=X_train_raw.index)
    X_test_clean = pd.DataFrame(index=X_test_raw.index)
    impute_values: Dict[str, float] = {}
    categorical_encoders: Dict[str, Dict[str, Any]] = {}

    for col in X_train_raw.columns:
        tr_series = X_train_raw[col]
        te_series = X_test_raw[col]

        if col_types.get(col) == "numeric":
            med = tr_series.median()
            fill_val = 0.0 if pd.isna(med) else float(med)
            impute_values[col] = fill_val
            X_train_clean[col] = tr_series.fillna(fill_val).astype(np.float64)
            X_test_clean[col] = te_series.fillna(fill_val).astype(np.float64)
        else:
            tr_clean_str = tr_series.dropna().astype(str).str.strip()
            mode_val = tr_clean_str.mode().iloc[0] if len(tr_clean_str) > 0 else "missing"
            tr_filled = tr_series.fillna(mode_val).astype(str).str.strip()
            te_filled = te_series.fillna(mode_val).astype(str).str.strip()

            cats = sorted(tr_filled.unique().tolist())
            mapping = {cat: float(idx) for idx, cat in enumerate(cats)}
            default_code = float(mapping.get(mode_val, -1.0))

            categorical_encoders[col] = {
                "mapping": mapping,
                "mode": mode_val,
                "default_code": -1.0,
            }
            X_train_clean[col] = tr_filled.map(mapping).fillna(-1.0).astype(np.float64)
            # Unseen categories in X_test map deterministically to -1.0 (or unknown indicator)
            X_test_clean[col] = te_filled.map(mapping).fillna(-1.0).astype(np.float64)
            impute_values[col] = default_code

    return X_train_clean, X_test_clean, impute_values, categorical_encoders


class DataPreprocessor:
    @staticmethod
    def configure_and_preprocess(
        dataset_id: str,
        target_column: str,
        test_size: float = 0.20,
        max_features: int = 4,
        feature_selection_method: str = "f_classif",
        scale_method: str = "standard",
        sample_size: Optional[Union[int, str]] = 200,
        random_state: int = 42,
        selected_features: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Executes complete leakage-free end-to-end preprocessing:
        1. Separate target and candidate features; exclude empty or high-cardinality ID columns.
        2. Sanitize dtypes without computing any dataset-wide statistics.
        3. Apply optional stratified subsampling and perform train-test split FIRST.
        4. Fit numeric median imputers & categorical encoders strictly on X_train.
        5. Prune training-only zero-variance features (if others remain).
        6. Fit scaler (Standard/MinMax) and feature selection/PCA strictly on X_train.
        7. Compute quantum rotation angles 2 * arctan(x) in [-pi, pi] and training class imbalance info.
        8. Invalidate downstream model training cache.
        """
        df = DatasetService.get_dataset(dataset_id).copy()
        original_shape = [int(len(df)), int(len(df.columns))]
        warnings_list: List[str] = []

        session = DatasetService.get_session(dataset_id)
        excluded_info = session.get("excluded_columns", [])
        excluded_col_names = [e.get("column_name", "") for e in excluded_info]

        if target_column not in df.columns:
            if target_column in excluded_col_names or target_column.lower() in [c.lower() for c in excluded_col_names]:
                raise ValueError(
                    f"Selected target column '{target_column}' contains 100% missing values (all rows are NaN) "
                    f"and was automatically excluded during dataset profiling. Please select a valid classification column with actual labels."
                )

            target_match = [c for c in df.columns if c.lower() == target_column.lower()]
            if target_match:
                target_column = target_match[0]
            else:
                raise ValueError(f"Target column '{target_column}' does not exist in dataset. Available columns: {list(df.columns)}")

        if df[target_column].isna().all() or df[target_column].dropna().empty:
            raise ValueError(
                f"Selected target column '{target_column}' contains 100% missing values (all rows are NaN). "
                f"Please select a valid classification column with actual labels."
            )

        n_missing_target = int(df[target_column].isna().sum())
        if n_missing_target > 0:
            warnings_list.append(f"Dropped {n_missing_target} records with missing target values.")
            df = df.dropna(subset=[target_column])

        if len(df) == 0:
            raise ValueError(f"No records remaining after removing rows with missing target '{target_column}'.")

        y_raw = df[target_column]
        if not pd.api.types.is_numeric_dtype(y_raw):
            y_raw = y_raw.astype(str).str.strip()

        available_cols = [c for c in df.columns if c != target_column]
        empty_cols = [c for c in available_cols if df[c].isna().all() or df[c].dropna().empty]
        if empty_cols:
            warnings_list.append(f"Automatically excluded {len(empty_cols)} empty column(s): {', '.join(empty_cols)}.")

        candidate_cols = [c for c in available_cols if c not in empty_cols]
        if not candidate_cols:
            raise ValueError(
                f"The dataset contains no valid predictive feature columns besides target '{target_column}'. "
                f"All other columns are completely empty or missing."
            )

        if selected_features and isinstance(selected_features, list) and len(selected_features) > 0:
            col_map = {c.lower(): c for c in candidate_cols}
            valid_feats = []
            for f in selected_features:
                if f in candidate_cols:
                    valid_feats.append(f)
                elif f.lower() in col_map:
                    valid_feats.append(col_map[f.lower()])

            if len(valid_feats) > 0:
                X_raw = df[valid_feats].copy()
            else:
                warnings_list.append(
                    f"None of the specified features {selected_features} matched available candidate features. "
                    f"Defaulted to all available predictive features: {', '.join(candidate_cols)}."
                )
                X_raw = df[candidate_cols].copy()
        else:
            X_raw = df[candidate_cols].copy()

        # Encode target classes
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y_raw)
        class_names = [str(c) for c in label_encoder.classes_]
        n_classes = len(class_names)

        if n_classes < 2:
            raise ValueError(f"Target column '{target_column}' must contain at least 2 distinct classes (found {n_classes}).")

        # Drop high-cardinality string ID columns ONLY IF other columns remain
        cols_to_drop = []
        for col in X_raw.columns:
            if X_raw[col].dtype == object and len(X_raw) > 20 and X_raw[col].nunique() == len(X_raw):
                if len(X_raw.columns) - len(cols_to_drop) > 1:
                    cols_to_drop.append(col)
        if cols_to_drop:
            warnings_list.append(f"Excluded high-cardinality ID column(s): {', '.join(cols_to_drop)}.")
            X_raw = X_raw.drop(columns=cols_to_drop)

        if X_raw.empty or len(X_raw.columns) == 0:
            raise ValueError(
                f"No valid predictive features remaining after data cleaning. Target column: '{target_column}'."
            )

        X_sanitized, col_types = _sanitize_feature_columns(X_raw)
        total_available_samples = len(X_sanitized)

        # Optional subsampling before train-test split
        target_sample_size: Optional[int] = None
        if sample_size is not None and str(sample_size).lower() not in ["full", "all", "none", "-1"]:
            try:
                parsed_size = int(sample_size)
                if 0 < parsed_size < total_available_samples:
                    min_required = max(n_classes * 2, 20)
                    target_sample_size = min(total_available_samples, max(parsed_size, min_required))
            except (ValueError, TypeError):
                target_sample_size = None

        sample_reduced = False
        if target_sample_size is not None and target_sample_size < total_available_samples:
            sample_reduced = True
            X_sanitized, _, y_encoded, _, _ = _safe_split(
                X_sanitized,
                y_encoded,
                train_size=target_sample_size,
                random_state=random_state,
                warnings_list=warnings_list,
                label="subsampling",
            )
            tier_name = f"Sampled Subset ({len(X_sanitized)} of {total_available_samples} records)"
        else:
            tier_name = f"Full Dataset ({total_available_samples} records)"

        actual_total_samples = len(X_sanitized)

        # Split raw features FIRST (strictly zero leakage before imputation/encoding/scaling)
        X_train_raw, X_test_raw, y_train, y_test, is_stratified = _safe_split(
            X_sanitized,
            y_encoded,
            test_size=test_size,
            random_state=random_state,
            warnings_list=warnings_list,
            label="train-test split",
        )

        # Fit imputers & categorical encoders strictly on X_train_raw
        X_train_df, X_test_df, impute_values, categorical_encoders = _fit_and_transform_split(
            X_train_raw, X_test_raw, col_types
        )

        # Drop constant columns strictly based on training split (if other informative columns remain)
        constant_cols = [c for c in X_train_df.columns if X_train_df[c].nunique() <= 1]
        if constant_cols:
            remaining_cols = [c for c in X_train_df.columns if c not in constant_cols]
            if len(remaining_cols) > 0:
                warnings_list.append(f"Dropped {len(constant_cols)} training zero-variance column(s): {', '.join(constant_cols)}.")
                X_train_df = X_train_df[remaining_cols]
                X_test_df = X_test_df[remaining_cols]
            else:
                warnings_list.append(
                    f"Notice: All candidate features ({', '.join(constant_cols)}) have zero training variance. "
                    f"Retained with standard scaling to permit model execution."
                )

        original_feature_names = list(X_train_df.columns)
        categorical_encoded_cols = [c for c in original_feature_names if c in categorical_encoders]

        # Per-class counts and training-only imbalance profile
        train_class_counts = {class_names[c]: int((y_train == c).sum()) for c in range(n_classes)}
        test_class_counts = {class_names[c]: int((y_test == c).sum()) for c in range(n_classes)}
        nonzero_counts = [cnt for cnt in train_class_counts.values() if cnt > 0]
        min_tr_count = min(nonzero_counts) if nonzero_counts else 1
        max_tr_count = max(nonzero_counts) if nonzero_counts else 1
        imbalance_ratio = round(float(max_tr_count / max(1, min_tr_count)), 2)
        is_imbalanced = bool(imbalance_ratio >= 1.5)
        balanced_class_weights = {
            class_names[c]: round(float(np.sqrt(len(y_train) / (n_classes * max(1, train_class_counts[class_names[c]])))), 4)
            for c in range(n_classes)
        }
        imbalance_info = {
            "is_imbalanced": is_imbalanced,
            "imbalance_ratio": imbalance_ratio,
            "majority_class": max(train_class_counts, key=lambda k: train_class_counts[k]),
            "minority_class": min(train_class_counts, key=lambda k: train_class_counts[k]),
            "balanced_class_weights": balanced_class_weights,
        }

        sampling_info = {
            "tier_name": tier_name,
            "requested_sample_size": sample_size,
            "actual_sample_size": actual_total_samples,
            "total_dataset_rows": total_available_samples,
            "is_subsampled": sample_reduced,
            "sampling_percentage": round((actual_total_samples / total_available_samples) * 100, 2),
            "train_samples": len(y_train),
            "test_samples": len(y_test),
            "train_percentage": round(100.0 * len(y_train) / max(1, actual_total_samples), 1),
            "test_percentage": round(100.0 * len(y_test) / max(1, actual_total_samples), 1),
            "per_class_train_counts": train_class_counts,
            "per_class_test_counts": test_class_counts,
            "stratified": is_stratified,
        }

        # Leakage-Free Scaling (fit ONLY on X_train_df)
        if scale_method == "minmax":
            scaler = MinMaxScaler(feature_range=(-1, 1))
        else:
            scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train_df)
        X_test_scaled = scaler.transform(X_test_df)

        # Feature Selection / PCA to match Qubit constraints (e.g. 4 to 8 qubits)
        n_orig_features = X_train_scaled.shape[1]
        target_features = min(max_features, n_orig_features)

        selector_model = None
        selected_feature_names = original_feature_names.copy()

        if n_orig_features > target_features:
            if feature_selection_method == "pca" and len(y_train) >= target_features:
                selector_model = PCA(n_components=target_features, random_state=random_state)
                X_train_reduced = selector_model.fit_transform(X_train_scaled)
                X_test_reduced = selector_model.transform(X_test_scaled)
                selected_feature_names = [f"PC_{i+1}" for i in range(target_features)]
            elif feature_selection_method == "mutual_info" and len(y_train) > n_classes:
                selector_model = SelectKBest(
                    lambda X, y: mutual_info_classif(X, y, random_state=random_state),
                    k=target_features,
                )
                X_train_reduced = selector_model.fit_transform(X_train_scaled, y_train)
                X_test_reduced = selector_model.transform(X_test_scaled)
                mask = selector_model.get_support()
                selected_feature_names = [name for name, m in zip(original_feature_names, mask) if m]
            else:  # Default: ANOVA f_classif (robust finite score wrapper)
                def _safe_f_classif(X, y):
                    scores, pvals = f_classif(X, y)
                    return np.nan_to_num(scores, nan=0.0, posinf=1e6, neginf=0.0), np.nan_to_num(pvals, nan=1.0)

                selector_model = SelectKBest(_safe_f_classif, k=target_features)
                X_train_reduced = selector_model.fit_transform(X_train_scaled, y_train)
                X_test_reduced = selector_model.transform(X_test_scaled)
                mask = selector_model.get_support()
                selected_feature_names = [name for name, m in zip(original_feature_names, mask) if m]
        else:
            X_train_reduced = X_train_scaled
            X_test_reduced = X_test_scaled

        # Quantum Angle Mapping: map values into [-pi, pi] for Pauli rotations
        X_train_angles = 2.0 * np.arctan(X_train_reduced)
        X_test_angles = 2.0 * np.arctan(X_test_reduced)

        explanation = (
            f"Preprocessed {actual_total_samples} samples ({tier_name}). "
            f"Fitted imputation, encoding ({len(categorical_encoded_cols)} categorical column(s)), "
            f"and {scale_method.capitalize()}Scaler exclusively on {len(y_train)} training instances. "
        )
        if n_orig_features > target_features:
            explanation += f"Selected top {target_features} features from {n_orig_features} using {feature_selection_method.upper()} to map to {target_features} qubits."
        else:
            explanation += f"Directly mapped {target_features} features to {target_features} qubits."

        # Fit feature medians strictly on training partition (zero leakage)
        feature_medians = {col: float(X_train_df[col].median()) for col in original_feature_names}

        processed_state = {
            "dataset_id": dataset_id,
            "target_column": target_column,
            "classes": class_names,
            "n_classes": n_classes,
            "label_encoder": label_encoder,
            "scaler": scaler,
            "selector": selector_model,
            "categorical_encoders": categorical_encoders,
            "categorical_features_encoded": categorical_encoded_cols,
            "impute_values": impute_values,
            "imbalance_info": imbalance_info,
            "scale_method": scale_method,
            "feature_selection_method": feature_selection_method,
            "test_size": test_size,
            "random_state": random_state,
            "original_features": original_feature_names,
            "selected_features": selected_feature_names,
            "feature_medians": feature_medians,
            "n_qubits": target_features,
            "total_samples": actual_total_samples,
            "train_samples": len(y_train),
            "test_samples": len(y_test),
            "sampling_info": sampling_info,
            "original_shape": original_shape,
            "processed_shape": [actual_total_samples, target_features],
            "warnings": warnings_list,
            "X_train_scaled": X_train_scaled,
            "X_test_scaled": X_test_scaled,
            "X_train_reduced": X_train_reduced,
            "X_test_reduced": X_test_reduced,
            "X_train_angles": X_train_angles,
            "X_test_angles": X_test_angles,
            "y_train": y_train,
            "y_test": y_test,
            "sample_reduced": sample_reduced,
            "explanation": explanation,
        }

        session = DatasetService.get_session(dataset_id)
        session["configured"] = True
        session["preprocessed_data"] = processed_state
        session["trained"] = False
        session["trained_models"] = None
        session["report_path"] = None

        return {
            "dataset_id": dataset_id,
            "target_column": target_column,
            "original_shape": original_shape,
            "processed_shape": [actual_total_samples, target_features],
            "original_feature_count": n_orig_features,
            "selected_feature_count": target_features,
            "selected_feature_names": selected_feature_names,
            "categorical_features_encoded": categorical_encoded_cols,
            "imbalance_info": imbalance_info,
            "total_samples": actual_total_samples,
            "train_samples": len(y_train),
            "test_samples": len(y_test),
            "sampling_info": sampling_info,
            "classes": class_names,
            "number_of_classes": n_classes,
            "scale_method": scale_method,
            "sample_reduced": sample_reduced,
            "qubit_count": target_features,
            "warnings": warnings_list,
            "explanation": explanation,
        }
