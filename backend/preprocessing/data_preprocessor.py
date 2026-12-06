"""
Comprehensive Tabular Preprocessing Pipeline
Leakage-free scaling, categorical encoding, feature selection, and quantum angle mapping.
Includes configurable stratified sampling (Quick Preview, Standard, Extended, Full),
per-class train/test breakdown, and cache invalidation.
"""
from typing import Dict, Any, List, Tuple, Optional, Union
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.decomposition import PCA
from backend.services.dataset_service import DatasetService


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
        Executes complete end-to-end preprocessing:
        1. Separate features and target (exclude target column from features)
        2. Filter by user-selected features if specified
        3. Exclude any empty columns (100% missing values)
        4. Impute missing values and encode categorical features
        5. Configurable stratified sampling (200, 500, 1000, or Full dataset)
        6. Stratified train-test split (zero data leakage)
        7. Fit scaler on X_train only, transform X_test
        8. Feature selection / PCA down to max_features (qubit count)
        9. Map to quantum rotation angles [-pi, pi]
        10. Invalidate downstream model training cache
        """
        df = DatasetService.get_dataset(dataset_id).copy()
        raw_df = DatasetService.get_raw_dataset(dataset_id)
        original_shape = [int(len(df)), int(len(df.columns))]
        warnings_list: List[str] = []

        session = DatasetService.get_session(dataset_id)
        excluded_info = session.get("excluded_columns", [])
        excluded_col_names = [e.get("column_name", "") for e in excluded_info]

        if target_column not in df.columns:
            # Check if user accidentally selected an excluded 100% missing column
            if target_column in excluded_col_names or target_column.lower() in [c.lower() for c in excluded_col_names]:
                raise ValueError(
                    f"Selected target column '{target_column}' contains 100% missing values (all rows are NaN) "
                    f"and was automatically excluded during dataset profiling. Please select a valid classification column with actual labels."
                )

            # Fallback search if casing differs
            target_match = [c for c in df.columns if c.lower() == target_column.lower()]
            if target_match:
                target_column = target_match[0]
            else:
                raise ValueError(f"Target column '{target_column}' does not exist in dataset. Available columns: {list(df.columns)}")

        # Validate that target column is not completely empty (100% missing)
        if df[target_column].isna().all() or df[target_column].dropna().empty:
            raise ValueError(
                f"Selected target column '{target_column}' contains 100% missing values (all rows are NaN). "
                f"Please select a valid classification column with actual labels."
            )

        # Drop rows where target is missing
        n_missing_target = int(df[target_column].isna().sum())
        if n_missing_target > 0:
            warnings_list.append(f"Dropped {n_missing_target} records with missing target values.")
            df = df.dropna(subset=[target_column])

        if len(df) == 0:
            raise ValueError(f"No records remaining after removing rows with missing target '{target_column}'.")

        # Separate X and y
        y_raw = df[target_column]

        # Available non-target columns in cleaned df
        available_cols = [c for c in df.columns if c != target_column]

        # Exclude any 100% missing / empty columns from candidate features
        empty_cols = [c for c in available_cols if df[c].isna().all() or df[c].dropna().empty]
        if empty_cols:
            warnings_list.append(f"Automatically excluded {len(empty_cols)} empty column(s): {', '.join(empty_cols)}.")

        candidate_cols = [c for c in available_cols if c not in empty_cols]
        if not candidate_cols:
            raise ValueError(
                f"The dataset contains no valid predictive feature columns besides target '{target_column}'. "
                f"All other columns are completely empty or missing."
            )

        # Filter to user-selected input features if specified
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

        # Drop identifier columns (high cardinality string columns) ONLY IF it does not drop all features
        cols_to_drop = []
        for col in X_raw.columns:
            if X_raw[col].dtype == object and len(X_raw) > 20 and X_raw[col].nunique() == len(X_raw):
                # Ensure dropping does not deplete all features
                if len(X_raw.columns) - len(cols_to_drop) > 1:
                    cols_to_drop.append(col)
        if cols_to_drop:
            warnings_list.append(f"Excluded high-cardinality ID column(s): {', '.join(cols_to_drop)}.")
            X_raw = X_raw.drop(columns=cols_to_drop)

        # Impute missing values & encode categorical features
        X_clean = pd.DataFrame(index=X_raw.index)
        for col in X_raw.columns:
            series = X_raw[col]
            if pd.api.types.is_numeric_dtype(series):
                med = series.median()
                X_clean[col] = series.fillna(med if not pd.isna(med) else 0.0)
            else:
                # Mode impute and integer code
                mode_val = series.mode()[0] if len(series.mode()) > 0 else "missing"
                filled = series.fillna(mode_val).astype(str)
                X_clean[col] = LabelEncoder().fit_transform(filled)

        # Drop constant columns (zero variance) ONLY IF other informative columns remain
        constant_cols = [c for c in X_clean.columns if X_clean[c].nunique() <= 1]
        if constant_cols:
            remaining_cols = [c for c in X_clean.columns if c not in constant_cols]
            if len(remaining_cols) > 0:
                warnings_list.append(f"Dropped {len(constant_cols)} zero-variance column(s): {', '.join(constant_cols)}.")
                X_clean = X_clean[remaining_cols]
            else:
                warnings_list.append(
                    f"Notice: All candidate features ({', '.join(constant_cols)}) have zero variance. "
                    f"Retained with standard scaling to permit model execution."
                )

        if X_clean.empty or len(X_clean.columns) == 0:
            raise ValueError(
                f"No valid predictive features remaining after data cleaning. "
                f"Target column: '{target_column}', Candidate features evaluated: {list(X_raw.columns)}. "
                f"Please ensure the dataset contains at least one column with valid feature data."
            )

        original_feature_names = list(X_clean.columns)
        total_available_samples = len(X_clean)

        # Parse configurable sampling size:
        # Options: 200 (Quick Preview), 500 (Standard), 1000 (Extended), or "full" / None (All records)
        target_sample_size: Optional[int] = None
        if sample_size is not None and str(sample_size).lower() not in ["full", "all", "none", "-1"]:
            try:
                parsed_size = int(sample_size)
                if 0 < parsed_size < total_available_samples:
                    # Minimum sample size must be at least n_classes * 2
                    min_required = max(n_classes * 2, 20)
                    target_sample_size = max(parsed_size, min_required)
            except (ValueError, TypeError):
                target_sample_size = None

        sample_reduced = False
        if target_sample_size is not None and target_sample_size < total_available_samples:
            sample_reduced = True
            X_clean, _, y_encoded, _ = train_test_split(
                X_clean,
                y_encoded,
                train_size=target_sample_size,
                stratify=y_encoded,
                random_state=random_state,
            )
            tier_name = f"Sampled Subset ({len(X_clean)} of {total_available_samples} records)"
        else:
            tier_name = f"Full Dataset ({total_available_samples} records)"

        actual_total_samples = len(X_clean)

        # Stratified train/test split (Zero Data Leakage)
        X_train_df, X_test_df, y_train, y_test = train_test_split(
            X_clean,
            y_encoded,
            test_size=test_size,
            stratify=y_encoded,
            random_state=random_state,
        )

        # Calculate exact per-class train and test sample counts
        train_class_counts = {class_names[c]: int((y_train == c).sum()) for c in range(n_classes)}
        test_class_counts = {class_names[c]: int((y_test == c).sum()) for c in range(n_classes)}

        sampling_info = {
            "tier_name": tier_name,
            "requested_sample_size": sample_size,
            "actual_sample_size": actual_total_samples,
            "total_dataset_rows": total_available_samples,
            "is_subsampled": sample_reduced,
            "sampling_percentage": round((actual_total_samples / total_available_samples) * 100, 2),
            "train_samples": len(y_train),
            "test_samples": len(y_test),
            "train_percentage": round(100.0 * (1.0 - test_size), 1),
            "test_percentage": round(100.0 * test_size, 1),
            "per_class_train_counts": train_class_counts,
            "per_class_test_counts": test_class_counts,
            "stratified": True,
        }

        # Leakage-Free Scaling (fit ONLY on X_train)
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
            if feature_selection_method == "pca":
                selector_model = PCA(n_components=target_features, random_state=random_state)
                X_train_reduced = selector_model.fit_transform(X_train_scaled)
                X_test_reduced = selector_model.transform(X_test_scaled)
                selected_feature_names = [f"PC_{i+1}" for i in range(target_features)]
            elif feature_selection_method == "mutual_info":
                selector_model = SelectKBest(mutual_info_classif, k=target_features)
                X_train_reduced = selector_model.fit_transform(X_train_scaled, y_train)
                X_test_reduced = selector_model.transform(X_test_scaled)
                mask = selector_model.get_support()
                selected_feature_names = [name for name, m in zip(original_feature_names, mask) if m]
            else:  # Default: f_classif (ANOVA)
                selector_model = SelectKBest(f_classif, k=target_features)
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
            f"Fitted {scale_method.capitalize()}Scaler exclusively on {len(y_train)} training instances. "
        )
        if n_orig_features > target_features:
            explanation += f"Selected top {target_features} features from {n_orig_features} using {feature_selection_method.upper()} to map to {target_features} qubits."
        else:
            explanation += f"Directly mapped {target_features} features to {target_features} qubits."

        feature_medians = {col: float(X_clean[col].median()) for col in original_feature_names}

        processed_state = {
            "dataset_id": dataset_id,
            "target_column": target_column,
            "classes": class_names,
            "n_classes": n_classes,
            "label_encoder": label_encoder,
            "scaler": scaler,
            "selector": selector_model,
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

        # Cache in global dataset store
        # IMPORTANT: Setting new preprocessing configuration INVALIDATES previous training cache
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
