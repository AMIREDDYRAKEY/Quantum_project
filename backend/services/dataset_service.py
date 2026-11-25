"""
Dataset Management, Profiling, and Task Identification Service
Analyzes uploaded tabular datasets and detects machine learning suitability.
Includes empty column exclusion, mathematically valid class balance detection,
and dynamic descriptive statistics.
"""
from typing import Dict, Any, List, Optional
import math
import numpy as np
import pandas as pd


# Global in-memory dataset session store
DATASET_STORE: Dict[str, Dict[str, Any]] = {}


def detect_empty_columns(df: pd.DataFrame) -> List[Dict[str, str]]:
    """
    Identifies columns that are 100% missing, all-null, or contain only whitespace.
    Returns list of metadata dicts describing each excluded column.
    """
    excluded = []
    n_rows = len(df)
    for col in df.columns:
        series = df[col]
        # Check if entire column is NaN / null
        if series.isna().all():
            excluded.append({
                "column_name": col,
                "reason": "100% missing values (all rows are NaN/null)",
                "missing_count": n_rows,
                "missing_percentage": 100.0,
            })
        elif series.dropna().empty:
            excluded.append({
                "column_name": col,
                "reason": "Empty column (no non-null entries)",
                "missing_count": n_rows,
                "missing_percentage": 100.0,
            })
        elif series.dtype == object or pd.api.types.is_string_dtype(series):
            # Check if all non-null values are empty strings or whitespace
            cleaned_vals = series.dropna().astype(str).str.strip()
            if len(cleaned_vals) == 0 or (cleaned_vals == "").all():
                excluded.append({
                    "column_name": col,
                    "reason": "Empty string column (100% whitespace or empty values)",
                    "missing_count": n_rows,
                    "missing_percentage": 100.0,
                })
    return excluded


def analyze_class_balance(counts: Dict[str, int]) -> Dict[str, Any]:
    """
    Calculates mathematically sound class imbalance metrics:
    - Min & Max class frequency
    - Imbalance Ratio (IR = f_max / f_min)
    - Normalized Shannon Entropy index
    - Descriptive balance message
    """
    if not counts:
        return {
            "is_balanced": True,
            "status": "unknown",
            "message": "No class distribution available.",
            "imbalance_ratio": 1.0,
            "normalized_entropy": 1.0,
            "min_class_frequency": 0,
            "max_class_frequency": 0,
            "num_classes": 0,
            "warning": None,
        }

    freqs = list(counts.values())
    n_classes = len(freqs)
    total_samples = sum(freqs)
    f_min = min(freqs)
    f_max = max(freqs)
    ir = round(float(f_max) / max(float(f_min), 1.0), 3)

    # Shannon Entropy: H = -sum(p_i * ln(p_i))
    if n_classes > 1 and total_samples > 0:
        probs = [f / total_samples for f in freqs if f > 0]
        entropy = -sum(p * math.log(p) for p in probs)
        max_entropy = math.log(n_classes)
        norm_entropy = round(entropy / max_entropy, 4) if max_entropy > 0 else 1.0
    else:
        norm_entropy = 1.0

    # Mathematically valid imbalance classification
    if f_min == f_max:
        is_balanced = True
        status = "perfectly_balanced"
        message = f"Balanced Dataset: All {n_classes} classes contain {f_min} samples each."
        warning = None
    elif ir <= 1.5 or norm_entropy >= 0.95:
        is_balanced = True
        status = "balanced"
        message = f"Balanced Dataset: Uniform distribution across {n_classes} classes (Imbalance Ratio: {ir:.2f}, Min: {f_min}, Max: {f_max})."
        warning = None
    elif ir <= 3.0:
        is_balanced = False
        status = "mild_imbalance"
        message = f"Mild Imbalance: Class frequency ratio is {ir:.2f} (Min: {f_min}, Max: {f_max}). Stratified sampling ensures representative evaluation."
        warning = f"Notice: Mild class imbalance (ratio {ir:.2f}:1). Stratified train-test split applied."
    else:
        is_balanced = False
        status = "severe_imbalance"
        message = f"Severe Imbalance: Majority class ({f_max}) contains {ir:.1f}x more samples than minority class ({f_min})."
        warning = f"Warning: Severe class imbalance detected (Ratio {ir:.2f}:1). Minority class has {f_min} samples."

    return {
        "is_balanced": is_balanced,
        "status": status,
        "num_classes": n_classes,
        "total_samples": total_samples,
        "min_class_frequency": f_min,
        "max_class_frequency": f_max,
        "imbalance_ratio": ir,
        "normalized_entropy": norm_entropy,
        "message": message,
        "warning": warning,
        "class_distribution": counts,
    }


class DatasetService:
    @staticmethod
    def store_dataset(dataset_id: str, df: pd.DataFrame, filename: str) -> Dict[str, Any]:
        """
        Store uploaded DataFrame in store.
        Automatically detects and excludes 100% empty columns,
        maintaining both raw and cleaned DataFrame views.
        """
        excluded_info = detect_empty_columns(df)
        excluded_col_names = [item["column_name"] for item in excluded_info]

        if excluded_col_names:
            clean_df = df.drop(columns=excluded_col_names).copy()
        else:
            clean_df = df.copy()

        DATASET_STORE[dataset_id] = {
            "id": dataset_id,
            "filename": filename,
            "raw_df": df,
            "df": clean_df,
            "excluded_columns": excluded_info,
            "configured": False,
            "trained": False,
            "preprocessed_data": None,
            "trained_models": None,
            "report_path": None,
        }
        return DatasetService.get_overview(dataset_id)

    @staticmethod
    def get_dataset(dataset_id: str) -> pd.DataFrame:
        if dataset_id not in DATASET_STORE:
            raise KeyError(f"Dataset '{dataset_id}' not found in active session.")
        return DATASET_STORE[dataset_id]["df"]

    @staticmethod
    def get_raw_dataset(dataset_id: str) -> pd.DataFrame:
        if dataset_id not in DATASET_STORE:
            raise KeyError(f"Dataset '{dataset_id}' not found in active session.")
        return DATASET_STORE[dataset_id].get("raw_df", DATASET_STORE[dataset_id]["df"])

    @staticmethod
    def get_session(dataset_id: str) -> Dict[str, Any]:
        if dataset_id not in DATASET_STORE:
            raise KeyError(f"Dataset '{dataset_id}' not found in active session.")
        return DATASET_STORE[dataset_id]

    @staticmethod
    def get_overview(dataset_id: str) -> Dict[str, Any]:
        """Extract clean dataset statistics, schema preview, and excluded columns inspection."""
        session = DatasetService.get_session(dataset_id)
        df = session["df"]
        raw_df = session.get("raw_df", df)
        excluded = session.get("excluded_columns", [])

        num_cols = list(df.select_dtypes(include=[np.number]).columns)
        cat_cols = list(df.select_dtypes(exclude=[np.number]).columns)

        missing_count = int(df.isna().sum().sum())
        duplicate_count = int(df.duplicated().sum())
        memory_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 3)

        data_types = {col: str(df[col].dtype) for col in df.columns}
        preview = df.head(10).replace({np.nan: None}).to_dict(orient="records")

        return {
            "dataset_id": dataset_id,
            "filename": session["filename"],
            "total_rows": len(df),
            "raw_total_columns": len(raw_df.columns),
            "total_columns": len(df.columns),
            "cleaned_columns_count": len(df.columns),
            "excluded_columns": excluded,
            "excluded_columns_count": len(excluded),
            "column_names": list(df.columns),
            "numerical_columns": num_cols,
            "categorical_columns": cat_cols,
            "missing_value_count": missing_count,
            "duplicate_record_count": duplicate_count,
            "memory_usage_mb": memory_mb,
            "data_types": data_types,
            "preview_rows": preview,
        }

    @staticmethod
    def generate_profile(dataset_id: str) -> Dict[str, Any]:
        """
        Comprehensive automated profiling:
        - Descriptive statistics computed dynamically from data (min, max, mean, median, std, IQR outliers)
        - Excluded columns inspection
        - Mathematically validated class balance analysis
        - Automated Task Identification (Supervised Classification suitability)
        - Target candidate detection
        - Clear scientific disclosures and limitations
        """
        session = DatasetService.get_session(dataset_id)
        df = session["df"]
        raw_df = session.get("raw_df", df)
        excluded = session.get("excluded_columns", [])
        n_rows, n_cols = df.shape

        num_cols = list(df.select_dtypes(include=[np.number]).columns)
        cat_cols = list(df.select_dtypes(exclude=[np.number]).columns)

        stats_dict = {}
        candidate_targets = []
        limitations = []

        # 1. Descriptive statistics & outlier detection (computed dynamically from uploaded data)
        for col in df.columns:
            series = df[col]
            missing = int(series.isna().sum())
            missing_pct = round((missing / n_rows) * 100, 2)
            n_unique = int(series.nunique(dropna=True))

            # Candidate target detection heuristics
            if 2 <= n_unique <= 30 and missing_pct < 20:
                candidate_targets.append(col)
            elif col in cat_cols and n_unique <= 50:
                candidate_targets.append(col)

            if col in num_cols:
                valid_num = series.dropna()
                if len(valid_num) > 0:
                    q25 = float(valid_num.quantile(0.25))
                    q75 = float(valid_num.quantile(0.75))
                    iqr = q75 - q25
                    lower_bound = q25 - 1.5 * iqr
                    upper_bound = q75 + 1.5 * iqr
                    outliers = int(((valid_num < lower_bound) | (valid_num > upper_bound)).sum())

                    # 10-bin histogram for UI distribution chart
                    counts, bin_edges = np.histogram(valid_num, bins=min(10, max(3, n_unique)))
                    hist_data = [
                        {"bin": f"{bin_edges[i]:.2f}-{bin_edges[i+1]:.2f}", "count": int(counts[i])}
                        for i in range(len(counts))
                    ]

                    stats_dict[col] = {
                        "name": col,
                        "data_type": str(series.dtype),
                        "mean": round(float(valid_num.mean()), 4),
                        "median": round(float(valid_num.median()), 4),
                        "mode": float(valid_num.mode()[0]) if len(valid_num.mode()) > 0 else None,
                        "std": round(float(valid_num.std()), 4) if len(valid_num) > 1 else 0.0,
                        "min": round(float(valid_num.min()), 4),
                        "q25": round(q25, 4),
                        "q75": round(q75, 4),
                        "max": round(float(valid_num.max()), 4),
                        "empirical_range": f"{float(valid_num.min()):.2f} - {float(valid_num.max()):.2f}",
                        "missing_count": missing,
                        "missing_percentage": missing_pct,
                        "unique_count": n_unique,
                        "outlier_count": outliers,
                        "distribution": hist_data,
                    }
                else:
                    stats_dict[col] = {
                        "name": col,
                        "data_type": str(series.dtype),
                        "min": None,
                        "max": None,
                        "mean": None,
                        "median": None,
                        "std": 0.0,
                        "empirical_range": "N/A",
                        "missing_count": missing,
                        "missing_percentage": missing_pct,
                        "unique_count": 0,
                        "outlier_count": 0,
                        "distribution": [],
                    }
            else:
                # Categorical column summary
                top_cats = series.value_counts(dropna=True).head(10).to_dict()
                stats_dict[col] = {
                    "name": col,
                    "data_type": str(series.dtype),
                    "mean": None,
                    "median": None,
                    "mode": str(series.mode()[0]) if len(series.mode()) > 0 else None,
                    "std": None,
                    "min": None,
                    "q25": None,
                    "q75": None,
                    "max": None,
                    "empirical_range": f"{n_unique} unique categories",
                    "missing_count": missing,
                    "missing_percentage": missing_pct,
                    "unique_count": n_unique,
                    "outlier_count": 0,
                    "distribution": [{"bin": str(k), "count": int(v)} for k, v in top_cats.items()],
                }

        # 2. Correlation matrix (for numerical columns)
        if len(num_cols) > 1:
            corr_df = df[num_cols].corr().round(4).fillna(0.0)
            corr_matrix = corr_df.to_dict()
        else:
            corr_matrix = {}

        # 3. Recommended Target Determination
        recommended_target = None
        for cand in candidate_targets:
            if cand.lower() in ["label", "target", "class", "species", "category", "outcome", "diagnosis"]:
                recommended_target = cand
                break
        if not recommended_target and len(candidate_targets) > 0:
            recommended_target = candidate_targets[-1]

        task_info = {}
        target_dist = None
        balance_info: Dict[str, Any] = {}

        if recommended_target:
            target_series = df[recommended_target].dropna()
            n_classes = target_series.nunique()
            counts = target_series.value_counts().to_dict()
            target_dist = {str(k): int(v) for k, v in counts.items()}

            # Mathematically valid class imbalance detection
            balance_info = analyze_class_balance(target_dist)

            if n_classes >= 2:
                task_info = {
                    "task_type": "Classification",
                    "subtype": "Binary Classification" if n_classes == 2 else "Multiclass Classification",
                    "num_classes": n_classes,
                    "suitable_for_qknn": True,
                    "reason": f"Target column '{recommended_target}' has {n_classes} discrete categories suitable for Supervised Quantum KNN classification.",
                }
            else:
                task_info = {
                    "task_type": "Degenerate Target",
                    "suitable_for_qknn": False,
                    "reason": f"Column '{recommended_target}' has only {n_classes} distinct class. Supervised classification requires at least 2 distinct classes.",
                }
                limitations.append("Classification requires at least 2 target classes.")
        elif len(num_cols) == len(df.columns) and len(num_cols) > 1:
            task_info = {
                "task_type": "Regression / Clustering / Statistical Analysis",
                "suitable_for_qknn": False,
                "reason": "All columns appear to be continuous numerical features. The Quantum KNN classifier is currently implemented for Supervised Classification only.",
            }
            limitations.append("Continuous regression targets are not directly supported by this QKNN classification model.")
        else:
            task_info = {
                "task_type": "General Statistical Analysis",
                "suitable_for_qknn": False,
                "reason": "No discrete classification target column was automatically identifiable. Please select or provide a labeled target column.",
            }
            limitations.append("No automatic classification target detected. Select a target column to proceed.")

        # Cleaned dataset structural breakdown
        input_feature_names = [c for c in df.columns if c != recommended_target]
        dataset_structure = {
            "total_raw_columns": len(raw_df.columns),
            "cleaned_total_columns": len(df.columns),
            "input_features_count": len(input_feature_names),
            "target_columns_count": 1 if recommended_target else 0,
            "excluded_columns_count": len(excluded),
            "excluded_columns": excluded,
            "input_feature_names": input_feature_names,
            "target_column": recommended_target,
            "total_rows": n_rows,
        }

        # Clear research limitations
        if len(input_feature_names) > 4:
            limitations.append(
                f"Uploaded dataset contains {len(input_feature_names)} input features. "
                "Simulating quantum circuits scales exponentially ($2^N$ amplitudes), so feature selection/PCA "
                "maps data to 4 to 8 qubits for quantum simulator execution."
            )
        if n_rows > 300:
            limitations.append(
                f"Uploaded dataset contains {n_rows} instances. Configurable stratified sampling tiers "
                "(Quick Preview: 200, Standard: 500, Extended: 1000, Full: all records) are available to balance evaluation depth with CPU simulation time."
            )

        return {
            "dataset_id": dataset_id,
            "task_identification": task_info,
            "candidate_target_columns": candidate_targets,
            "recommended_target": recommended_target,
            "dataset_structure": dataset_structure,
            "descriptive_statistics": stats_dict,
            "correlation_matrix": corr_matrix,
            "target_distribution": target_dist,
            "class_balance_analysis": balance_info,
            "class_imbalance_warning": balance_info.get("warning"),
            "class_balance_status": balance_info.get("message"),
            "excluded_columns": excluded,
            "limitations": limitations,
        }
