"""Tests for generalized dataset-adaptive QKNN preprocessing, tuning, invariance, and inference."""
import io
import numpy as np
import pandas as pd
import pytest

from backend.core.adaptive_hybrid_qknn import AdaptiveHybridQKNN
from backend.core.evaluation import assert_metric_invariants
from backend.preprocessing.data_preprocessor import DataPreprocessor
from backend.services.dataset_service import DatasetService
from backend.services.training_service import TrainingService
from backend.utils.file_parser import parse_and_store_file


def test_mixed_categorical_missing_and_file_upload_pipeline():
    """Verify CSV and Excel ingestion, mixed numeric/categorical imputation, and live categorical inference."""
    rng = np.random.RandomState(42)
    n = 120
    region = rng.choice(["Urban", "Suburban", "Rural"], size=n)
    plan = rng.choice(["Basic", "Pro"], size=n)
    f1 = rng.normal(0, 1, size=n) + (region == "Urban") * 1.8 - (region == "Rural") * 1.5
    f2 = rng.normal(0, 1, size=n) + (plan == "Pro") * 1.4
    target = np.where(f1 + 0.8 * f2 > 0.2, "HighValue", "Standard")

    f1[0] = np.nan
    f1[5] = np.inf
    region[3] = None

    df = pd.DataFrame(
        {
            "income_score": f1,
            "usage_index": f2,
            "region": region,
            "plan_tier": plan,
            "segment": target,
        }
    )

    # Check both CSV and XLSX parser support when openpyxl is available
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    ds_csv, parsed_csv, _ = parse_and_store_file("mixed_test.csv", csv_bytes)
    DatasetService.store_dataset(ds_csv, parsed_csv, "mixed_test.csv")

    try:
        import openpyxl  # noqa: F401
        xlsx_buf = io.BytesIO()
        df.to_excel(xlsx_buf, index=False)
        ds_xlsx, parsed_xlsx, _ = parse_and_store_file("mixed_test.xlsx", xlsx_buf.getvalue())
        DatasetService.store_dataset(ds_xlsx, parsed_xlsx, "mixed_test.xlsx")
        assert len(parsed_xlsx) == n
    except ImportError:
        pass

    prep = DataPreprocessor.configure_and_preprocess(
        dataset_id=ds_csv,
        target_column="segment",
        max_features=4,
        sample_size="full",
        random_state=42,
    )
    assert set(prep["categorical_features_encoded"]) == {"region", "plan_tier"}

    res = TrainingService.train_and_evaluate(ds_csv, k=3, feature_map="adaptive")
    assert_metric_invariants(res["adaptive_hybrid_qknn"])
    assert_metric_invariants(res["classical_knn"])
    assert "adaptive_selected_config" in res["evaluation_configuration"]

    # Live categorical inference including seen and unseen categories
    pred_seen = TrainingService.predict_single(
        ds_csv,
        {"income_score": 1.5, "usage_index": 1.2, "region": "Urban", "plan_tier": "Pro"},
        model_type="adaptive",
    )
    assert pred_seen["selected_feature_map"] == "adaptive"
    assert pred_seen["predicted_class"] in prep["classes"]

    pred_unseen = TrainingService.predict_single(
        ds_csv,
        {"income_score": -1.5, "usage_index": -1.0, "region": "UnknownCity", "plan_tier": "Basic"},
        model_type="adaptive",
    )
    assert pred_unseen["predicted_class"] in prep["classes"]


def test_zero_data_leakage_strict_test_isolation():
    """Altering held-out X_test must never change preprocessing fits or CV-selected AH-QKNN params."""
    rng = np.random.RandomState(7)
    X_tr = rng.normal(size=(40, 4))
    y_tr = (X_tr[:, 0] + X_tr[:, 1] > 0).astype(int)

    X_te_clean = rng.normal(size=(15, 4))
    X_te_corrupt = X_te_clean * 100.0 + 500.0

    m1 = AdaptiveHybridQKNN(candidate_feature_maps=["z", "hybrid"], candidate_k=[1, 3, 5], random_state=7)
    m1.fit(2.0 * np.arctan(X_tr), y_tr, X_train_features=X_tr)
    _ = m1.predict(2.0 * np.arctan(X_te_clean), X_test_features=X_te_clean)

    m2 = AdaptiveHybridQKNN(candidate_feature_maps=["z", "hybrid"], candidate_k=[1, 3, 5], random_state=7)
    m2.fit(2.0 * np.arctan(X_tr), y_tr, X_train_features=X_tr)
    _ = m2.predict(2.0 * np.arctan(X_te_corrupt), X_test_features=X_te_corrupt)

    assert m1.best_feature_map == m2.best_feature_map
    assert m1.best_k == m2.best_k
    assert m1.best_gamma == m2.best_gamma
    assert m1.best_scale_mode == m2.best_scale_mode
    assert np.allclose(m1.angle_scale_vector_, m2.angle_scale_vector_)


def test_small_and_imbalanced_datasets_robustness():
    """Ensure small multiclass datasets and strongly imbalanced binary datasets train cleanly."""
    # 1. Small dataset (N=16, 3 classes including singleton)
    df_small = pd.DataFrame(
        {
            "a": [0.1, 0.2, 0.3, 0.4, 0.5, 2.0, 2.1, 2.2, 2.3, 2.4, 5.0, 5.1, 5.2, 5.3, 5.4, 9.0],
            "b": [1.0, 1.1, 1.2, 1.3, 1.4, 0.1, 0.2, 0.3, 0.4, 0.5, 3.0, 3.1, 3.2, 3.3, 3.4, 9.0],
            "y": ["c0"] * 5 + ["c1"] * 5 + ["c2"] * 5 + ["c3"],
        }
    )
    DatasetService.store_dataset("small_edge_ds", df_small, "small.csv")
    prep_small = DataPreprocessor.configure_and_preprocess(
        "small_edge_ds", target_column="y", max_features=2, sample_size="full", random_state=42
    )
    assert len(prep_small["warnings"]) > 0
    res_small = TrainingService.train_and_evaluate("small_edge_ds", k=3, feature_map="adaptive")
    assert_metric_invariants(res_small["adaptive_hybrid_qknn"])

    # 2. Imbalanced binary dataset (~85:15 ratio)
    rng = np.random.RandomState(19)
    n_maj, n_min = 120, 20
    X_maj = rng.normal(loc=-1.0, scale=0.8, size=(n_maj, 4))
    X_min = rng.normal(loc=1.3, scale=0.8, size=(n_min, 4))
    df_imb = pd.DataFrame(
        np.vstack([X_maj, X_min]),
        columns=["f1", "f2", "f3", "f4"],
    )
    df_imb["label"] = ["Negative"] * n_maj + ["Positive"] * n_min
    DatasetService.store_dataset("imb_binary_ds", df_imb, "imbalanced.csv")
    prep_imb = DataPreprocessor.configure_and_preprocess(
        "imb_binary_ds", target_column="label", max_features=4, sample_size="full", random_state=42
    )
    assert prep_imb["imbalance_info"]["is_imbalanced"] is True
    assert prep_imb["imbalance_info"]["imbalance_ratio"] >= 5.0

    res_imb = TrainingService.train_and_evaluate("imb_binary_ds", k=3, feature_map="adaptive")
    assert_metric_invariants(res_imb["adaptive_hybrid_qknn"])
    assert res_imb["adaptive_hybrid_qknn"]["f1_macro"] >= 0.85


def test_large_dataset_chunked_kfold_and_similarity():
    """Verify AdaptiveHybridQKNN scales cleanly above the 2500-row threshold on both subsampled LOOCV and explicit chunked K-Fold."""
    rng = np.random.RandomState(99)
    n_train = 3100
    n_test = 150
    centers = np.array([[0.0, 0.0, 0.0, 0.0], [2.2, 2.2, -1.0, 0.5], [-2.0, 2.0, 1.5, -1.2]])
    y_tr = rng.randint(0, 3, size=n_train)
    y_te = rng.randint(0, 3, size=n_test)
    X_tr = centers[y_tr] + rng.normal(scale=0.55, size=(n_train, 4))
    X_te = centers[y_te] + rng.normal(scale=0.55, size=(n_test, 4))

    model_fast = AdaptiveHybridQKNN(
        candidate_feature_maps=["z", "hybrid"],
        candidate_k=[3, 5],
        candidate_gammas=[0.5, 1.0],
        weighting_scheme="auto",
        n_wires=4,
        random_state=99,
    )
    eval_fast = model_fast.evaluate(
        2.0 * np.arctan(X_tr),
        y_tr,
        2.0 * np.arctan(X_te),
        y_te,
        X_train_features=X_tr,
        X_test_features=X_te,
    )
    assert eval_fast["cv_results"]["cv_strategy"] == "stratified_subsampled_loocv"
    assert eval_fast["cv_results"]["cv_tuning_samples"] == 2000
    assert model_fast.states_train_.shape[0] == n_train
    assert eval_fast["accuracy"] >= 0.90

    model_kfold = AdaptiveHybridQKNN(
        candidate_feature_maps=["z"],
        candidate_k=[3],
        candidate_gammas=[1.0],
        weighting_scheme="fidelity",
        optimize_encoding=False,
        cv_strategy="kfold",
        n_wires=4,
        cv_folds=2,
        random_state=99,
    )
    eval_kfold = model_kfold.evaluate(
        2.0 * np.arctan(X_tr),
        y_tr,
        2.0 * np.arctan(X_te),
        y_te,
        X_train_features=X_tr,
        X_test_features=X_te,
    )
    assert eval_kfold["cv_results"]["cv_strategy"] == "2fold_cv"
    assert eval_kfold["accuracy"] >= 0.90
