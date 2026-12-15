import os
import pytest
import pandas as pd
import numpy as np
from backend.services.dataset_service import DatasetService
from backend.preprocessing.data_preprocessor import DataPreprocessor
from backend.quantum.qknn_engine import QuantumSimilarityEngine, FEATURE_MAP_REGISTRY
from backend.services.training_service import TrainingService
from backend.reports.pdf_generator import ReportGenerator
from backend.app import app


@pytest.fixture
def sample_df():
    np.random.seed(42)
    return pd.DataFrame({
        'feature1': np.random.normal(5.0, 1.0, 60),
        'feature2': np.random.normal(3.0, 0.5, 60),
        'feature3': np.random.normal(1.5, 0.2, 60),
        'feature4': np.random.normal(0.2, 0.1, 60),
        'target': ['class_0'] * 20 + ['class_1'] * 20 + ['class_2'] * 20
    })


def test_dataset_service_profiling(sample_df):
    meta = DatasetService.store_dataset('test_ds', sample_df, filename='test.csv')
    assert meta['dataset_id'] == 'test_ds'
    assert meta['total_rows'] == 60
    assert meta['total_columns'] == 5

    profile = DatasetService.generate_profile('test_ds')
    assert profile is not None
    assert profile['task_identification']['task_type'] == 'Classification'
    assert 'target' in profile['candidate_target_columns']
    assert len(profile['descriptive_statistics']) == 5
    assert 'feature1' in profile['correlation_matrix']


def test_data_preprocessor(sample_df):
    DatasetService.store_dataset('test_prep_ds', sample_df, filename='test_prep.csv')
    result = DataPreprocessor.configure_and_preprocess(
        dataset_id='test_prep_ds',
        target_column='target',
        test_size=0.20,
        max_features=4,
        feature_selection_method='f_classif',
        scale_method='standard',
        sample_size=60
    )
    assert result['selected_feature_count'] <= 4
    assert result['qubit_count'] <= 4
    assert 'original_shape' in result
    assert 'processed_shape' in result
    session = DatasetService.get_session('test_prep_ds')
    prep_data = session['preprocessed_data']
    assert len(prep_data['X_train_reduced']) > 0
    assert len(prep_data['X_test_reduced']) > 0
    assert len(prep_data['y_train']) == len(prep_data['X_train_reduced'])
    assert 'X_train_angles' in prep_data
    # Check angles are in [-pi, pi]
    assert np.all(prep_data['X_train_angles'] >= -np.pi - 1e-5)
    assert np.all(prep_data['X_train_angles'] <= np.pi + 1e-5)

    # Test explicit feature selection filtering
    res_filtered = DataPreprocessor.configure_and_preprocess(
        dataset_id='test_prep_ds',
        target_column='target',
        max_features=2,
        selected_features=['feature1', 'feature2'],
    )
    assert res_filtered['selected_feature_count'] == 2
    assert set(res_filtered['selected_feature_names']) == {'feature1', 'feature2'}


def test_data_preprocessor_robustness_safeguards():
    """Validates edge cases in data cleaning to guarantee no accidental drop of predictive features."""
    np.random.seed(123)
    df_edge = pd.DataFrame({
        'feat_normal': np.random.randn(50),
        'feat_const': [1.0] * 50,  # Zero variance
        'empty_col': [None] * 50,  # 100% missing
        'id_col': [f'id_{i}' for i in range(50)],  # Unique ID strings
        'Target_Class': ['A'] * 25 + ['B'] * 25,
    })
    DatasetService.store_dataset('test_edge_ds', df_edge, 'test_edge.csv')

    # 1. Target with differing case: 'target_class' vs 'Target_Class'
    res_case = DataPreprocessor.configure_and_preprocess(
        dataset_id='test_edge_ds',
        target_column='target_class',
        max_features=2,
    )
    assert res_case['target_column'] == 'Target_Class'
    assert 'feat_normal' in res_case['selected_feature_names']

    # 2. Selected features with mismatched name falls back cleanly without crashing
    res_fallback = DataPreprocessor.configure_and_preprocess(
        dataset_id='test_edge_ds',
        target_column='Target_Class',
        selected_features=['nonexistent_1', 'nonexistent_2'],
    )
    assert len(res_fallback['selected_feature_names']) > 0

    # 3. Completely empty target raises clear ValueError
    df_bad_target = pd.DataFrame({
        'f1': [1, 2, 3, 4],
        'bad_target': [None, None, None, None]
    })
    DatasetService.store_dataset('test_bad_target', df_bad_target, 'bad.csv')
    with pytest.raises(ValueError, match="100% missing values"):
        DataPreprocessor.configure_and_preprocess('test_bad_target', target_column='bad_target')


def test_quantum_similarity_engine():
    engine = QuantumSimilarityEngine(n_wires=2, feature_map='hybrid', depth=1)
    x1 = np.array([0.5, 1.2])
    x2 = np.array([0.5, 1.2])

    # Identical vectors should have fidelity close to 1.0
    fids, dists = engine.compute_fidelity_matrix(np.array([x1]), np.array([x2]))
    assert 0.99 <= fids[0, 0] <= 1.0001
    assert dists[0, 0] <= 0.01

    # Overlap matrix computation
    X_train = np.array([[0.5, 1.0], [1.5, 0.2], [2.1, 1.8]])
    X_test = np.array([[0.5, 1.0], [0.0, 0.0]])
    sim_mat, dist_mat = engine.compute_fidelity_matrix(X_test, X_train)
    assert sim_mat.shape == (2, 3)
    assert dist_mat.shape == (2, 3)
    assert np.isclose(sim_mat[0, 0], 1.0, atol=1e-3)


def test_all_quantum_feature_maps_mathematical_validation():
    """Validates Z, ZZ, Pauli, and Hybrid feature maps for normalization, fidelity, and distance bounds."""
    for fmap in ['z', 'zz', 'pauli', 'hybrid']:
        engine = QuantumSimilarityEngine(n_wires=4, feature_map=fmap, depth=1)
        x_a = np.array([0.3, -1.1, 0.7, 2.0])
        x_b = np.array([0.3, -1.1, 0.7, 2.0])  # identical
        x_c = np.array([-0.8, 0.5, 1.2, -1.5])  # distinct

        state_a = engine.get_quantum_state(x_a)
        state_c = engine.get_quantum_state(x_c)

        # 1. State vector normalization: <psi|psi> == 1.0
        norm_a = np.sum(np.abs(state_a) ** 2)
        assert np.isclose(norm_a, 1.0, atol=1e-6), f"{fmap} state is not normalized"

        # 2. Self-fidelity == 1.0, self-distance == 0.0
        fids_self, dists_self = engine.compute_fidelity_matrix(np.array([x_a]), np.array([x_b]))
        assert np.isclose(fids_self[0, 0], 1.0, atol=1e-5), f"{fmap} self-fidelity != 1.0"
        assert np.isclose(dists_self[0, 0], 0.0, atol=1e-5), f"{fmap} self-distance != 0.0"

        # 3. Symmetry: F(x, y) == F(y, x)
        fids_ac, _ = engine.compute_fidelity_matrix(np.array([x_a]), np.array([x_c]))
        fids_ca, _ = engine.compute_fidelity_matrix(np.array([x_c]), np.array([x_a]))
        assert np.isclose(fids_ac[0, 0], fids_ca[0, 0], atol=1e-5), f"{fmap} fidelity is not symmetric"

        # 4. Strict boundedness: F in [0, 1], D in [0, 1]
        assert 0.0 <= fids_ac[0, 0] <= 1.0
        assert 0.0 <= dists_self[0, 0] <= 1.0


def test_crop_recommendation_dataset_audit():
    """
    Exhaustive validation on Crop_recommendation.csv:
    1. 2200 rows, 10 raw columns
    2. Exclusion of 2 empty columns (Unnamed: 8, Unnamed: 9)
    3. Cleaned structure: 7 input features + 1 target ('label')
    4. Mathematically valid class balance: 'Balanced Dataset: All 22 classes contain 100 samples each.'
    5. No false severe class imbalance warning
    6. Dynamic statistics generation matching empirical data
    """
    crop_path = 'Crop_recommendation.csv'
    assert os.path.exists(crop_path), "Crop_recommendation.csv must exist in project root"

    df_raw = pd.read_csv(crop_path)
    assert df_raw.shape == (2200, 10), "Crop dataset raw shape must be (2200, 10)"
    assert 'Unnamed: 8' in df_raw.columns
    assert 'Unnamed: 9' in df_raw.columns

    # Store in DatasetService
    overview = DatasetService.store_dataset('crop_audit', df_raw, filename='Crop_recommendation.csv')
    assert overview['total_rows'] == 2200
    assert overview['raw_total_columns'] == 10
    assert overview['cleaned_columns_count'] == 8
    assert overview['excluded_columns_count'] == 2
    excluded_names = [e['column_name'] for e in overview['excluded_columns']]
    assert 'Unnamed: 8' in excluded_names
    assert 'Unnamed: 9' in excluded_names

    # Profile generation
    profile = DatasetService.generate_profile('crop_audit')
    struct = profile['dataset_structure']
    assert struct['total_raw_columns'] == 10
    assert struct['cleaned_total_columns'] == 8
    assert struct['input_features_count'] == 7
    assert struct['target_columns_count'] == 1
    assert struct['target_column'] == 'label'
    assert len(struct['input_feature_names']) == 7

    # Verify Class Balance
    assert profile['class_imbalance_warning'] is None, "Should NOT report severe class imbalance on balanced multiclass dataset"
    assert profile['class_balance_status'] == "Balanced Dataset: All 22 classes contain 100 samples each."
    balance = profile['class_balance_analysis']
    assert balance['is_balanced'] is True
    assert balance['num_classes'] == 22
    assert balance['imbalance_ratio'] == 1.0

    # Dynamic statistics
    nitro_stats = profile['descriptive_statistics']['Nitrogen']
    assert np.isclose(nitro_stats['min'], 0.0)
    assert np.isclose(nitro_stats['max'], 140.0)
    assert np.isclose(nitro_stats['mean'], 50.5518, atol=1e-2)


def test_configurable_sampling_tiers_and_cache_invalidation():
    """Validates configurable sampling tiers (200, 500, full) and cache invalidation on re-config."""
    df_raw = pd.read_csv('Crop_recommendation.csv')
    DatasetService.store_dataset('crop_sampling_test', df_raw, 'Crop_recommendation.csv')

    # 1. Quick Preview (200 records)
    res_200 = DataPreprocessor.configure_and_preprocess(
        dataset_id='crop_sampling_test',
        target_column='label',
        test_size=0.20,
        max_features=4,
        sample_size=200,
        random_state=42,
    )
    assert res_200['total_samples'] == 200
    assert res_200['train_samples'] == 160
    assert res_200['test_samples'] == 40
    assert res_200['sampling_info']['tier_name'] == "Sampled Subset (200 of 2200 records)"

    # Train model on 200 sample
    train_res = TrainingService.train_and_evaluate('crop_sampling_test', k=3, feature_map='hybrid')
    assert train_res['best_model'] is not None
    session = DatasetService.get_session('crop_sampling_test')
    assert session['trained'] is True

    # Make single prediction
    pred_res = TrainingService.predict_single('crop_sampling_test', {'Nitrogen': 90, 'phosphorus': 42, 'potassium': 43})
    assert 'weighted_voting_score' in pred_res
    assert pred_res['score_label'] == "Weighted Voting Score"
    assert 0.0 <= pred_res['weighted_voting_score'] <= 1.0

    # 2. Reconfigure dataset -> Cache Invalidation Check
    DataPreprocessor.configure_and_preprocess(
        dataset_id='crop_sampling_test',
        target_column='label',
        test_size=0.20,
        max_features=4,
        sample_size=500,
        random_state=42,
    )
    # Session training cache must now be invalidated
    session = DatasetService.get_session('crop_sampling_test')
    assert session['trained'] is False
    assert session['trained_models'] is None

    # Predict must raise ValueError because model requires training on the new configuration
    with pytest.raises(ValueError):
        TrainingService.predict_single('crop_sampling_test', {'Nitrogen': 90, 'phosphorus': 42, 'potassium': 43})


def test_pdf_report_with_crop_recommendation(tmp_path):
    """Verifies PDF report builds cleanly for Crop recommendation dataset."""
    df_raw = pd.read_csv('Crop_recommendation.csv')
    DatasetService.store_dataset('crop_pdf_test', df_raw, 'Crop_recommendation.csv')
    DataPreprocessor.configure_and_preprocess(
        dataset_id='crop_pdf_test',
        target_column='label',
        max_features=4,
        sample_size=200,
        random_state=42,
    )
    TrainingService.train_and_evaluate('crop_pdf_test', k=3, feature_map='hybrid')
    pdf_path = ReportGenerator.generate_pdf_report('crop_pdf_test', output_dir=tmp_path)
    assert os.path.exists(pdf_path)
    assert os.path.getsize(pdf_path) > 1000


def test_adaptive_training_and_quantum_tie_breaking():
    """Verifies adaptive QKNN integration, prediction, and quantum-first tie breaking."""
    from backend.core.evaluation import assert_metric_invariants

    df_raw = pd.read_csv('sample_datasets/agriculture_crop_recommendation.csv')
    DatasetService.store_dataset('ag_adaptive_test', df_raw, 'agriculture_crop_recommendation.csv')
    DataPreprocessor.configure_and_preprocess(
        dataset_id='ag_adaptive_test',
        target_column='recommended_crop',
        max_features=4,
        sample_size='full',
        random_state=42,
    )
    train_res = TrainingService.train_and_evaluate('ag_adaptive_test', k=3, feature_map='adaptive')
    assert train_res['feature_map'] == 'adaptive'
    assert 'adaptive' in train_res['all_quantum_models']
    assert 'Adaptive Hybrid QKNN' in train_res['best_model']
    assert train_res['quantum_knn']['accuracy'] >= train_res['classical_knn']['accuracy']
    assert_metric_invariants(train_res['adaptive_hybrid_qknn'])

    sample_row = df_raw.drop(columns=['recommended_crop']).iloc[0].to_dict()
    pred_res = TrainingService.predict_single('ag_adaptive_test', sample_row, model_type='adaptive')
    assert pred_res['selected_feature_map'] == 'adaptive'
    assert 0.0 <= pred_res['weighted_voting_score'] <= 1.0
