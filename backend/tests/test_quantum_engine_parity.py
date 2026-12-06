"""Regression tests proving legacy imports execute the canonical quantum code."""
import numpy as np
import pytest

from backend.core.quantum_similarity import QuantumSimilarityEngine as CanonicalEngine
from backend.quantum.qknn_engine import (
    FEATURE_MAP_REGISTRY,
    QuantumSimilarityEngine as LegacyEngine,
)


@pytest.mark.parametrize("feature_map", ["z", "zz", "pauli", "hybrid", "paper_hybrid"])
def test_legacy_engine_matches_canonical_engine(feature_map):
    canonical = CanonicalEngine(feature_map_name=feature_map, n_wires=3, depth=1)
    legacy = LegacyEngine(feature_map=feature_map, n_wires=3, depth=1)
    x_query = np.array([0.2, -0.4, 0.7])
    x_train = np.array([[0.1, 0.3, -0.2], [-0.5, 0.4, 0.9]])

    assert FEATURE_MAP_REGISTRY[feature_map] is canonical.feature_map_func
    assert np.allclose(
        canonical.get_quantum_state(x_query), legacy.get_quantum_state(x_query), atol=1e-10
    )

    canonical_fidelity, canonical_distance = canonical.compute_fidelity_matrix(
        x_query.reshape(1, -1), x_train
    )
    legacy_fidelity, legacy_distance = legacy.compute_fidelity_matrix(
        x_query.reshape(1, -1), x_train
    )
    assert np.allclose(canonical_fidelity, legacy_fidelity, atol=1e-10)
    assert np.allclose(canonical_distance, legacy_distance, atol=1e-10)
    assert legacy.get_circuit_metadata()["cnot_gates"] == canonical.get_circuit_metadata()["entangling_gates"]
