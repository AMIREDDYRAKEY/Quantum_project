"""Compatibility layer for the former standalone quantum engine.

The canonical circuit definitions and fidelity implementation now live in
``backend.core``. This module preserves legacy imports and constructor names
without maintaining a divergent implementation.
"""
from typing import Optional

from backend.core.quantum_circuits import (
    FEATURE_MAPS,
    angle_feature_map,
    hybrid_feature_map,
    paper_hybrid_feature_map,
    pauli_feature_map,
    z_feature_map,
    zz_feature_map,
)
from backend.core.quantum_similarity import QuantumSimilarityEngine as _CanonicalQuantumSimilarityEngine


# Legacy clients imported this registry directly. It intentionally references
# the canonical dictionary, so future feature-map additions cannot drift.
FEATURE_MAP_REGISTRY = FEATURE_MAPS


class QuantumSimilarityEngine(_CanonicalQuantumSimilarityEngine):
    """Backward-compatible constructor for the canonical similarity engine."""

    def __init__(
        self,
        feature_map: str = "hybrid",
        n_wires: int = 4,
        depth: int = 1,
        *,
        feature_map_name: Optional[str] = None,
    ):
        super().__init__(
            feature_map_name=feature_map_name or feature_map,
            n_wires=n_wires,
            depth=depth,
        )


__all__ = [
    "FEATURE_MAP_REGISTRY",
    "QuantumSimilarityEngine",
    "angle_feature_map",
    "z_feature_map",
    "zz_feature_map",
    "pauli_feature_map",
    "hybrid_feature_map",
    "paper_hybrid_feature_map",
]
