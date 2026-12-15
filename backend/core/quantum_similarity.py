"""
Quantum Similarity & Inversion Overlap Engine (Phase 6)
Implements the Quantum State Inversion Overlap circuit from Figure 7 of the IEEE paper:
|0...0> ---> U(x_test) ---> U†(x_train) ---> Measure Ground State |0...0>
Transition probability P(|0...0>) yields the exact Quantum State Fidelity F.
Quantum distance is computed as D_Q = 1 - F.
"""
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pennylane as qml
from backend.core.quantum_circuits import (
    get_circuit_ascii as render_circuit_ascii,
    get_circuit_metadata as circuit_metadata,
    get_feature_map,
)


class QuantumSimilarityEngine:
    """
    Computes quantum state fidelities and distances using PennyLane.
    Provides both individual circuit execution (for verification/visualization)
    and vectorized batch statevector overlap (for fast matrix computation).
    """

    def __init__(self, feature_map_name: str = "hybrid", n_wires: int = 4, depth: int = 1):
        self.feature_map_name = feature_map_name.lower().strip()
        self.n_wires = n_wires
        self.depth = depth
        self.feature_map_func = get_feature_map(self.feature_map_name)
        # Compatibility aliases used by the former standalone quantum engine.
        self.map_func = self.feature_map_func
        self.wires = list(range(self.n_wires))
        self.dev = qml.device("default.qubit", wires=self.n_wires)

        # Build QNode for single pair inversion circuit (Fig. 7 in paper)
        self._build_inversion_qnode()
        # Build QNode for single sample statevector generation
        self._build_state_qnode()

    def _build_inversion_qnode(self):
        """Construct the inversion circuit QNode matching Figure 7."""
        wires = self.wires
        feature_map = self.feature_map_func
        depth = self.depth

        @qml.qnode(self.dev)
        def inversion_circuit(x_test: np.ndarray, x_train: np.ndarray):
            # 1. Forward encoding of test instance: U(x_test)|0>
            feature_map(x_test, wires=wires, depth=depth)
            # 2. Adjoint encoding of training instance: U†(x_train)
            qml.adjoint(feature_map)(x_train, wires=wires, depth=depth)
            # 3. Probability measurement in computational basis
            return qml.probs(wires=wires)

        self._inversion_circuit = inversion_circuit

    def _build_state_qnode(self):
        """Construct statevector QNode for fast batch kernel computation."""
        wires = self.wires
        feature_map = self.feature_map_func
        depth = self.depth

        @qml.qnode(self.dev)
        def state_circuit(x: np.ndarray):
            feature_map(x, wires=wires, depth=depth)
            return qml.state()

        self._state_circuit = state_circuit

    def compute_pair_fidelity(
        self, x1: np.ndarray, x2: np.ndarray, use_inversion_circuit: bool = True
    ) -> float:
        """
        Compute quantum state fidelity between two feature vectors.
        P(|0...0>) = |<Phi(x2)|Phi(x1)>|^2.
        F is guaranteed to be in [0.0, 1.0].
        """
        if use_inversion_circuit:
            probs = self._inversion_circuit(x1, x2)
            # Ground state |0...0> is the first element of probabilities
            fidelity = float(probs[0])
        else:
            state1 = self._state_circuit(x1)
            state2 = self._state_circuit(x2)
            inner_prod = np.vdot(state2, state1)
            fidelity = float(np.abs(inner_prod) ** 2)

        # Numerical clamping to [0, 1]
        return float(np.clip(fidelity, 0.0, 1.0))

    def compute_quantum_distance(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """
        Compute quantum distance metric: D_Q = 1 - Fidelity.
        D_Q is in [0.0, 1.0], where 0 indicates identical quantum states.
        """
        fidelity = self.compute_pair_fidelity(x1, x2)
        return float(np.clip(1.0 - fidelity, 0.0, 1.0))

    def get_quantum_state(self, x: np.ndarray) -> np.ndarray:
        """Return a normalized statevector for compatibility and inspection."""
        state = np.asarray(self._state_circuit(np.asarray(x, dtype=np.float64)), dtype=np.complex128)
        norm = float(np.linalg.norm(state))
        return state / norm if norm else state

    def compute_statevectors(self, X: np.ndarray) -> np.ndarray:
        """
        Compute normalized statevectors for all samples in X.
        Uses PennyLane parameter broadcasting when X has >= 2 samples,
        falling back to per-sample evaluation when needed.
        Returns matrix of shape (N, 2^n_wires).
        """
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        n_samples = len(X_arr)
        state_dim = 2 ** self.n_wires
        if n_samples == 0:
            return np.zeros((0, state_dim), dtype=np.complex128)

        if n_samples >= 2:
            try:
                states = np.asarray(self._state_circuit(X_arr.T), dtype=np.complex128)
                if states.shape == (n_samples, state_dim):
                    norms = np.linalg.norm(states, axis=1, keepdims=True)
                    safe_norms = np.where(norms == 0.0, 1.0, norms)
                    return states / safe_norms
            except Exception:
                pass

        states = np.zeros((n_samples, state_dim), dtype=np.complex128)
        for i in range(n_samples):
            states[i] = self.get_quantum_state(X_arr[i])
        return states

    def get_circuit_ascii(self, sample_features: Optional[np.ndarray] = None) -> str:
        """Return the canonical feature-map circuit drawing for this engine."""
        return render_circuit_ascii(
            self.feature_map_name,
            n_qubits=self.n_wires,
            features=sample_features,
            depth=self.depth,
        )

    def get_circuit_metadata(self) -> Dict[str, Any]:
        """Return canonical circuit telemetry plus the legacy CNOT alias."""
        metadata = circuit_metadata(
            self.feature_map_name,
            n_qubits=self.n_wires,
            depth=self.depth,
        )
        metadata["cnot_gates"] = metadata["entangling_gates"]
        return metadata

    def compute_fidelity_matrix(
        self,
        X_query: np.ndarray,
        X_train: np.ndarray,
        states_train: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Vectorized computation of the pairwise fidelity matrix between X_query and X_train.
        F_ij = |<Phi(X_train_j)|Phi(X_query_i)>|^2
        Distance matrix: D_ij = 1 - F_ij.
        """
        # Compute states
        states_query = self.compute_statevectors(X_query)
        if states_train is None:
            states_train = self.compute_statevectors(X_train)

        # Inner products: (N_query, N_train) computed in chunks on large datasets
        # inner_products[i, j] = <states_train[j] | states_query[i]>
        n_query = len(states_query)
        n_train = len(states_train)
        train_conj_t = states_train.conj().T
        if n_query * n_train <= 2_000_000:
            inner_products = np.matmul(states_query, train_conj_t)
            fidelities = np.clip(np.abs(inner_products) ** 2, 0.0, 1.0)
        else:
            fidelities = np.empty((n_query, n_train), dtype=np.float64)
            chunk_size = max(1, 2_000_000 // max(1, n_train))
            for start in range(0, n_query, chunk_size):
                end = min(start + chunk_size, n_query)
                inner_chunk = np.matmul(states_query[start:end], train_conj_t)
                fidelities[start:end] = np.clip(np.abs(inner_chunk) ** 2, 0.0, 1.0)

        distances = np.clip(1.0 - fidelities, 0.0, 1.0)

        return fidelities, distances
