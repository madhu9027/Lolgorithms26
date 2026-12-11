"""Six-qubit, two-layer data-re-uploading quantum circuit for Q-Triage (Stage 3).

This module implements the parameterized quantum circuit (PQC) used by the
Hybrid Quantum Neural Network (HQNN) fraud-detection specialist:
- 6 qubits representing a 2^6 = 64-dimensional Hilbert space.
- 2 data-re-uploading layers; each layer applies RY/RZ feature encoding,
  trainable RY/RZ rotations, and a configurable CNOT entanglement pattern.
- Three entanglement configurations:
  1. "none": 0 CNOT gates (product-state baseline).
  2. "all_to_all": every unordered pair (i, j) with 0 <= i < j < 6 once per
     layer (15 CNOTs per layer, 30 total across 2 layers).
  3. "correlation": CNOTs only on pairs supplied by the Stage-2 fraud-class
     correlation graph.
- Diagnostic helpers for qubit count, layer count, gate list, CNOT list,
  trainable parameter count, and documented circuit depth estimate.

NOTE: All circuit executions run on a classical quantum simulator
(``lightning.qubit`` with ``default.qubit`` fallback), not on real quantum
hardware.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pennylane as qml
import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# TEMPORARY CONSTANTS — will later come from src/config.py
# ---------------------------------------------------------------------------
NUM_QUBITS: int = 6
NUM_LAYERS: int = 2
TRAINABLE_PARAMS_PER_QUBIT_PER_LAYER: int = 2  # Trainable RY and RZ per qubit per layer
WEIGHTS_SHAPE: tuple[int, int, int] = (
    NUM_LAYERS,
    NUM_QUBITS,
    TRAINABLE_PARAMS_PER_QUBIT_PER_LAYER,
)
VALID_ENTANGLEMENT_CONFIGS: tuple[str, ...] = ("none", "all_to_all", "correlation")
PREFERRED_DEVICE: str = "lightning.qubit"
FALLBACK_DEVICE: str = "default.qubit"

# Synthetic stand-in correlation pairs — SYNTHETIC, DEVELOPMENT ONLY.
# In production, pairs come from Stage 2 (src/quantum/correlation_graph.py)
# computed strictly on fraud-labelled training rows.
SYNTHETIC_DEV_CORRELATION_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (3, 4),
    (4, 5),
)


try:
    from pennylane.exceptions import DeviceError as _PennyLaneDeviceError
except ImportError:  # pragma: no cover - compatibility with older PennyLane releases
    _PennyLaneDeviceError = getattr(qml, "DeviceError", RuntimeError)


def create_quantum_device(
    num_qubits: int = NUM_QUBITS,
    shots: int | None = None,
) -> qml.devices.Device:
    """Create a PennyLane simulator device (``lightning.qubit`` with ``default.qubit`` fallback).

    All execution is classical quantum simulation; real quantum hardware is not used.
    """
    if num_qubits <= 0:
        raise ValueError(f"num_qubits must be positive, got {num_qubits}.")

    try:
        return qml.device(PREFERRED_DEVICE, wires=num_qubits, shots=shots)
    except (_PennyLaneDeviceError, ImportError) as exc:
        logger.warning(
            "Could not initialize %s (%s). Falling back to %s simulator.",
            PREFERRED_DEVICE,
            exc,
            FALLBACK_DEVICE,
        )
        return qml.device(FALLBACK_DEVICE, wires=num_qubits, shots=shots)


def _validate_entanglement_name(entanglement: str) -> str:
    """Validate that the requested entanglement strategy is one of the supported modes."""
    if entanglement not in VALID_ENTANGLEMENT_CONFIGS:
        raise ValueError(
            f"Unsupported entanglement config '{entanglement}'. "
            f"Expected one of {VALID_ENTANGLEMENT_CONFIGS}."
        )
    return entanglement


def get_cnot_pairs(
    entanglement: str,
    correlation_pairs: Sequence[tuple[int, int]] | None = None,
    num_qubits: int = NUM_QUBITS,
) -> list[tuple[int, int]]:
    """Return the per-layer ``(control, target)`` CNOT pairs for an entanglement mode.

    Conventions:
    - ``"none"``: returns ``[]`` (0 CNOTs per layer).
    - ``"all_to_all"``: canonical upper-triangular pairs ``(i, j)`` with
      ``0 <= i < j < num_qubits`` once per layer (15 CNOTs per layer for 6 qubits).
    - ``"correlation"``: uses only the validated ``correlation_pairs`` from Stage 2,
      preserving order and removing exact duplicate pairs.
    """
    _validate_entanglement_name(entanglement)
    if num_qubits < 2:
        raise ValueError(f"At least 2 qubits are required, got {num_qubits}.")

    if entanglement == "none":
        return []

    if entanglement == "all_to_all":
        return [
            (ctrl, tgt)
            for ctrl in range(num_qubits)
            for tgt in range(ctrl + 1, num_qubits)
        ]

    # entanglement == "correlation"
    if correlation_pairs is None:
        raise ValueError(
            "entanglement='correlation' requires 'correlation_pairs' from Stage 2 "
            "(or explicit synthetic stand-in pairs during development)."
        )

    validated_pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for pair in correlation_pairs:
        if len(pair) != 2:
            raise ValueError(f"Each CNOT pair must have length 2, got {pair}.")
        ctrl, tgt = int(pair[0]), int(pair[1])
        if not (0 <= ctrl < num_qubits and 0 <= tgt < num_qubits):
            raise ValueError(
                f"CNOT pair {(ctrl, tgt)} out of range for {num_qubits} qubits."
            )
        if ctrl == tgt:
            raise ValueError(
                f"CNOT control and target must be distinct qubits, got {(ctrl, tgt)}."
            )
        if (ctrl, tgt) not in seen:
            seen.add((ctrl, tgt))
            validated_pairs.append((ctrl, tgt))
    return validated_pairs


def scale_features_to_angles(inputs: Any) -> Any:
    """Map unbounded input features smoothly into ``(-pi, pi)`` using ``2 * arctan(x)``.

    This prevents large feature values from wrapping around ``2 * pi`` modulo
    periodicity while keeping small values near zero approximately linear.
    Works with NumPy arrays, Python sequences, and PyTorch tensors.
    """
    return 2.0 * qml.math.arctan(inputs)


def _apply_layer(
    angles: Any,
    layer_weights: Any,
    cnot_pairs: Sequence[tuple[int, int]],
    num_qubits: int,
) -> None:
    """Apply one data-re-uploading layer: RY/RZ encoding, trainable RY/RZ, then CNOTs."""
    # 1. Data encoding: re-upload the 6 scaled input features on every layer.
    for qubit in range(num_qubits):
        qml.RY(angles[..., qubit], wires=qubit)
        qml.RZ(angles[..., qubit], wires=qubit)

    # 2. Trainable variational rotations: 2 learnable angles per qubit per layer.
    for qubit in range(num_qubits):
        qml.RY(layer_weights[qubit, 0], wires=qubit)
        qml.RZ(layer_weights[qubit, 1], wires=qubit)

    # 3. Entanglement: apply CNOTs according to the chosen connectivity pattern.
    for ctrl, tgt in cnot_pairs:
        qml.CNOT(wires=[ctrl, tgt])


def build_quantum_circuit(
    entanglement: str = "none",
    correlation_pairs: Sequence[tuple[int, int]] | None = None,
    num_qubits: int = NUM_QUBITS,
    num_layers: int = NUM_LAYERS,
    interface: str = "torch",
    shots: int | None = None,
) -> qml.QNode:
    """Build and return the 6-qubit, 2-layer data-re-uploading PennyLane QNode.

    The QNode signature ``circuit(inputs, weights)`` is compatible with both
    direct calls (single sample shape ``(6,)`` or batch shape ``(B, 6)``) and
    ``qml.qnn.TorchLayer(qnode, {"weights": WEIGHTS_SHAPE})``.

    Returns 6 Pauli-Z expectation values (each in ``[-1, 1]``). Use
    ``combine_pauli_z_expectations`` (or a PyTorch linear head in ``hqnn.py``)
    to combine them into one scalar output per transaction.
    """
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}.")

    cnot_pairs = get_cnot_pairs(
        entanglement=entanglement,
        correlation_pairs=correlation_pairs,
        num_qubits=num_qubits,
    )
    device = create_quantum_device(num_qubits=num_qubits, shots=shots)

    def _circuit(inputs: Any, weights: Any) -> list[Any]:
        angles = scale_features_to_angles(inputs)
        for layer_idx in range(num_layers):
            _apply_layer(
                angles=angles,
                layer_weights=weights[layer_idx],
                cnot_pairs=cnot_pairs,
                num_qubits=num_qubits,
            )
        return [qml.expval(qml.PauliZ(qubit)) for qubit in range(num_qubits)]

    return qml.QNode(_circuit, device, interface=interface)


def combine_pauli_z_expectations(
    expectations: Sequence[Any] | torch.Tensor | np.ndarray,
    combine_weights: Sequence[float] | torch.Tensor | np.ndarray | None = None,
) -> torch.Tensor | np.ndarray:
    """Combine the 6 qubit Pauli-Z expectation values into one scalar score per sample.

    When ``combine_weights`` is ``None``, computes the equal-weight mean across
    the 6 qubits (output remains in ``[-1, 1]``). When ``combine_weights`` is
    provided (length ``num_qubits``), computes the weighted sum.
    """
    if isinstance(expectations, torch.Tensor):
        stacked = expectations
        if stacked.ndim == 1:
            if combine_weights is None:
                return stacked.mean()
            w = torch.as_tensor(combine_weights, dtype=stacked.dtype, device=stacked.device)
            return torch.sum(stacked * w)
        if combine_weights is None:
            return stacked.mean(dim=-1)
        w = torch.as_tensor(combine_weights, dtype=stacked.dtype, device=stacked.device)
        return torch.matmul(stacked, w)

    if isinstance(expectations, (list, tuple)) and any(
        isinstance(item, torch.Tensor) for item in expectations
    ):
        # PennyLane QNode with interface="torch" returns a list of 6 tensors:
        # shape () for a single sample, or shape (batch_size,) for a batch.
        tensors = [torch.as_tensor(item) for item in expectations]
        stacked = torch.stack(tensors, dim=-1)
        if combine_weights is None:
            return stacked.mean(dim=-1)
        w = torch.as_tensor(combine_weights, dtype=stacked.dtype, device=stacked.device)
        return torch.matmul(stacked, w)

    arr = np.asarray(expectations, dtype=float)
    # PennyLane numpy/list outputs for batches have shape (num_qubits, batch_size)
    # when returned as a list of 6 1D arrays, whereas single samples have shape (6,).
    if arr.ndim == 2 and arr.shape[0] == NUM_QUBITS and arr.shape[1] != NUM_QUBITS:
        arr = arr.T
    if combine_weights is None:
        return np.mean(arr, axis=-1)
    w_np = np.asarray(combine_weights, dtype=float)
    return arr @ w_np


def draw_circuit(
    entanglement: str = "none",
    correlation_pairs: Sequence[tuple[int, int]] | None = None,
    sample_inputs: Any | None = None,
    sample_weights: Any | None = None,
    num_qubits: int = NUM_QUBITS,
    num_layers: int = NUM_LAYERS,
) -> str:
    """Return the ASCII ``qml.draw`` diagram for the specified circuit configuration."""
    qnode = build_quantum_circuit(
        entanglement=entanglement,
        correlation_pairs=correlation_pairs,
        num_qubits=num_qubits,
        num_layers=num_layers,
        interface="torch",
    )
    if sample_inputs is None:
        sample_inputs = torch.zeros(num_qubits, dtype=torch.float32)
    if sample_weights is None:
        sample_weights = torch.zeros(
            (num_layers, num_qubits, TRAINABLE_PARAMS_PER_QUBIT_PER_LAYER),
            dtype=torch.float32,
        )
    return str(qml.draw(qnode)(sample_inputs, sample_weights))


# ---------------------------------------------------------------------------
# Diagnostic helpers (called by Quantum Diagnostics page and tests)
# ---------------------------------------------------------------------------
def get_qubit_count() -> int:
    """Return the configured number of qubits in the HQNN circuit."""
    return NUM_QUBITS


def get_layer_count() -> int:
    """Return the configured number of data-re-uploading layers."""
    return NUM_LAYERS


def get_trainable_parameter_count(
    num_qubits: int = NUM_QUBITS,
    num_layers: int = NUM_LAYERS,
) -> int:
    """Return the number of trainable quantum rotation parameters (excludes any classical head)."""
    return num_layers * num_qubits * TRAINABLE_PARAMS_PER_QUBIT_PER_LAYER


def get_cnot_list(
    entanglement: str,
    correlation_pairs: Sequence[tuple[int, int]] | None = None,
    num_qubits: int = NUM_QUBITS,
    num_layers: int = NUM_LAYERS,
) -> list[dict[str, int]]:
    """Return every CNOT gate across all layers in execution order."""
    pairs = get_cnot_pairs(
        entanglement=entanglement,
        correlation_pairs=correlation_pairs,
        num_qubits=num_qubits,
    )
    cnot_list: list[dict[str, int]] = []
    for layer_idx in range(num_layers):
        for ctrl, tgt in pairs:
            cnot_list.append({"layer": layer_idx, "control": ctrl, "target": tgt})
    return cnot_list


def get_gate_list(
    entanglement: str,
    correlation_pairs: Sequence[tuple[int, int]] | None = None,
    num_qubits: int = NUM_QUBITS,
    num_layers: int = NUM_LAYERS,
) -> list[dict[str, Any]]:
    """Return an ordered list of all quantum gates in the circuit with layer and role metadata."""
    cnot_pairs = get_cnot_pairs(
        entanglement=entanglement,
        correlation_pairs=correlation_pairs,
        num_qubits=num_qubits,
    )
    gates: list[dict[str, Any]] = []
    for layer_idx in range(num_layers):
        for qubit in range(num_qubits):
            gates.append(
                {"layer": layer_idx, "role": "encoding", "gate": "RY", "wires": [qubit]}
            )
            gates.append(
                {"layer": layer_idx, "role": "encoding", "gate": "RZ", "wires": [qubit]}
            )
        for qubit in range(num_qubits):
            gates.append(
                {"layer": layer_idx, "role": "trainable", "gate": "RY", "wires": [qubit]}
            )
            gates.append(
                {"layer": layer_idx, "role": "trainable", "gate": "RZ", "wires": [qubit]}
            )
        for ctrl, tgt in cnot_pairs:
            gates.append(
                {
                    "layer": layer_idx,
                    "role": "entanglement",
                    "gate": "CNOT",
                    "wires": [ctrl, tgt],
                }
            )
    return gates


def estimate_circuit_depth(
    entanglement: str,
    correlation_pairs: Sequence[tuple[int, int]] | None = None,
    num_qubits: int = NUM_QUBITS,
    num_layers: int = NUM_LAYERS,
) -> int:
    """Estimate circuit depth using ASAP (as-soon-as-possible) gate scheduling.

    Convention:
    - Each single-qubit gate (RY, RZ) and each two-qubit gate (CNOT) has unit
      duration (1 depth step).
    - Gates acting on disjoint wires execute in parallel at the same depth step.
    - Each gate is placed at ``1 + max(current_wire_depth[w] for w in gate_wires)``.
    """
    gates = get_gate_list(
        entanglement=entanglement,
        correlation_pairs=correlation_pairs,
        num_qubits=num_qubits,
        num_layers=num_layers,
    )
    # Depth counting convention (ASAP parallel gate-level scheduling):
    # 1. Every gate in the native circuit (1-qubit RY/RZ and 2-qubit CNOT) adds
    #    1 time step on the wire(s) it touches (measurement <Z> is excluded, matching
    #    PennyLane's qml.specs(...).resources.depth).
    # 2. Gates on disjoint wires execute in parallel during the same time step.
    # 3. No cross-layer barrier is inserted, so a qubit whose Layer 1 CNOTs finish
    #    early can begin Layer 2 rotations while other qubits finish Layer 1 CNOTs.
    wire_depth = [0] * num_qubits
    for gate in gates:
        wires = gate["wires"]
        next_step = max(wire_depth[w] for w in wires) + 1
        for w in wires:
            wire_depth[w] = next_step
    return max(wire_depth, default=0)


def get_circuit_summary(
    entanglement: str,
    correlation_pairs: Sequence[tuple[int, int]] | None = None,
    num_qubits: int = NUM_QUBITS,
    num_layers: int = NUM_LAYERS,
) -> dict[str, Any]:
    """Return a full diagnostic summary dictionary for a circuit configuration."""
    cnot_pairs = get_cnot_pairs(
        entanglement=entanglement,
        correlation_pairs=correlation_pairs,
        num_qubits=num_qubits,
    )
    cnot_list = get_cnot_list(
        entanglement=entanglement,
        correlation_pairs=correlation_pairs,
        num_qubits=num_qubits,
        num_layers=num_layers,
    )
    gate_list = get_gate_list(
        entanglement=entanglement,
        correlation_pairs=correlation_pairs,
        num_qubits=num_qubits,
        num_layers=num_layers,
    )
    return {
        "entanglement": entanglement,
        "num_qubits": num_qubits,
        "hilbert_space_dim": 2**num_qubits,
        "num_layers": num_layers,
        "trainable_parameter_count": get_trainable_parameter_count(
            num_qubits=num_qubits, num_layers=num_layers
        ),
        "cnot_pairs_per_layer": cnot_pairs,
        "cnot_count_per_layer": len(cnot_pairs),
        "total_cnot_count": len(cnot_list),
        "cnot_list": cnot_list,
        "total_gate_count": len(gate_list),
        "estimated_depth": estimate_circuit_depth(
            entanglement=entanglement,
            correlation_pairs=correlation_pairs,
            num_qubits=num_qubits,
            num_layers=num_layers,
        ),
        "simulation_backend": create_quantum_device(num_qubits=num_qubits).name,
        "is_real_hardware": False,
    }


# ---------------------------------------------------------------------------
# SYNTHETIC STAND-IN DATASET — SYNTHETIC, DEVELOPMENT ONLY
# ---------------------------------------------------------------------------
def generate_synthetic_dev_dataset(
    n_samples: int = 8,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, str]]:
    """Generate a small stand-in 6-feature dataset (SYNTHETIC, DEVELOPMENT ONLY).

    This helper exists solely so Steps 1–3 of the quantum circuit can be tested
    and drawn before Stage 1 (XGBoost) and Stage 2 (feature selection) outputs
    are available. Never treat these tensors as real ULB transactions.
    """
    rng = np.random.default_rng(seed)
    x_np = rng.normal(loc=0.0, scale=1.2, size=(n_samples, NUM_QUBITS)).astype(np.float32)
    # Create synthetic binary labels with higher signal on first two features
    y_np = (x_np[:, 0] + 0.5 * x_np[:, 1] > 0.2).astype(np.int64)
    metadata = {
        "label": "SYNTHETIC, DEVELOPMENT ONLY",
        "purpose": "Stand-in 6-feature inputs for circuit development (Steps 1-3)",
        "n_samples": str(n_samples),
        "n_features": str(NUM_QUBITS),
    }
    return torch.from_numpy(x_np), torch.from_numpy(y_np), metadata


def _run_dev_demo() -> None:
    """Demonstrate the 3 circuit variants on the synthetic, development-only dataset."""
    torch.manual_seed(42)
    x_syn, y_syn, meta = generate_synthetic_dev_dataset(n_samples=6, seed=42)
    weights = torch.randn(WEIGHTS_SHAPE, dtype=torch.float32) * 0.1

    print(f"=== Q-Triage Quantum Circuit Demo ({meta['label']}) ===")
    print(f"Synthetic batch shape: {tuple(x_syn.shape)}, labels: {y_syn.tolist()}\n")

    configs: list[tuple[str, tuple[tuple[int, int], ...] | None]] = [
        ("none", None),
        ("all_to_all", None),
        ("correlation", SYNTHETIC_DEV_CORRELATION_PAIRS),
    ]

    for entanglement, pairs in configs:
        summary = get_circuit_summary(entanglement=entanglement, correlation_pairs=pairs)
        qnode = build_quantum_circuit(entanglement=entanglement, correlation_pairs=pairs)
        expectations = qnode(x_syn, weights)
        combined = combine_pauli_z_expectations(expectations)

        print(f"--- Entanglement: {entanglement} ---")
        print(
            f"Backend: {summary['simulation_backend']} (simulator, is_real_hardware={summary['is_real_hardware']})"
        )
        print(
            f"Qubits: {summary['num_qubits']} (2^{summary['num_qubits']}={summary['hilbert_space_dim']}-dim), "
            f"Layers: {summary['num_layers']}, "
            f"Trainable params: {summary['trainable_parameter_count']}, "
            f"CNOTs: {summary['total_cnot_count']} ({summary['cnot_count_per_layer']}/layer), "
            f"Est. depth: {summary['estimated_depth']}"
        )
        print(f"CNOT pairs/layer: {summary['cnot_pairs_per_layer']}")
        print(f"Combined scalar outputs (synthetic batch): {[round(v, 4) for v in combined.tolist()]}")
        print("Circuit diagram (qml.draw, first synthetic sample):")
        print(
            draw_circuit(
                entanglement=entanglement,
                correlation_pairs=pairs,
                sample_inputs=x_syn[0],
                sample_weights=weights,
            )
        )
        print()


if __name__ == "__main__":
    _run_dev_demo()
