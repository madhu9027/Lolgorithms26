"""Hybrid Quantum Neural Network (HQNN) wrapper for Q-Triage (Stage 3).

This module wraps the 6-qubit, 2-layer data-re-uploading PennyLane circuit from
``src.quantum.circuit`` with ``qml.qnn.TorchLayer`` and a PyTorch linear output
layer to produce a single fraud score (raw logit) per transaction.

Includes:
- Cost-sensitive weighted binary cross-entropy loss (``BCEWithLogitsLoss`` with
  configurable ``pos_weight`` for extreme class imbalance).
- ``train_hqnn(...)`` for batched PyTorch + PennyLane training with per-epoch loss.
- ``hqnn_predict(x6, ...)`` returning a clearly labelled raw uncalibrated score
  (never mislabelled as a calibrated probability).
- ``save_hqnn_weights(...)`` and ``load_hqnn_weights(...)`` targeting
  ``artifacts/models/``.

NOTE: All quantum computations execute on a classical quantum simulator
(``lightning.qubit`` with ``default.qubit`` fallback), not on real quantum
hardware.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.quantum.circuit import (
    NUM_LAYERS,
    NUM_QUBITS,
    SYNTHETIC_DEV_CORRELATION_PAIRS,
    VALID_ENTANGLEMENT_CONFIGS,
    WEIGHTS_SHAPE,
    build_quantum_circuit,
    generate_synthetic_dev_dataset,
    get_cnot_pairs,
)

# ---------------------------------------------------------------------------
# TEMPORARY DEFAULTS — will later come from src/config.py
# ---------------------------------------------------------------------------
DEFAULT_ARTIFACTS_DIR: Path = Path("artifacts/models")
DEFAULT_EPOCHS: int = 2
DEFAULT_BATCH_SIZE: int = 12
DEFAULT_LEARNING_RATE: float = 0.05
DEFAULT_POS_WEIGHT: float = 2.0
DEFAULT_SEED: int = 42


class HybridQuantumNN(nn.Module):
    """Six-qubit data-re-uploading HQNN with a small classical linear output layer.

    Architecture:
        x6 (shape B x 6) -> qml.qnn.TorchLayer (6 Pauli-Z expectations in [-1, 1])
                         -> nn.Linear(6, 1) -> raw fraud score (logit, shape B)
    """

    def __init__(
        self,
        entanglement: str = "none",
        correlation_pairs: Sequence[tuple[int, int]] | None = None,
        num_qubits: int = NUM_QUBITS,
        num_layers: int = NUM_LAYERS,
        shots: int | None = None,
    ) -> None:
        super().__init__()
        if entanglement not in VALID_ENTANGLEMENT_CONFIGS:
            raise ValueError(
                f"Unsupported entanglement '{entanglement}'. "
                f"Expected one of {VALID_ENTANGLEMENT_CONFIGS}."
            )

        self.entanglement: str = entanglement
        self.num_qubits: int = num_qubits
        self.num_layers: int = num_layers
        self.cnot_pairs: list[tuple[int, int]] = get_cnot_pairs(
            entanglement=entanglement,
            correlation_pairs=correlation_pairs,
            num_qubits=num_qubits,
        )
        self.correlation_pairs: list[tuple[int, int]] | None = (
            list(self.cnot_pairs) if entanglement == "correlation" else None
        )

        self.qnode = build_quantum_circuit(
            entanglement=entanglement,
            correlation_pairs=self.correlation_pairs,
            num_qubits=num_qubits,
            num_layers=num_layers,
            interface="torch",
            shots=shots,
        )
        self.device_name: str = str(self.qnode.device.name)
        self.quantum_layer = qml.qnn.TorchLayer(
            self.qnode,
            weight_shapes={"weights": (num_layers, num_qubits, 2)},
        )
        # Small classical head combining the 6 Pauli-Z expectation values into 1 logit.
        self.output_layer = nn.Linear(num_qubits, 1)

    def forward(self, x6: torch.Tensor) -> torch.Tensor:
        """Compute raw uncalibrated fraud scores (logits) for 6-feature inputs."""
        if not isinstance(x6, torch.Tensor):
            x6 = torch.as_tensor(x6, dtype=torch.float32)
        else:
            x6 = x6.to(dtype=torch.float32)

        single_sample = x6.ndim == 1
        if single_sample:
            x6 = x6.unsqueeze(0)

        if x6.ndim != 2 or x6.shape[1] != self.num_qubits:
            raise ValueError(
                f"Expected input shape (batch_size, {self.num_qubits}) or "
                f"({self.num_qubits},), got {tuple(x6.shape)}."
            )

        # Quantum simulation returns 6 Pauli-Z expectation values per sample.
        quantum_features = self.quantum_layer(x6)
        raw_scores = self.output_layer(quantum_features).squeeze(-1)
        if single_sample:
            return raw_scores.squeeze(0)
        return raw_scores


def create_cost_sensitive_loss(pos_weight: float = DEFAULT_POS_WEIGHT) -> nn.BCEWithLogitsLoss:
    """Create a weighted binary cross-entropy loss for imbalanced fraud detection.

    Equation:
        L(z, y) = -[ pos_weight * y * log(sigmoid(z)) + (1 - y) * log(1 - sigmoid(z)) ]
    where ``z`` is the raw HQNN score (logit) and ``pos_weight > 1`` increases
    the penalty for missed fraudulent transactions (``y = 1``).
    """
    if pos_weight <= 0:
        raise ValueError(f"pos_weight must be positive, got {pos_weight}.")
    weight_tensor = torch.tensor([float(pos_weight)], dtype=torch.float32)
    return nn.BCEWithLogitsLoss(pos_weight=weight_tensor)


def _prepare_training_tensors(
    X_train: torch.Tensor | np.ndarray,
    y_train: torch.Tensor | np.ndarray,
    num_qubits: int = NUM_QUBITS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and convert training features and binary labels into float32 tensors."""
    x_tensor = torch.as_tensor(X_train, dtype=torch.float32)
    y_tensor = torch.as_tensor(y_train, dtype=torch.float32).reshape(-1)

    if x_tensor.ndim != 2 or x_tensor.shape[1] != num_qubits:
        raise ValueError(
            f"Expected X_train shape (n_samples, {num_qubits}), got {tuple(x_tensor.shape)}."
        )
    if y_tensor.shape[0] != x_tensor.shape[0]:
        raise ValueError(
            f"X_train ({x_tensor.shape[0]}) and y_train ({y_tensor.shape[0]}) "
            "must have the same number of samples."
        )
    if x_tensor.shape[0] == 0:
        raise ValueError("Cannot train HQNN on an empty dataset.")
    if not torch.all((y_tensor == 0.0) | (y_tensor == 1.0)):
        raise ValueError("y_train must contain binary labels (0 and 1 only).")
    if torch.isnan(x_tensor).any() or torch.isinf(x_tensor).any():
        raise ValueError("X_train contains NaN or Inf values.")

    return x_tensor, y_tensor


def train_hqnn(
    X_train: torch.Tensor | np.ndarray,
    y_train: torch.Tensor | np.ndarray,
    entanglement: str = "none",
    correlation_pairs: Sequence[tuple[int, int]] | None = None,
    pos_weight: float | None = DEFAULT_POS_WEIGHT,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LEARNING_RATE,
    seed: int = DEFAULT_SEED,
    verbose: bool = True,
) -> tuple[HybridQuantumNN, dict[str, Any]]:
    """Train the 6-qubit HQNN on batched 6-feature inputs using weighted BCE loss.

    Prints the average training loss per epoch when ``verbose=True`` and returns
    ``(trained_model, training_summary)``.
    """
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if lr <= 0:
        raise ValueError(f"lr must be positive, got {lr}.")

    x_tensor, y_tensor = _prepare_training_tensors(X_train, y_train, num_qubits=NUM_QUBITS)
    n_samples = int(y_tensor.shape[0])
    n_fraud = int((y_tensor == 1.0).sum().item())
    n_legit = n_samples - n_fraud

    if pos_weight is None:
        # Automatic class-imbalance ratio (fallback to 1.0 if a class is absent).
        pos_weight_val = float(n_legit / n_fraud) if (n_fraud > 0 and n_legit > 0) else 1.0
    else:
        pos_weight_val = float(pos_weight)

    torch.manual_seed(seed)
    model = HybridQuantumNN(
        entanglement=entanglement,
        correlation_pairs=correlation_pairs,
    )
    loss_fn = create_cost_sensitive_loss(pos_weight=pos_weight_val)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    dataset = TensorDataset(x_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=min(batch_size, n_samples), shuffle=True)

    loss_history: list[float] = []
    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        seen_samples = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            raw_scores = model(batch_x)
            loss = loss_fn(raw_scores, batch_y)
            loss.backward()
            optimizer.step()

            batch_len = int(batch_x.shape[0])
            running_loss += float(loss.item()) * batch_len
            seen_samples += batch_len

        epoch_loss = running_loss / max(seen_samples, 1)
        loss_history.append(epoch_loss)
        if verbose:
            print(
                f"[{entanglement}] Epoch {epoch}/{epochs} - "
                f"weighted BCE loss: {epoch_loss:.6f}"
            )

    model.eval()
    summary: dict[str, Any] = {
        "entanglement": entanglement,
        "cnot_pairs": model.cnot_pairs,
        "epochs": epochs,
        "batch_size": min(batch_size, n_samples),
        "learning_rate": lr,
        "pos_weight": pos_weight_val,
        "n_samples": n_samples,
        "n_fraud": n_fraud,
        "n_legit": n_legit,
        "loss_history": loss_history,
        "final_loss": loss_history[-1],
        "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "simulation_backend": model.device_name,
        "is_real_hardware": False,
    }
    return model, summary


def hqnn_predict(
    x6: torch.Tensor | np.ndarray | Sequence[float],
    model: HybridQuantumNN,
    calibrator: Any | None = None,
) -> dict[str, Any]:
    """Run HQNN inference on 6-feature input(s) and return a clearly labelled raw score.

    Until a separate validation-fitted probability calibrator (Step 9) is passed
    via ``calibrator``, ``probability`` is ``None`` and ``is_probability`` is
    ``False`` so raw scores are never mislabelled as probabilities.
    """
    x_tensor = torch.as_tensor(x6, dtype=torch.float32)
    if torch.isnan(x_tensor).any() or torch.isinf(x_tensor).any():
        raise ValueError("Input x6 contains NaN or Inf values.")

    is_single = x_tensor.ndim == 1
    model.eval()
    with torch.no_grad():
        raw_tensor = model(x_tensor)

    if is_single:
        raw_output: float | list[float] = float(raw_tensor.item())
        raw_array = np.array([raw_output], dtype=float)
    else:
        raw_output = [float(val) for val in raw_tensor.tolist()]
        raw_array = np.asarray(raw_output, dtype=float)

    probability: float | list[float] | None = None
    is_probability = False
    probability_status = "Uncalibrated raw score only (not a probability)"

    if calibrator is not None:
        probs = calibrator.predict_proba(raw_array.reshape(-1, 1))[:, 1]
        probability = float(probs[0]) if is_single else [float(p) for p in probs]
        is_probability = True
        probability_status = "Calibrated fraud probability"

    return {
        "raw_score": raw_output,
        "score_type": "raw_uncalibrated_score",
        "is_probability": is_probability,
        "probability": probability,
        "probability_status": probability_status,
        "entanglement": model.entanglement,
        "simulation_backend": model.device_name,
        "is_real_hardware": False,
    }


def get_default_weights_path(
    entanglement: str,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
) -> Path:
    """Build the standard checkpoint path inside ``artifacts/models/``."""
    if entanglement not in VALID_ENTANGLEMENT_CONFIGS:
        raise ValueError(
            f"Unsupported entanglement '{entanglement}'. "
            f"Expected one of {VALID_ENTANGLEMENT_CONFIGS}."
        )
    return Path(artifacts_dir) / f"hqnn_{entanglement}.pt"


def save_hqnn_weights(
    model: HybridQuantumNN,
    filepath: str | Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save HQNN PyTorch weights and circuit configuration to ``artifacts/models/``."""
    target_path = (
        Path(filepath)
        if filepath is not None
        else get_default_weights_path(model.entanglement)
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "state_dict": model.state_dict(),
        "entanglement": model.entanglement,
        "correlation_pairs": model.correlation_pairs,
        "num_qubits": model.num_qubits,
        "num_layers": model.num_layers,
        "weights_shape": tuple(WEIGHTS_SHAPE),
        "simulation_backend": model.device_name,
        "is_real_hardware": False,
        "metadata": metadata or {},
    }
    torch.save(checkpoint, target_path)
    return target_path


def load_hqnn_weights(
    filepath: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[HybridQuantumNN, dict[str, Any]]:
    """Load saved HQNN weights from disk and reconstruct the matching model."""
    source_path = Path(filepath)
    if not source_path.exists():
        raise FileNotFoundError(
            f"HQNN weights file not found at '{source_path}'. "
            "Run HQNN training first or check the artifact path."
        )

    checkpoint = torch.load(source_path, map_location=map_location, weights_only=True)
    entanglement = checkpoint["entanglement"]
    correlation_pairs = checkpoint.get("correlation_pairs")
    num_qubits = int(checkpoint.get("num_qubits", NUM_QUBITS))
    num_layers = int(checkpoint.get("num_layers", NUM_LAYERS))

    model = HybridQuantumNN(
        entanglement=entanglement,
        correlation_pairs=correlation_pairs,
        num_qubits=num_qubits,
        num_layers=num_layers,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    info = {
        "filepath": str(source_path),
        "entanglement": entanglement,
        "correlation_pairs": correlation_pairs,
        "num_qubits": num_qubits,
        "num_layers": num_layers,
        "simulation_backend": checkpoint.get("simulation_backend", model.device_name),
        "is_real_hardware": False,
        "metadata": checkpoint.get("metadata", {}),
    }
    return model, info


def _run_synthetic_dev_demo() -> None:
    """Smoke-test all 3 entanglement modes on synthetic stand-in data (2 epochs)."""
    import tempfile

    x_syn, y_syn, meta = generate_synthetic_dev_dataset(n_samples=36, seed=42)
    print(f"=== Q-Triage HQNN Smoke Test ({meta['label']}) ===")
    print(
        f"Samples: {x_syn.shape[0]}, Features: {x_syn.shape[1]}, "
        f"Synthetic fraud count: {int(y_syn.sum().item())}, "
        f"Synthetic legit count: {int((y_syn == 0).sum().item())}\n"
    )

    configs: list[tuple[str, tuple[tuple[int, int], ...] | None]] = [
        ("none", None),
        ("all_to_all", None),
        ("correlation", SYNTHETIC_DEV_CORRELATION_PAIRS),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        for entanglement, pairs in configs:
            model, summary = train_hqnn(
                X_train=x_syn,
                y_train=y_syn,
                entanglement=entanglement,
                correlation_pairs=pairs,
                pos_weight=2.0,
                epochs=2,
                batch_size=12,
                lr=0.05,
                seed=42,
                verbose=True,
            )
            pred_single = hqnn_predict(x_syn[0], model)
            pred_batch = hqnn_predict(x_syn[:3], model)

            ckpt_path = Path(tmpdir) / f"hqnn_{entanglement}.pt"
            save_hqnn_weights(
                model,
                filepath=ckpt_path,
                metadata={"dataset_label": meta["label"]},
            )
            loaded_model, _ = load_hqnn_weights(ckpt_path)
            pred_loaded = hqnn_predict(x_syn[0], loaded_model)
            assert abs(pred_loaded["raw_score"] - pred_single["raw_score"]) < 1e-6

            print(
                f"  Backend: {summary['simulation_backend']} | "
                f"Total trainable params (24 quantum + 7 linear head): {summary['trainable_parameter_count']}"
            )
            print(
                f"  Single prediction -> raw_score={pred_single['raw_score']:.4f}, "
                f"is_probability={pred_single['is_probability']}, "
                f"status='{pred_single['probability_status']}'"
            )
            print(
                f"  Batch(3) raw_scores={[round(v, 4) for v in pred_batch['raw_score']]} | "
                f"Save/Load parity verified.\n"
            )


if __name__ == "__main__":
    _run_synthetic_dev_demo()
