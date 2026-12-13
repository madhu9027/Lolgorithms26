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

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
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
DEFAULT_FULL_EPOCHS: int = 10
DEFAULT_FULL_BATCH_SIZE: int = 32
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
        # Remains None until validation-only Platt scaling is fitted (Step 9).
        self.calibrator: HQNNPlattCalibrator | None = None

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
    X_val: torch.Tensor | np.ndarray | None = None,
    y_val: torch.Tensor | np.ndarray | None = None,
    early_stopping_patience: int | None = None,
    epoch_checkpoint: Callable[[HybridQuantumNN, dict[str, Any]], None] | None = None,
    output_label: str | None = None,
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
    if (X_val is None) != (y_val is None):
        raise ValueError("X_val and y_val must be provided together.")
    if early_stopping_patience is not None:
        if X_val is None:
            raise ValueError("Early stopping requires validation data.")
        if early_stopping_patience <= 0:
            raise ValueError(
                "early_stopping_patience must be positive, "
                f"got {early_stopping_patience}."
            )

    x_tensor, y_tensor = _prepare_training_tensors(X_train, y_train, num_qubits=NUM_QUBITS)
    if X_val is not None and y_val is not None:
        x_val_tensor, y_val_tensor = _prepare_training_tensors(
            X_val, y_val, num_qubits=NUM_QUBITS
        )
    else:
        x_val_tensor = y_val_tensor = None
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
    val_loader = (
        DataLoader(
            TensorDataset(x_val_tensor, y_val_tensor),
            batch_size=min(batch_size, int(y_val_tensor.shape[0])),
            shuffle=False,
        )
        if x_val_tensor is not None and y_val_tensor is not None
        else None
    )

    loss_history: list[float] = []
    val_loss_history: list[float] = []
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    epochs_used = 0
    model.train()
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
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
        val_epoch_loss: float | None = None
        should_stop = False
        if val_loader is not None:
            model.eval()
            val_running_loss = 0.0
            val_seen_samples = 0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    val_scores = model(batch_x)
                    val_batch_loss = loss_fn(val_scores, batch_y)
                    batch_len = int(batch_x.shape[0])
                    val_running_loss += float(val_batch_loss.item()) * batch_len
                    val_seen_samples += batch_len
            val_epoch_loss = val_running_loss / max(val_seen_samples, 1)
            val_loss_history.append(val_epoch_loss)

            if val_epoch_loss < best_val_loss:
                best_val_loss = val_epoch_loss
                best_state = {
                    name: value.detach().clone()
                    for name, value in model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                should_stop = (
                    early_stopping_patience is not None
                    and epochs_without_improvement >= early_stopping_patience
                )

        epochs_used = epoch
        epoch_summary: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": epoch_loss,
            "validation_loss": val_epoch_loss,
            "elapsed_seconds": time.perf_counter() - epoch_start,
        }
        if epoch_checkpoint is not None:
            epoch_checkpoint(model, epoch_summary)
        epoch_summary["elapsed_seconds"] = time.perf_counter() - epoch_start

        if verbose:
            prefix = f"[{output_label}] " if output_label else ""
            val_message = (
                f" | validation loss: {val_epoch_loss:.6f}"
                if val_epoch_loss is not None
                else ""
            )
            print(
                f"{prefix}[{entanglement}] Epoch {epoch}/{epochs} - "
                f"train loss: {epoch_loss:.6f}{val_message} | "
                f"elapsed: {epoch_summary['elapsed_seconds']:.2f}s | "
                f"estimated remaining: "
                f"{max(0, (epochs - epoch) * epoch_summary['elapsed_seconds']):.2f}s"
            )
        model.train()
        if should_stop:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    summary: dict[str, Any] = {
        "entanglement": entanglement,
        "cnot_pairs": model.cnot_pairs,
        "epochs": epochs_used,
        "epochs_used": epochs_used,
        "batch_size": min(batch_size, n_samples),
        "learning_rate": lr,
        "pos_weight": pos_weight_val,
        "n_samples": n_samples,
        "n_fraud": n_fraud,
        "n_legit": n_legit,
        "loss_history": loss_history,
        "validation_loss_history": val_loss_history,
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

    calibrator_to_use = calibrator if calibrator is not None else getattr(model, "calibrator", None)
    probability: float | list[float] | None = None
    is_probability = False
    probability_status = "Uncalibrated raw score only (not a probability)"

    if calibrator_to_use is not None and getattr(calibrator_to_use, "is_fitted", True):
        probs = calibrator_to_use.predict_proba(raw_array.reshape(-1, 1))[:, 1]
        probability = float(probs[0]) if is_single else [float(p) for p in probs]
        is_probability = True
        probability_status = "Calibrated fraud probability (Platt scaling, validation-fitted)"
    elif calibrator_to_use is not None:
        probability_status = "Uncalibrated raw score only (calibrator not yet fitted)"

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


class HQNNPlattCalibrator:
    """Platt-scaling probability calibrator (logistic regression on validation raw scores).

    Maps an uncalibrated HQNN raw score ``z`` to ``P(y=1 | z) = sigmoid(coef * z + intercept)``.
    Must be fitted strictly on validation data, never on training or final test data.
    """

    def __init__(self) -> None:
        self._lr = LogisticRegression(solver="lbfgs", max_iter=1000)
        self.is_fitted: bool = False
        self.coef: float | None = None
        self.intercept: float | None = None
        self.n_val_samples: int = 0
        self.n_val_fraud: int = 0
        self.n_val_legit: int = 0

    def fit(
        self,
        raw_scores: np.ndarray | Sequence[float],
        y_val: np.ndarray | Sequence[int],
    ) -> HQNNPlattCalibrator:
        """Fit Platt scaling parameters from validation-set raw scores and labels."""
        scores_arr = np.asarray(raw_scores, dtype=float).reshape(-1, 1)
        y_arr = np.asarray(y_val, dtype=int).reshape(-1)
        if scores_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(
                f"raw_scores ({scores_arr.shape[0]}) and y_val ({y_arr.shape[0]}) "
                "must have the same length."
            )
        if scores_arr.shape[0] == 0:
            raise ValueError("Cannot fit Platt calibrator on an empty validation set.")
        if not np.all((y_arr == 0) | (y_arr == 1)):
            raise ValueError("y_val must contain binary labels (0 and 1 only).")
        if np.unique(y_arr).size < 2:
            raise ValueError(
                "Validation set must contain both legitimate (0) and fraud (1) "
                "examples to fit Platt scaling."
            )

        self._lr.fit(scores_arr, y_arr)
        self.coef = float(self._lr.coef_[0, 0])
        self.intercept = float(self._lr.intercept_[0])
        self.n_val_samples = int(y_arr.shape[0])
        self.n_val_fraud = int((y_arr == 1).sum())
        self.n_val_legit = self.n_val_samples - self.n_val_fraud
        self.is_fitted = True
        return self

    def predict_proba(self, raw_scores: np.ndarray | Sequence[float]) -> np.ndarray:
        """Return ``[P(y=0), P(y=1)]`` probabilities from fitted Platt scaling."""
        if not self.is_fitted or self.coef is None or self.intercept is None:
            raise RuntimeError(
                "HQNNPlattCalibrator is not fitted yet. Fit it on validation data "
                "with fit_hqnn_calibrator(...) before requesting probabilities."
            )
        z = np.asarray(raw_scores, dtype=float).reshape(-1)
        logits = self.coef * z + self.intercept
        # Numerically stable logistic sigmoid
        p1 = np.where(
            logits >= 0,
            1.0 / (1.0 + np.exp(-logits)),
            np.exp(logits) / (1.0 + np.exp(logits)),
        )
        p1 = np.clip(p1, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted Platt parameters to a JSON-safe dictionary."""
        if not self.is_fitted:
            raise RuntimeError("Cannot serialize an unfitted HQNNPlattCalibrator.")
        return {
            "method": "platt_scaling",
            "fitted_on_validation_only": True,
            "is_fitted": True,
            "coef": self.coef,
            "intercept": self.intercept,
            "n_val_samples": self.n_val_samples,
            "n_val_fraud": self.n_val_fraud,
            "n_val_legit": self.n_val_legit,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> HQNNPlattCalibrator:
        """Reconstruct a fitted ``HQNNPlattCalibrator`` from serialized parameters."""
        if not payload.get("is_fitted"):
            raise ValueError("Serialized calibrator payload is not marked as fitted.")
        obj = cls()
        obj.coef = float(payload["coef"])
        obj.intercept = float(payload["intercept"])
        obj.n_val_samples = int(payload.get("n_val_samples", 0))
        obj.n_val_fraud = int(payload.get("n_val_fraud", 0))
        obj.n_val_legit = int(payload.get("n_val_legit", 0))
        obj.is_fitted = True
        return obj


def fit_hqnn_calibrator(
    model: HybridQuantumNN,
    X_val: torch.Tensor | np.ndarray,
    y_val: torch.Tensor | np.ndarray,
) -> HQNNPlattCalibrator:
    """Fit Platt scaling for ``model`` strictly on validation data ``(X_val, y_val)``.

    Also attaches the fitted calibrator to ``model.calibrator``.
    """
    x_val_t, y_val_t = _prepare_training_tensors(X_val, y_val, num_qubits=model.num_qubits)
    model.eval()
    with torch.no_grad():
        val_raw_scores = model(x_val_t).cpu().numpy()

    calibrator = HQNNPlattCalibrator().fit(val_raw_scores, y_val_t.cpu().numpy())
    model.calibrator = calibrator
    return calibrator


def save_hqnn_calibrator(
    calibrator: HQNNPlattCalibrator,
    entanglement: str,
    filepath: str | Path | None = None,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save fitted Platt-scaling calibration parameters as JSON in ``artifacts/models/``."""
    if entanglement not in VALID_ENTANGLEMENT_CONFIGS:
        raise ValueError(
            f"Unsupported entanglement '{entanglement}'. "
            f"Expected one of {VALID_ENTANGLEMENT_CONFIGS}."
        )
    target_path = (
        Path(filepath)
        if filepath is not None
        else Path(artifacts_dir) / f"hqnn_{entanglement}_calibrator.json"
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    payload = calibrator.to_dict()
    payload["entanglement"] = entanglement
    payload["metadata"] = metadata or {}
    target_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target_path


def load_hqnn_calibrator(filepath: str | Path) -> HQNNPlattCalibrator:
    """Load a saved ``HQNNPlattCalibrator`` JSON file."""
    source_path = Path(filepath)
    if not source_path.exists():
        raise FileNotFoundError(f"HQNN calibrator file not found at '{source_path}'.")
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    return HQNNPlattCalibrator.from_dict(payload)


def save_correlation_cnot_list(
    cnot_pairs: Sequence[tuple[int, int]],
    selected_features: Sequence[str] | None = None,
    filepath: str | Path | None = None,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save the Stage-2 correlation-guided CNOT pairs to ``artifacts/models/``."""
    target_path = (
        Path(filepath)
        if filepath is not None
        else Path(artifacts_dir) / "correlation_cnot_pairs.json"
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cnot_pairs": [[int(c), int(t)] for c, t in cnot_pairs],
        "cnot_count_per_layer": len(cnot_pairs),
        "total_cnot_count": len(cnot_pairs) * NUM_LAYERS,
        "selected_features": list(selected_features) if selected_features is not None else None,
        "metadata": metadata or {},
    }
    target_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target_path


def load_correlation_cnot_list(
    filepath: str | Path | None = None,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Load the saved correlation-guided CNOT pairs from ``artifacts/models/``."""
    source_path = (
        Path(filepath)
        if filepath is not None
        else Path(artifacts_dir) / "correlation_cnot_pairs.json"
    )
    if not source_path.exists():
        raise FileNotFoundError(f"Correlation CNOT file not found at '{source_path}'.")
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    payload["cnot_pairs"] = [tuple(pair) for pair in payload["cnot_pairs"]]
    return payload


def train_all_hqnn_variants(
    X_train: torch.Tensor | np.ndarray,
    y_train: torch.Tensor | np.ndarray,
    correlation_pairs: Sequence[tuple[int, int]],
    X_val: torch.Tensor | np.ndarray | None = None,
    y_val: torch.Tensor | np.ndarray | None = None,
    selected_features: Sequence[str] | None = None,
    mode: str = "quick",
    pos_weight: float | None = None,
    lr: float = DEFAULT_LEARNING_RATE,
    seed: int = DEFAULT_SEED,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    save_artifacts: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train all 3 HQNN entanglement variants on the same data and same seed.

    Supports ``mode="quick"`` (2 epochs, batch size 12) and ``mode="full"``
    (10 epochs, batch size 32). If validation data ``(X_val, y_val)`` is
    provided, fits validation-only Platt scaling per variant. When
    ``save_artifacts=True``, saves all 3 models, calibrators, and the
    correlation-based CNOT list into ``artifacts_dir``.
    """
    if mode not in ("quick", "full"):
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'quick' or 'full'.")

    epochs = DEFAULT_EPOCHS if mode == "quick" else DEFAULT_FULL_EPOCHS
    batch_size = DEFAULT_BATCH_SIZE if mode == "quick" else DEFAULT_FULL_BATCH_SIZE
    target_dir = Path(artifacts_dir)

    variants: dict[str, Any] = {}
    for entanglement in VALID_ENTANGLEMENT_CONFIGS:
        pairs = correlation_pairs if entanglement == "correlation" else None
        model, summary = train_hqnn(
            X_train=X_train,
            y_train=y_train,
            entanglement=entanglement,
            correlation_pairs=pairs,
            pos_weight=pos_weight,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            verbose=verbose,
        )

        calibrator: HQNNPlattCalibrator | None = None
        if X_val is not None and y_val is not None:
            calibrator = fit_hqnn_calibrator(model, X_val=X_val, y_val=y_val)

        weights_path: Path | None = None
        calibrator_path: Path | None = None
        if save_artifacts:
            weights_path = save_hqnn_weights(
                model,
                filepath=get_default_weights_path(entanglement, artifacts_dir=target_dir),
                metadata={
                    "mode": mode,
                    "seed": seed,
                    "selected_features": list(selected_features) if selected_features else None,
                    "calibrated": calibrator is not None,
                },
            )
            if calibrator is not None:
                calibrator_path = save_hqnn_calibrator(
                    calibrator,
                    entanglement=entanglement,
                    artifacts_dir=target_dir,
                )

        variants[entanglement] = {
            "model": model,
            "summary": summary,
            "calibrator": calibrator,
            "weights_path": str(weights_path) if weights_path else None,
            "calibrator_path": str(calibrator_path) if calibrator_path else None,
        }

    cnot_list_path: Path | None = None
    if save_artifacts:
        cnot_list_path = save_correlation_cnot_list(
            cnot_pairs=correlation_pairs,
            selected_features=selected_features,
            artifacts_dir=target_dir,
            metadata={"mode": mode, "seed": seed},
        )

    return {
        "mode": mode,
        "seed": seed,
        "variants": variants,
        "correlation_cnot_path": str(cnot_list_path) if cnot_list_path else None,
        "is_real_hardware": False,
    }


def _run_synthetic_dev_demo() -> None:
    """Smoke-test all 3 variants + validation-only Platt scaling on synthetic data."""
    import tempfile

    x_syn, y_syn, meta = generate_synthetic_dev_dataset(n_samples=48, seed=42)
    x_train, y_train = x_syn[:32], y_syn[:32]
    x_val, y_val = x_syn[32:], y_syn[32:]
    print(f"=== Q-Triage HQNN Quick-Mode Demo ({meta['label']}) ===")
    print(
        f"Train samples: {x_train.shape[0]} (fraud={int(y_train.sum())}) | "
        f"Val samples: {x_val.shape[0]} (fraud={int(y_val.sum())})\n"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        result = train_all_hqnn_variants(
            X_train=x_train,
            y_train=y_train,
            X_val=x_val,
            y_val=y_val,
            correlation_pairs=SYNTHETIC_DEV_CORRELATION_PAIRS,
            mode="quick",
            seed=42,
            artifacts_dir=tmpdir,
            save_artifacts=True,
            verbose=True,
        )
        for name, bundle in result["variants"].items():
            pred = hqnn_predict(x_val[0], bundle["model"])
            print(
                f"  [{name}] raw_score={pred['raw_score']:.4f}, "
                f"is_probability={pred['is_probability']}, "
                f"prob={pred['probability']:.4f}"
            )
        print(f"  Saved correlation CNOT list: {result['correlation_cnot_path']}")


if __name__ == "__main__":
    _run_synthetic_dev_demo()
