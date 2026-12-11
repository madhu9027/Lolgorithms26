# Phase 0 Repository Audit

- **Remote & Base Branch:** `madhu9027/Lolgorithms26` on `main` contains `.gitattributes` and `README.md`.
- **Working Branch:** `chatura/pipeline` (workstream: shared pipeline, routing, and disagreement).
- **Decisions & Scope:**
  - Keep `README.md`, `.gitattributes`, and other teammates' directories untouched.
  - Keep `src/config.py`, `src/pipeline/result_schema.py`, and the Phase 1 pipeline/routing stubs clean, minimal, and free of test-set leakage.
  - Explicitly label any quantum execution path or status as `"quantum simulation"`.
- **Owned Files Created:**
  - `docs/phase0_audit.md`
  - `src/config.py`
  - `src/pipeline/result_schema.py`
  - `src/routing/uncertainty.py`
  - `src/routing/adaptive_router.py`
  - `src/pipeline/predictor.py`
  - `src/pipeline/fallback.py`

## Routing & Disagreement Policies

### 1. Minimum-One Batch Routing Rule
- Batch routing (`src/routing/adaptive_router.py`) validates `capacity` in `[0.0, 1.0]` and every probability in `[0.0, 1.0]` (raising `ValueError` on `NaN`, `inf`, or out-of-range values; no silent clamping).
- When `n == 0` or `capacity == 0.0`, `0` transactions are routed to quantum simulation.
- When `n > 0` and `capacity > 0.0`, the router selects `k = max(1, min(n, int(n * capacity)))` highest-uncertainty transactions, breaking ties on uncertainties rounded to `12` decimals by `transaction_id` (or original index position when no IDs are supplied).
- **Example:** With `8` transactions at `ROUTING_CAPACITY = 0.03` (3%), `int(8 * 0.03) = 0`, so the minimum-one rule routes `1` transaction (e.g., `0.49` with uncertainty `0.98`), yielding an actual routed percentage of `1 / 8 = 12.5%` (`actual_routed_percentage`).

### 2. Single-Transaction Threshold Policy
- Single-transaction `predict()` (`src/pipeline/predictor.py`) routes to quantum simulation if and only if `uncertainty >= UNCERTAINTY_THRESHOLD` (placeholder in `src/config.py` to be replaced by Madhu's train/val fitted value; never tuned on test-set labels).
- Transactions below `UNCERTAINTY_THRESHOLD` resolve via the classical model alone (`routed_to_quantum=False`, `quantum_status="not_evaluated"`, `disagreement_score=None`).

### 3. Disagreement & Fallback Rules
- `compute_disagreement(classical_prob, quantum_sim_prob)` validates both inputs in `[0.0, 1.0]` (no clamping; raises `ValueError` on `NaN` or out-of-range values) and returns `abs(classical_prob - quantum_sim_prob)`.
- Disagreement is computed **only** when a transaction is routed to quantum simulation **and** the HQNN produces a calibrated probability (`hqnn_probability`).
- If the HQNN produces only an uncalibrated raw score, `hqnn_raw_output` is recorded, `hqnn_probability` stays `None`, and `disagreement_score` stays `None` (never `0.0`).
- If a transaction is not routed to quantum simulation, `disagreement_score` is `None` (never `0.0`) and `quantum_status` is `"not_evaluated"`.
- When evaluated, `disagreement_flagged = disagreement_score > DISAGREEMENT_THRESHOLD` (placeholder chosen without test labels) triggers an analyst review recommendation. Disagreement does not mean the quantum simulation model is right.
- On HQNN runtime/validation failure, `predict()` falls back to the classical decision with `quantum_status="fallback"` and `error_message` populated (no bare `except`, no silent skip). Missing model artifacts raise `FileNotFoundError` without silent training.
