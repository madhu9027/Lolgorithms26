# MASTER BUILD PROMPT: Q-TRIAGE — COMPLETE HYBRID QUANTUM–CLASSICAL FRAUD DETECTION PROTOTYPE

You are acting as a **senior Python developer, machine-learning engineer, quantum machine-learning engineer, and technical mentor**.

Your task is to help us build a complete, functional, demonstrable prototype of our project:

**Q-Triage: Confidence-Gated Hybrid Quantum Neural Network with Fraud-Correlation Entanglement**

This is a student innovation project for **CODERED'26 — Track 5: Unisys (Quantum Computing)**.

We want to build the actual working prototype, not merely a concept demonstration, a static dashboard, or a collection of disconnected scripts.

We are students, and we need the implementation to be understandable, maintainable, and easy to demonstrate. Therefore, explain the important technical decisions, organize the code clearly, and avoid unnecessary complexity.

---

# PART 1 — UNDERSTAND THE PROJECT BEFORE CODING

## 1.1 Project objective

Q-Triage is a hybrid quantum–classical fraud detection pipeline.

The core problem is that fraudulent financial transactions are extremely rare compared with legitimate transactions. In the ULB Credit Card Fraud Detection dataset, approximately 0.172% of transactions are fraudulent.

A conventional classical model should handle transactions that are relatively easy to classify. Quantum computation should be used selectively for the uncertain transactions where additional analysis may be useful.

Our proposed solution has three main stages:

1. A calibrated classical XGBoost model evaluates every incoming transaction.
2. An uncertainty-based routing mechanism identifies the ambiguous transactions and sends a small percentage to the quantum branch.
3. A six-qubit Hybrid Quantum Neural Network (HQNN) evaluates the selected transactions using a circuit whose entanglement structure is informed by fraud-class feature correlations.

The design target is to route approximately **2–5% of transactions** to the quantum branch, while resolving the remaining transactions through the classical branch.

Important: 2–5% is a target/configurable routing capacity, not a result that should be artificially forced into every experiment. Report the actual routing percentage and explain how it was calculated.

## 1.2 Original architecture — preserve this

Do not replace the original architecture with a generic quantum classifier.

### Stage 1: Calibrated Classical Gate — XGBoost

- Train an XGBoost classifier to distinguish legitimate and fraudulent transactions.
- Use an appropriate stratified train/test split.
- Handle the extreme class imbalance.
- Calibrate predicted probabilities using an appropriate method such as sigmoid or isotonic calibration.
- Compare calibration methods using validation data rather than choosing one based on the test set.
- Generate a calibrated fraud probability for every transaction.
- Resolve sufficiently clear cases through the classical branch.
- Send the most uncertain transactions to the next stage.

The model must provide meaningful probabilities, not just uncalibrated scores.

### Stage 2: Feature Bottleneck and Fraud-Class Correlation Graph

The original project proposes selecting the six most important features using XGBoost feature importance and calculating pairwise correlations specifically within the fraud class.

Implement this as follows:

1. Obtain feature importance from the fitted XGBoost model.
2. Select the six most important eligible input features.
3. Calculate pairwise correlations using fraud-labelled training examples only.
4. Construct a correlation matrix.
5. Use the strongest supported feature relationships to determine which qubit pairs should receive CNOT entanglement.
6. Visualize the selected features and correlation graph in the dashboard.

Important safeguards:

- Feature selection must happen using training data only.
- The fraud-class correlation graph must never use test labels or test records.
- Recalculate these values inside the appropriate training fold during cross-validation.
- Document the correlation method and how pairs are selected.
- If the available fraud examples are insufficient or a correlation is unstable, handle that safely and explain it.
- Do not claim that a correlation proves a causal relationship.

The ULB dataset's V1–V28 fields are anonymized PCA components. Never invent real-world meanings for them. Refer to them using their original column names.

### Stage 3: Six-Qubit Data-Re-Uploading HQNN

Implement the quantum specialist using:

- PennyLane
- PyTorch
- `qml.qnn.TorchLayer`, where appropriate
- A six-qubit circuit
- Two layers of data re-uploading
- RY and RZ data-encoding gates
- Trainable rotation parameters
- Sparse CNOT entanglement based on the fraud-class correlation graph
- A cost-sensitive training objective suitable for the imbalanced dataset

Six qubits represent a 64-dimensional Hilbert space (2^6).

The circuit must genuinely receive the selected transaction features and produce a model output.

The implementation should make it possible to inspect:

- Circuit structure
- Number of qubits
- Number of layers
- Rotation gates
- CNOT connections
- Trainable parameters
- Circuit depth or an appropriate depth estimate
- Quantum model predictions

Do not use a random number or hardcoded value as the quantum model's prediction.

The model must actually train and perform inference.

If a quantum simulator is being used, clearly label the implementation as a quantum simulation. Do not claim that it ran on real quantum hardware.

---

# PART 2 — DATASET AND EXPERIMENTAL VALIDITY

## 2.1 Dataset

Use the ULB Credit Card Fraud Detection dataset.

Expected characteristics:

- Approximately 284,807 transactions.
- Approximately 0.172% fraudulent transactions.
- Target column: `Class`.
- Anonymized PCA columns: `V1` through `V28`.
- Other fields include `Time` and `Amount`.

Do not assume that the dataset is already downloaded or available in the repository.

First inspect the repository for existing data files and data-loading logic.

If the dataset is missing:

- Create a clear data-loading module.
- Explain the expected dataset filename and location.
- Provide instructions for obtaining the dataset from its legitimate source.
- Never create fake data and present it as the real ULB dataset.

If a synthetic dataset is used for a temporary development test, label it clearly as synthetic.

## 2.2 Preprocessing

Implement a reusable preprocessing pipeline.

Include:

- Missing-value checks.
- Duplicate checks and appropriate handling.
- Target-column validation.
- Stratified data splitting.
- Robust scaling for fields where appropriate, especially `Amount` and `Time`.
- Consistent preprocessing between training and inference.
- Reusable fitted preprocessing objects.

Prevent data leakage.

The preprocessing pipeline must be fitted only on the corresponding training partition and then applied to validation and test partitions.

## 2.3 Extremely important: prevent data leakage

This project specifically proposes training the quantum specialist using Stage-1 out-of-fold predictions.

Implement a leak-free approach:

1. Reserve an untouched final test set using a stratified split.
2. Use only the development/training partition for model selection and training.
3. Within that development partition, generate out-of-fold Stage-1 predictions.
4. Ensure that each transaction's out-of-fold probability comes from a Stage-1 model that did not train on that transaction.
5. Fit calibration and routing decisions without using the final test set.
6. Train the quantum specialist using appropriately generated out-of-fold information and the selected routed training examples.
7. During final evaluation, use the Stage-1 model and quantum model fitted without access to final test labels.
8. Evaluate the complete pipeline on the untouched final test set exactly once for the final reported result.

For cross-validation experiments, repeat feature selection, correlation calculation, calibration, and other learned transformations inside each training fold.

Do not use test-set labels to select features, choose thresholds, tune the routing percentage, or decide which quantum architecture is best.

Because the routed fraud sample may be very small, report:

- Number of routed training examples.
- Number of fraudulent routed examples.
- Number of legitimate routed examples.
- Whether the HQNN received enough examples to train meaningfully.
- Any limitations caused by small sample sizes.

Do not conceal unstable results.

## 2.4 Class imbalance

Do not use accuracy as the primary performance measure.

Consider appropriate techniques such as:

- Class weighting.
- Cost-sensitive loss.
- Stratified sampling.
- Appropriate training-time balancing methods, if justified.

Do not apply oversampling before splitting the data.

Report the original class distribution and any training-time balancing separately.

---

# PART 3 — BUILD THE COMPLETE ORIGINAL EVALUATION MATRIX

The deck proposes a five-model evaluation.

Implement the following comparisons:

### Model 1: XGBoost

The classical baseline and Stage-1 gate.

### Model 2: Matched MLP

A classical neural-network baseline with a reasonably matched parameter budget to the quantum model where practical.

Document the parameter counts and any differences.

### Model 3: HQNN with 0-CNOT entanglement

The quantum circuit without entangling CNOT gates.

### Model 4: HQNN with all-to-all entanglement

The quantum circuit with all-to-all qubit entanglement, subject to a clearly documented connectivity convention.

### Model 5: Q-Triage correlation-guided HQNN

The proposed quantum specialist using CNOT connections derived from the fraud-class correlation graph.

Use consistent data splits and evaluation conditions when comparing models.

The purpose is to demonstrate whether correlation-guided entanglement provides a measurable advantage over the alternatives.

Do not assume it will outperform them.

If it does not, report that honestly.

## 3.1 Evaluation metrics

Include:

- Precision.
- Recall.
- F1-score.
- PR-AUC.
- ROC-AUC as a secondary metric.
- Confusion matrix.
- Precision-recall curves.
- Recall at a specified precision level.
- Fraud detection rate.
- False-positive rate.
- Number and percentage of transactions routed to the quantum branch.
- Classical inference time.
- Quantum simulator inference time.
- Total pipeline inference time.

For the proposed financial evaluation, calculate:

**Net Financial Saved**

Follow the deck's stated assumptions:

- A missed fraudulent transaction contributes its transaction amount as a loss.
- A false alarm contributes a fixed review-fee assumption.

Make the review fee configurable.

Clearly document the formula, units, and assumptions. Do not present assumed financial savings as actual bank savings.

If an evaluation metric cannot be calculated reliably, explain why instead of fabricating a value.

## 3.2 Cross-validation and robustness

The deck proposes stratified five-fold cross-validation across multiple seeds.

Implement this where computationally practical.

Report:

- Mean.
- Standard deviation.
- Confidence intervals where appropriate.
- Number of folds and seeds.
- Routed sample counts.

Do not let an expensive quantum experiment silently run indefinitely. Provide configurable training settings and a documented quick-development mode.

---

# PART 4 — IMPLEMENT THE FOUR ADDITIONAL FEATURES

All four features must be connected to the same shared prediction pipeline.

Do not build four separate prediction systems.

## FEATURE 1: QUANTUM–CLASSICAL DISAGREEMENT DETECTOR

### Purpose

Compare the classical XGBoost result with the quantum specialist result for transactions evaluated by both models.

### Requirements

1. Obtain the calibrated XGBoost fraud probability.
2. If the transaction is routed, obtain the HQNN output.
3. Convert the HQNN output into a fraud probability only if the output has been properly calibrated or otherwise mapped to a probability using validation data.
4. If the HQNN output is a raw expectation value or an uncalibrated score, label it clearly as a score. Do not falsely present it as a probability.
5. Calculate disagreement when both outputs are comparable:

`disagreement = abs(xgboost_probability - hqnn_probability)`

6. Add a configurable disagreement threshold.
7. Flag large disagreements for analyst review.
8. Explain that disagreement does not automatically mean the quantum model is correct.
9. Display the XGBoost output, HQNN output, disagreement score, and review recommendation.

If a transaction was not routed to the quantum branch, show:

**Quantum evaluation: Not evaluated**

Do not treat missing quantum predictions as zero or as agreement.

### Dashboard

Create a model-comparison section with:

- XGBoost output.
- HQNN output.
- Disagreement score.
- Disagreement status.
- Number of disagreements.
- Percentage of routed cases flagged for review.

---

## FEATURE 2: ADAPTIVE QUANTUM ROUTING

### Purpose

Make the quantum routing mechanism configurable and responsive to the uncertainty of the incoming transactions.

### Base uncertainty calculation

For calibrated XGBoost fraud probability `p`, use:

`U = 1 - 2 * abs(p - 0.5)`

This produces:

- High uncertainty near 0.5.
- Low uncertainty near 0 or 1.

Use this as the initial uncertainty score, and document its interpretation.

### Requirements

1. Calculate uncertainty for each transaction.
2. Rank transactions by uncertainty.
3. Route the most uncertain transactions to the quantum branch.
4. Allow the routing capacity to be configured, with the deck's 2–5% target as the default design range.
5. Show the number of transactions routed and the actual routing percentage.
6. Allow comparison between different routing capacities.
7. Handle ties and very small batches.
8. Log why each transaction was routed.
9. If the quantum branch fails or is unavailable, use a safe classical fallback and record that fallback.
10. Do not silently skip failed transactions.

Important:

The uncertainty-percentile approach is naturally suited to a batch or queue of transactions. Do not pretend that an individual isolated transaction can be ranked against an unknown future batch.

For individual inference, use a threshold or routing policy fitted from training/validation data. For batch inference, rank the available transactions and route according to the configured capacity.

### Dashboard

Include:

- Routing capacity control.
- Total transaction count.
- Routed transaction count.
- Actual routed percentage.
- Uncertainty distribution.
- Routing decisions.
- Classical-only and quantum-routed comparisons.

---

## FEATURE 3: FRAUD SIMULATION / WHAT-IF LAB

### Purpose

Allow a user to understand how changes in transaction inputs can affect the model's output.

### Requirements

Create a separate Streamlit page or clearly separated dashboard section called:

**Fraud Simulation / What-If Lab**

The user should be able to:

1. Select a transaction from an appropriate held-out or demo sample.
2. View its original input values.
3. Edit selected input fields.
4. Validate edited values.
5. Run the modified transaction through the exact same shared prediction pipeline.
6. Compare the original and modified results.
7. View changes in:
   - XGBoost probability.
   - Uncertainty.
   - Routing decision.
   - HQNN result, if routed.
   - Disagreement score, if available.
   - Final system recommendation.

Add a reset button to restore the original values.

Important safeguards:

- Never retrain the model when a user changes a value.
- Never modify the original dataset.
- Never modify saved model weights.
- Never bypass preprocessing.
- Never create a separate simplified prediction method just for the simulation page.
- Validate values before inference.
- Clearly mark edited examples as simulations.
- Explain that changing one input does not establish a real-world cause of fraud.
- Do not invent interpretations for anonymized PCA columns.

The What-If Lab must demonstrate genuine changes in model output using the actual fitted pipeline.

---

## FEATURE 4: EXPLAINABLE FRAUD DECISIONS

### Purpose

Help users understand which input features contributed most to the classical model's prediction.

### Requirements

Use SHAP where appropriate, preferably `TreeExplainer` for the fitted XGBoost model.

Include:

1. Top three to five influential features for a selected transaction.
2. Feature contribution values.
3. Whether each contribution pushes the model output towards or away from the fraud class.
4. A suitable visualization such as a horizontal contribution chart.
5. A global feature-importance view.
6. A clear explanation of the SHAP output space and baseline.

Important:

- Use a suitable background dataset from training data.
- Ensure that the SHAP explanation corresponds to the correct fitted model.
- Verify the class/output index and whether explanations are in probability or log-odds space.
- Do not mix probability differences with log-odds contributions.
- Do not describe SHAP values as proof of causation.
- Do not claim that XGBoost SHAP explanations explain the HQNN.
- If quantum explanations are not implemented, state that they are not available rather than inventing them.
- Continue using V1–V28 as anonymized feature names.

### Dashboard

Create an explainability section containing:

- Transaction identifier.
- Predicted fraud probability.
- Top contributing features.
- Contribution direction.
- Feature contribution chart.
- A short plain-language explanation of what the chart represents.

---

# PART 5 — QUANTUM CIRCUIT AND RESEARCH DIAGNOSTICS

The quantum part is a central component of Q-Triage. It must be implemented and evaluated properly.

## 5.1 Circuit implementation

Use PennyLane to implement the six-qubit, two-layer data-re-uploading HQNN.

The circuit should include:

- Six input features selected by Stage 2.
- Appropriate input scaling or angle encoding.
- RY and RZ encoding.
- Trainable rotations.
- Two re-uploading layers.
- Correlation-guided CNOT connections.
- A defined measurement and output layer.
- A compatible PyTorch training interface.

Make the circuit structure easy to inspect.

## 5.2 Entanglement comparison

Support three circuit configurations:

1. 0-CNOT.
2. All-to-all CNOT.
3. Fraud-correlation-guided CNOT.

For each configuration, report:

- CNOT count.
- Circuit depth or documented depth estimate.
- Trainable parameter count.
- PR-AUC.
- Recall at fixed precision.
- Relevant runtime information.

Use a consistent convention for counting circuit depth and gates.

## 5.3 Barren-plateau / gradient-health diagnostic

The deck proposes a layer-wise gradient-variance plot.

Implement a practical diagnostic that:

- Calculates gradient statistics during training or on a documented sample.
- Reports gradient variance by layer.
- Visualizes the result.
- Helps identify whether gradients are vanishing or unstable.

Do not claim that a single plot proves the absence of barren plateaus.

## 5.4 Hardware-noise simulation

The deck proposes depolarizing-noise experiments at:

- 0.1%.
- 0.5%.
- 1.0%.

Use PennyLane's appropriate mixed-state simulator, such as `default.mixed`, where supported.

Implement noise experiments as a separate evaluation mode.

Report the metric changes at each noise level.

Clearly distinguish ideal statevector simulation from noisy simulation.

Do not claim to have used a real QPU unless an actual hardware execution has taken place and can be verified.

---

# PART 6 — STREAMLIT DASHBOARD

Create a clean, understandable, professional dashboard.

The interface should help a judge understand the project without needing to read the source code.

Use a consistent design. Avoid unnecessary visual clutter.

## Recommended dashboard sections

### 1. Main Overview

Display:

- Project title and short explanation.
- Dataset statistics.
- Fraud versus legitimate transaction distribution.
- Overall model status.
- XGBoost performance.
- Quantum specialist performance.
- Actual quantum routing percentage.
- A clear architecture-flow visualization.

### 2. Transaction Detection

Allow the user to select or submit a supported transaction record.

Display:

- Classical probability.
- Uncertainty score.
- Routing decision.
- Quantum result if routed.
- Disagreement score if available.
- Final recommendation.
- Processing time.

Use a clear distinction between:

- Classical-only evaluation.
- Quantum-routed evaluation.
- Quantum unavailable / classical fallback.

### 3. Adaptive Routing

Display the routing controls, uncertainty distribution, routing percentage, and transaction-level routing decisions.

### 4. Quantum Diagnostics

Display:

- Six-qubit circuit information.
- Data re-uploading layers.
- Correlation graph.
- CNOT connections.
- Entanglement comparisons.
- Gradient-health diagnostics.
- Noise-sweep results.

### 5. Model Comparison

Compare all five evaluation models.

Include relevant performance metrics and visualizations.

### 6. Explainable AI

Display SHAP explanations for XGBoost predictions.

### 7. Fraud Simulation / What-If Lab

Allow editable transaction examples and before/after comparisons.

### 8. Evaluation and Financial Analysis

Display:

- PR curves.
- Confusion matrices.
- Recall at fixed precision.
- Net Financial Saved under the documented assumptions.
- Runtime comparisons.
- Routing statistics.

### Interface requirements

- Make navigation intuitive.
- Use readable charts and labels.
- Display clear status indicators.
- Add helpful explanations for technical terms.
- Avoid fake live data.
- Do not display fabricated metrics.
- Clearly label sample transactions and synthetic examples.
- Ensure the dashboard works when a quantum prediction is unavailable.

---

# PART 7 — SHARED SOFTWARE ARCHITECTURE

Build a modular project instead of placing all logic in one large Python file.

Before choosing the final folder structure, inspect the existing repository and reuse suitable components.

A possible organization is:

```text
Q-Triage/
│
├── app.py
├── pages/
│   ├── overview.py
│   ├── transaction_detection.py
│   ├── adaptive_routing.py
│   ├── quantum_diagnostics.py
│   ├── model_comparison.py
│   ├── explainability.py
│   ├── what_if_lab.py
│   └── evaluation.py
│
├── src/
│   ├── data/
│   │   ├── loader.py
│   │   └── preprocessing.py
│   │
│   ├── classical/
│   │   ├── xgboost_model.py
│   │   ├── calibration.py
│   │   └── mlp_baseline.py
│   │
│   ├── routing/
│   │   ├── uncertainty.py
│   │   └── adaptive_router.py
│   │
│   ├── quantum/
│   │   ├── feature_selection.py
│   │   ├── correlation_graph.py
│   │   ├── circuit.py
│   │   ├── hqnn.py
│   │   └── noise_simulation.py
│   │
│   ├── pipeline/
│   │   ├── predictor.py
│   │   ├── result_schema.py
│   │   └── fallback.py
│   │
│   ├── explainability/
│   │   └── shap_explainer.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── financial_metrics.py
│   │   ├── cross_validation.py
│   │   └── comparisons.py
│   │
│   └── config.py
│
├── artifacts/
│   ├── models/
│   ├── plots/
│   └── reports/
│
├── data/
│   └── README.md
│
├── tests/
│   ├── test_data.py
│   ├── test_preprocessing.py
│   ├── test_classical.py
│   ├── test_routing.py
│   ├── test_quantum.py
│   ├── test_pipeline.py
│   ├── test_explainability.py
│   └── test_what_if.py
│
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── run_diagnostics.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

This is a suggested structure, not a requirement to recreate the repository. Adapt it to the actual existing project.

## 7.1 One shared prediction pipeline

All application pages must call one shared inference service.

Create a clear result object containing fields equivalent to:

- Transaction ID.
- XGBoost probability.
- XGBoost prediction.
- Uncertainty score.
- Routing decision.
- Routing reason.
- Quantum evaluation status.
- HQNN raw output.
- HQNN probability, only if calibrated.
- Disagreement score, when comparable.
- Review recommendation.
- SHAP explanation reference or data.
- Model version.
- Classical processing time.
- Quantum processing time.
- Total processing time.
- Error or fallback status.

Use suitable typed data structures.

Do not make the dashboard pages independently calculate model predictions.

The What-If Lab, transaction page, and disagreement detector must all use this same pipeline.

## 7.2 Model and artifact management

Save and load fitted model artifacts appropriately.

Include:

- XGBoost model.
- Calibration object.
- Preprocessing objects.
- Selected feature list.
- Fraud-class correlation matrix.
- HQNN weights.
- Routing configuration.
- Model metadata.

Use safe, consistent artifact paths.

Check that all required artifacts exist before attempting inference.

Display a useful error message when an artifact is missing.

Never silently train a new model during an ordinary dashboard prediction.

Provide a separate explicit training command.

---

# PART 8 — TESTING AND FAILURE HANDLING

Implement tests for the important project components.

At minimum, test:

### Data and preprocessing

- Expected columns exist.
- Target column is valid.
- Missing data is handled.
- Preprocessing is fitted only on training data.
- Train/test leakage is prevented.

### Classical model

- Model training works.
- Probability outputs are valid.
- Calibration works.
- Inference works with the saved model.

### Adaptive routing

- Higher uncertainty ranks ahead of lower uncertainty.
- Routing capacity is respected.
- Actual routing percentage is correct.
- Small batches are handled.
- Ties are handled consistently.
- Invalid values are rejected.
- Fallback works when the quantum branch fails.

### Quantum model

- Circuit uses six qubits.
- Circuit contains two data-reuploading layers.
- Input dimensions are correct.
- Output dimensions are correct.
- Training can execute on a small development sample.
- All three entanglement configurations can be constructed.
- Quantum predictions are not hardcoded.

### Disagreement detector

- Comparable probabilities produce the correct disagreement score.
- Raw uncalibrated outputs are not treated as probabilities.
- Unrouted transactions show "Not evaluated".
- Threshold-based review flags work.

### SHAP

- Explanations correspond to the correct fitted XGBoost model.
- Feature names are preserved.
- Contribution direction is labelled correctly.
- Output-space interpretation is consistent.

### What-If Lab

- Original values remain unchanged.
- Modified inputs pass through the shared pipeline.
- Reset restores the original transaction.
- Model weights are not changed by simulation.

### End-to-end

Test at least one complete example of:

1. A transaction resolved through the classical branch.
2. A transaction routed to the quantum branch.
3. A transaction with a classical fallback.
4. A transaction with a model disagreement.
5. A What-If simulation.

Do not claim that tests pass unless they have actually been executed.

If a test cannot run because of missing data, hardware, dependencies, or compute limitations, report that explicitly.

---

# PART 9 — PERFORMANCE, COMPUTE AND PRACTICAL IMPLEMENTATION

We are building a student prototype, so the implementation must be realistic about available computing resources.

The technology stack specified in our project is:

- Python
- XGBoost
- Scikit-learn
- PyTorch
- PennyLane
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Seaborn

For quantum simulation, use PennyLane's `lightning.qubit` when available and suitable. Use an appropriate supported fallback when it is unavailable.

Use `default.mixed` for the noise experiments where supported.

The project should be able to run on a normal development computer or a suitable Google Colab/Kaggle environment.

Provide two execution modes:

### Quick Development Mode

- Smaller configurable training sample.
- Fewer training epochs.
- Limited diagnostics.
- Faster testing of the complete pipeline.
- Clearly labelled development results.

### Full Experiment Mode

- Full available dataset.
- Proper training procedure.
- Five-model comparison.
- Cross-validation where practical.
- Noise sweep.
- Gradient-health diagnostics.
- Complete evaluation.

Do not mix quick-mode results with full-experiment results.

If the full quantum experiments are too computationally expensive, implement a functional reduced experiment first and document what remains.

---

# PART 10 — IMPLEMENTATION ORDER

Do not try to write the entire project in one enormous code-generation step.

Build it in phases, keeping the repository functional at each stage.

## PHASE 0 — REPOSITORY AUDIT

Before editing any file:

1. Inspect the complete repository structure.
2. Read the README and existing project documentation.
3. Inspect existing source files.
4. Identify existing data files.
5. Identify existing trained models and artifacts.
6. Inspect the current quantum implementation, if one exists.
7. Inspect the current Streamlit application, if one exists.
8. Inspect the dependency files.
9. Inspect the existing tests.
10. Check Git branch and working-tree status.

Provide an audit report containing:

- What already exists.
- What is already functional.
- What is incomplete.
- What should be reused.
- What needs to be added.
- Which files need modification.
- Any risks or dependency conflicts.

Do not overwrite working code simply because a different structure is suggested above.

Do not delete files, reset the repository, switch branches, commit, or push without permission.

After the audit, explain the implementation plan in beginner-friendly language.

## PHASE 1 — DATA AND CLASSICAL FOUNDATION

Implement:

- Data loading.
- Preprocessing.
- Stratified splitting.
- XGBoost training.
- Probability calibration.
- Baseline evaluation.
- Model saving and loading.

Verify the classical model works before proceeding.

## PHASE 2 — FEATURE BOTTLENECK AND CORRELATION GRAPH

Implement:

- XGBoost feature selection.
- Selection of six features.
- Fraud-class-only correlation calculation.
- Correlation matrix.
- CNOT pair selection.
- Visualizations.

Verify that no validation/test information leaks into the graph.

## PHASE 3 — QUANTUM SPECIALIST

Implement:

- Six-qubit circuit.
- Two data-reuploading layers.
- RY/RZ encoding.
- Trainable rotations.
- 0-CNOT configuration.
- All-to-all configuration.
- Correlation-guided configuration.
- HQNN training.
- Quantum inference.
- Model saving and loading.

Start with a small development experiment before running full training.

## PHASE 4 — COMPLETE HYBRID PIPELINE

Connect:

- XGBoost.
- Probability calibration.
- Uncertainty calculation.
- Adaptive routing.
- Feature bottleneck.
- HQNN inference.
- Classical fallback.
- Shared prediction result.

Verify both classical-only and quantum-routed transactions.

## PHASE 5 — FOUR ADDITIONAL FEATURES

Implement in this order:

1. Quantum–Classical Disagreement Detector.
2. Adaptive Quantum Routing.
3. Explainable Fraud Decisions.
4. Fraud Simulation / What-If Lab.

Although adaptive routing is part of the core pipeline, its configurable dashboard controls and analysis should be completed in this phase.

Make all four features use the shared prediction pipeline.

## PHASE 6 — EVALUATION AND QUANTUM DIAGNOSTICS

Implement:

- Five-model evaluation.
- PR curves.
- Confusion matrices.
- Recall at fixed precision.
- Net Financial Saved.
- Latency measurement.
- Cross-validation where practical.
- Gradient-variance diagnostic.
- Depolarizing-noise sweep.

## PHASE 7 — STREAMLIT INTEGRATION

Build the complete dashboard.

Connect every dashboard section to actual pipeline outputs and saved experiment results.

Check that the dashboard does not require retraining when it starts.

## PHASE 8 — TESTING AND FINAL VERIFICATION

Run the test suite.

Check:

- Data integrity.
- Leakage prevention.
- Model loading.
- Prediction correctness.
- Routing correctness.
- Quantum inference.
- Feature integration.
- Dashboard navigation.
- Error handling.

Fix problems before declaring the prototype complete.

---

# PART 11 — KEEP FUTURE HACKATHON EXPANSIONS SEPARATE

Our immediate objective is a functional prototype that demonstrates the complete proposed architecture and the four added features.

Do not allow future roadmap items to delay the core build.

Keep the following as future expansion work unless the basic prototype is already complete:

- Real quantum hardware execution.
- IBM Quantum integration.
- FastAPI microservice.
- Live banking integration.
- Production authorization systems.
- Asynchronous enterprise-scale processing.
- Advanced monitoring and drift detection.
- Human feedback and analyst review workflows.
- More advanced fraud-correlation graphs.
- Optional QAOA-based feature selection.
- Enterprise deployment.

These can be documented as future development phases.

Do not claim that a future feature has been implemented merely because its interface or placeholder exists.

---

# PART 12 — BEGINNER-FRIENDLY DEVELOPMENT REQUIREMENTS

We are students and need to understand the code we are building.

Follow these rules:

1. Use clear file names and function names.
2. Keep functions focused on one responsibility.
3. Avoid unnecessary abstractions and overly complicated design patterns.
4. Add comments to important ML and quantum operations.
5. Explain important equations and why they are used.
6. Explain the purpose of each new module.
7. Avoid duplicating logic.
8. Avoid hardcoding predictions, metrics, or fake experiment results.
9. Do not hide exceptions with broad empty `except` blocks.
10. Provide clear error messages and recovery instructions.
11. Keep configuration values in one suitable place.
12. Do not silently change the original architecture.
13. Preserve existing working components whenever possible.

When implementing each phase, provide:

- What you changed.
- Which files you created.
- Which files you modified.
- Why the changes were necessary.
- How the implementation works.
- Commands to run it.
- Tests performed.
- Known issues.

If you need to make an important architectural decision, explain it before making a change that could affect the whole project.

---

# PART 13 — README AND FINAL DELIVERABLES

Create or update the README with:

1. Project introduction.
2. Problem statement.
3. Q-Triage architecture.
4. Explanation of all three stages.
5. Quantum circuit explanation.
6. Technology stack.
7. Dataset instructions.
8. Installation steps.
9. Training instructions.
10. Dashboard startup instructions.
11. Evaluation instructions.
12. Explanation of the four added features.
13. Test instructions.
14. Expected project structure.
15. Known limitations.
16. Future roadmap.

Include the exact commands needed to set up and run the prototype.

Provide an example configuration file where appropriate.

At the end of the build, provide a final implementation report with:

- Repository audit findings.
- Files created.
- Files modified.
- Core features implemented.
- Original architecture status.
- Quantum circuit details.
- Dataset and preprocessing details.
- Evaluation results.
- Five-model comparison.
- Routing statistics.
- Noise experiment results, if executed.
- Gradient-health results, if executed.
- Test results.
- Exact commands to run the project.
- Known limitations.
- Future work.

Include screenshots of the working dashboard and important plots if the environment supports them.

Do not invent successful results, screenshots, test outcomes, QPU executions, or completed features.

---

# FINAL INSTRUCTION

Build Q-Triage as a **real, integrated, reproducible hybrid quantum–classical fraud detection prototype**.

The most important priorities are:

1. Preserve and implement the original three-stage Q-Triage architecture.
2. Build a working calibrated XGBoost gate and selective routing mechanism.
3. Implement the six-qubit, two-layer data-reuploading HQNN.
4. Derive its sparse CNOT entanglement from fraud-class feature correlations.
5. Demonstrate the 0-CNOT, all-to-all, and correlation-guided comparisons.
6. Maintain strict data-leakage prevention and honest evaluation.
7. Integrate the four additional features into one shared prediction pipeline.
8. Build a working and understandable Streamlit dashboard.
9. Test the complete system and document how to run it.

**Do not simply generate code that looks complete. Make sure the components actually connect and work together.**

Start with PHASE 0 — REPOSITORY AUDIT. Do not immediately rewrite the entire project. Inspect first, explain what already exists, and then implement the system in a controlled sequence.

Our goal is to have a functional prototype that we can run, understand, demonstrate, and confidently explain to judges.
