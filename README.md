# Quantum k-Nearest Neighbour Classification Platform

This repository is a B.Tech final-year demonstration project based on the IEEE paper *Quantum k-Nearest Neighbour Classifier: Investigating Hybrid Feature Map Approach in Quantum Machine Learning Utilizing PennyLane* (ICOCT 2025, [DOI: 10.1109/ICOCT64433.2025.11118830](https://doi.org/10.1109/ICOCT64433.2025.11118830)).

This README is the canonical final-audit record. It separates published paper values, independently checked paper evidence, and locally regenerated experiment results. It does not claim a percentage of completion or a performance improvement until reproducible artifacts and tests support it.

## Audit Status

The implementation pass has consolidated metrics, circuit definitions, backend behavior, frontend data flow, and test isolation. The canonical and multi-seed artifacts below are the source of the local numeric claims; runtime checks remain deliberately distinguished from implementation status.

| Audit item | Status | Evidence or next action |
| --- | --- | --- |
| Four required datasets | Implemented and evaluated | Iris (150 x 4), Wine (178 x 13), Rain (216 x 12), Indian Liver (583 x 10) |
| Z, ZZ, Pauli, existing Hybrid maps | Implemented | Canonical records include all variants; circuit assumptions are documented below |
| Paper-aligned Hybrid map | Implemented as a distinct variant | `paper_hybrid` is kept separate from the pre-existing Hybrid map |
| Canonical macro and weighted metrics | Implemented and generated | `canonical-v2` JSON/CSV records explicit macro and weighted metrics, invariants, confusion matrices, and timings |
| Multi-seed AH-QKNN validation | Complete | Ten deterministic seeds, with training-only selection, completed in 253.074 s |
| Flask application | Primary documented application | `backend/app.py` is the maintained runtime |
| FastAPI entry point | Deprecated compatibility entry point | `backend/main.py` forwards to the Flask application; no parallel active API is claimed |
| Frontend live-result integration | Implemented | Dashboard, comparison, and prediction views resolve canonical live-result data rather than hard-coded benchmark values |
| Test-generated report isolation | Implemented | Test report generation accepts temporary output directories and does not overwrite tracked sample reports |

## Scope and Reproducibility

The intended demonstration compares a majority-class baseline, classical KNN, Z-QKNN, ZZ-QKNN, Pauli-QKNN, existing Hybrid QKNN, paper-aligned Hybrid QKNN, and Adaptive Hybrid QKNN (AH-QKNN). All reported local experiments must use:

- stratified 80:20 train/test splitting;
- preprocessing fitted on training data only;
- feature-map and K selection performed only on training folds;
- PennyLane `default.qubit` execution for quantum variants;
- explicit dataset, seed, split, feature-map, K, qubit/feature configuration, and timing metadata;
- both macro and weighted precision, recall, and F1, with averaging labels;
- confusion matrices, per-class recall, accuracy, and balanced accuracy.

`weighted_recall` must equal accuracy for ordinary single-label classification. This invariant is part of the required metric consistency checks.

## QKNN-only Architecture

The approved abstract's page-4 diagram contains an unrelated second phase for student-performance prediction (academic data, Random Forest/KNIME, and SHAP). That phase is not part of this QKNN project and must not be implemented here. The original PDF is preserved unchanged; guide confirmation is required for the discrepancy.

```mermaid
flowchart LR
    A[Select benchmark dataset<br/>Iris / Wine / Rain / Indian Liver] --> B[Stratified 80:20 split]
    B --> C[Fit preprocessing on training partition only]
    C --> D[Configure feature representation<br/>Z / ZZ / Pauli / Hybrid variants]
    D --> E[Classical KNN and PennyLane default.qubit QKNN]
    E --> F[Training-only CV for AH-QKNN<br/>feature map and K selection]
    F --> G[Fidelity-based neighbours and voting]
    G --> H[Held-out test evaluation]
    H --> I[Canonical metrics, confusion matrices,<br/>comparison artifacts, explanation, PDF report]
```

## Paper Evidence and Circuit Assumptions

The supplied IEEE paper was visually reviewed. Its Figure 3 draws a four-wire `H -> RZ` Z map. Figure 4 draws `H -> RZ`, nearest-neighbour CNOT/RZ/CNOT-style ZZ entangling blocks, and `RX` rotations. Figure 5 draws `H -> RX -> RY`. Figure 6 combines Z, ZZ, and Pauli-like sections; Figure 7 illustrates an inversion-overlap circuit.

The figures do not specify a complete mathematical parameterization: gate angles, exact feature-to-angle mapping, layer ordering in every case, and high-dimensional feature handling are omitted. Therefore, the project must:

1. retain the existing Hybrid map as an explicitly named legacy/experimental variant;
2. expose a separate `paper_aligned_hybrid` variant;
3. document its angle and feature-selection assumptions in code and experiment metadata; and
4. test state normalization and equivalence between inversion-circuit and statevector fidelity for identical definitions.

### Published Table III versus independent checks

The following are the paper's published values, retained exactly as reported. They are not overwritten by local results.

| Dataset | Feature map | Accuracy | Precision | Recall | F1-score |
| --- | --- | ---: | ---: | ---: | ---: |
| Iris | Z | 0.43 | 0.31 | 0.43 | 0.35 |
| Iris | ZZ | 0.60 | 0.58 | 0.60 | 0.57 |
| Iris | Pauli | 0.90 | 0.86 | 0.86 | 0.55 |
| Iris | Combined | 1.00 | 1.00 | 1.00 | 1.00 |
| Wine | Z | 0.36 | 0.35 | 0.36 | 0.34 |
| Wine | ZZ | 0.56 | 0.56 | 0.56 | 0.48 |
| Wine | Pauli | 0.861 | 0.868 | 0.865 | 0.856 |
| Wine | Combined | 0.972 | 0.975 | 0.972 | 0.972 |
| Rain | Z | 0.45 | 0.49 | 0.45 | 0.46 |
| Rain | ZZ | 0.70 | 0.79 | 0.70 | 0.61 |
| Rain | Pauli | 0.75 | 0.75 | 0.75 | 0.72 |
| Rain | Combined | 0.80 | 0.64 | 0.80 | 0.71 |
| Indian Liver | Z | 0.69 | 0.57 | 0.69 | 0.62 |
| Indian Liver | ZZ | 0.73 | 0.69 | 0.73 | 0.69 |
| Indian Liver | Pauli | 0.68 | 0.65 | 0.68 | 0.66 |
| Indian Liver | Combined | 0.75 | 0.78 | 0.75 | 0.76 |

Independent reading of Figure 8 found two material caveats:

- The Rain Combined confusion matrix is `[[16, 0], [4, 0]]`: it predicts only the majority class. Its exact accuracy is 0.80, and its weighted precision, recall, and F1 are 0.64, 0.80, and 0.7111. The published Rain Pauli precision/F1 (0.75/0.72) are higher than the Combined values (0.64/0.71).
- The Indian Liver Combined confusion matrix shown in the paper is `[[15, 15], [23, 64]]`, which implies accuracy `79 / 117 = 0.6752`, not the reported 0.75.

These checks are documented as paper inconsistencies, not silent corrections to the publication. Exact reproduction remains limited by unspecified subsets, feature mapping, K, and other experimental configuration details.

## Dataset Provenance

### Rain in Australia

`backend/data/raw/rain.csv` contains 216 complete, nonduplicate rows with 12 numeric weather features and a binary `RainTomorrow` target. The local class distribution is 168 `0` and 48 `1`; its SHA-256 is:

```text
E19628A8F06AF1ADBCA77002149088E0293CCFA955EACED084004B35BFB7558F
```

Its schema closely resembles the public Australian weather/Bureau of Meteorology `weatherAUS` family: `MinTemp`, `MaxTemp`, `Rainfall`, `Evaporation`, `Sunshine`, wind-speed, humidity, and pressure fields. However, the repository contains no source URL, parent-data checksum, station/date selection, sampling script, sampling seed, or preprocessing record. Git history contains only the initial commit for this file.

Accordingly, its exact source, version, and 216-row selection are **unresolved**. It must be described only as a locally curated 216-row weather-classification subset with BOM-like schema, not as the paper's exact dataset. A future correction should add a documented source URL/license, parent-data checksum/version, selection script, seed, feature list, target conversion, and this subset's checksum.

## Evaluation Artifact Contract

The old live artifacts expose unlabeled top-level `precision`, `recall`, and `f1_score`; their values match macro aggregates while their embedded classification reports also contain weighted values. They cannot be used as the final source of truth.

The final regenerated result records include, for every dataset/model/seed:

| Field group | Required fields |
| --- | --- |
| Run identity | dataset, source/split identity, random seed, feature map, K, qubits/features, preprocessing and CV configuration |
| Metrics | accuracy, balanced accuracy, macro precision/recall/F1, weighted precision/recall/F1, per-class recall, confusion matrix |
| Timing | fit, prediction, and total elapsed time with units |
| Reproducibility | deterministic cache policy and any subset/feature-selection rules |

| Final benchmark artifact | Status |
| --- | --- |
| Canonical JSON | Generated: [`live_experiment_results.json`](backend/data/benchmark_results/live_experiment_results.json), schema `canonical-v2` |
| Canonical CSV | Generated: [`live_experiment_results.csv`](backend/data/benchmark_results/live_experiment_results.csv) |
| Figures and comparison tables | Generated in [`backend/data/benchmark_results/figures`](backend/data/benchmark_results/figures), with [`paper_comparison.json`](backend/data/benchmark_results/paper_comparison.json) retaining the separate published-paper values |
| Per-seed results and aggregate mean/std | Generated: [`multiseed_experiment_results.json`](backend/data/benchmark_results/multiseed_experiment_results.json) and CSV |
| Ablation results | Generated: [`ablation_results.json`](backend/data/benchmark_results/ablation_results.json) and CSV |

## Results, Ablation, and Novelty

The final runner generated the canonical artifact and ten-seed aggregate in 253.074 seconds. The deterministic seeds were `7, 19, 42, 53, 71, 83, 97, 109, 131, 149`. All values below come from the checked-in result records; they are not substituted for the paper's published Table III values.

### AH-QKNN ten-seed aggregate

| Dataset | AH-QKNN macro F1, mean +/- sample standard deviation |
| --- | ---: |
| Iris | 0.9532 +/- 0.0341 |
| Wine | 0.9473 +/- 0.0197 |
| Rain | 0.6703 +/- 0.0783 |
| Indian Liver | 0.5756 +/- 0.0538 |

### Reference split and ablation evidence

For the reference seed `42`, AH-QKNN's macro F1 exceeded the fixed legacy Hybrid map on the same held-out split. This is a within-project, reference-split observation—not a claim of a consistent quantum or generalisation advantage.

| Dataset | Fixed Hybrid macro F1 | AH-QKNN macro F1 | Difference (percentage points) |
| --- | ---: | ---: | ---: |
| Iris | 0.8038 | 0.8997 | +9.59 |
| Wine | 0.7838 | 0.9743 | +19.05 |
| Rain | 0.5325 | 0.8177 | +28.52 |
| Indian Liver | 0.6129 | 0.6630 | +5.01 |

The reference-seed ablation keeps the fixed legacy Hybrid model as the comparison point. Values are macro F1:

| Dataset | Fixed map/K | Adaptive K only | Adaptive map only | Fidelity weighting only | Complete AH-QKNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Iris | 0.8038 | 0.8997 | 0.8653 | 0.8347 | 0.8997 |
| Wine | 0.7838 | 0.7838 | 0.9743 | 0.7838 | 0.9743 |
| Rain | 0.5325 | 0.5325 | 0.6944 | 0.6140 | 0.8177 |
| Indian Liver | 0.6129 | 0.6129 | 0.6630 | 0.6129 | 0.6630 |

The defensible novelty is not a claim of quantum advantage. It is a reproducible simulator-based QKNN evaluation workflow with training-only adaptive feature-map/K selection, fidelity-weighted voting, and transparent comparison against majority, fixed quantum, and classical baselines. The multi-seed figures show mixed dataset-dependent outcomes and must be read as observed simulator results, not evidence of broad superiority.

## Verification and Demonstration Readiness

| Check | Status |
| --- | --- |
| Backend tests | 62 passed, 3 intentionally skipped; canonical metric, engine-parity, circuit, fidelity, API, and report-isolation coverage passed |
| Frontend tests | 10 passed, including prediction label fallback coverage |
| Frontend production build | Passed; Vite reports the existing bundle-size advisory (>500 kB) only |
| Flask health, dataset, prediction, benchmark, circuit routes | Primary Flask runtime was exercised through the live browser: data-backed dashboard plus Iris prediction, neighbor result, and generated circuit all rendered |
| XAI, upload, report, and invalid-input handling | Covered in the backend regression suite; wrong feature counts return a clear client error and report tests use temporary output locations |
| Browser walkthrough and saved screenshots | Completed after the prediction-result compatibility guard; ten validated result figures are stored outside `Code Files` in `../Screenshots` |
| Test reports written only to temporary locations | Implemented through explicit temporary output paths in the report tests |
| Final-year demonstration readiness | Ready for demonstration with the documented paper-reproduction and simulator-only limitations |

The Flask application is the documented primary runtime (`backend/app.py`). Test code does not overwrite tracked reports under `backend/data/reports/`; generated test artifacts use temporary directories. The FastAPI compatibility entry point is explicitly deprecated and forwards to Flask; it is not a separately maintained interface.

## Running the Project

From `Code Files`:

```powershell
# Backend
python backend/app.py

# Frontend (second terminal)
cd frontend
npm run dev
```

Use the repository's final verified commands and dependency versions after the implementation pass. Run the backend suite, frontend suite, and production build before relying on the user interface for a demonstration.

## Audit History

| Stage | Record |
| --- | --- |
| Baseline documentation review | Existing documentation contained one-seed artifacts, absolute local links, conflicting test-count claims, and mixed/unlabeled aggregate metrics. |
| Paper and abstract review | IEEE circuit/table evidence and the unrelated student-performance phase in the approved abstract were independently checked. |
| Final implementation pass | Canonical-v2 artifacts, ten deterministic seeds, ablations, figures, paper-comparison records, canonical metric wiring, paper-aligned map, live frontend artifact integration, and temporary-report isolation were completed. The live prediction compatibility guard was then verified in the browser. |

## Final Audit Summary

| Parameter | Previous status | Final status |
| --- | --- | --- |
| Abstract completion | 90% (historical claim) | Not re-quantified; no artificial completion percentage is asserted |
| Weighted abstract completion | 95.4% (historical claim) | Not re-quantified; no artificial completion percentage is asserted |
| Overall implementation | 88% (historical claim) | Evidence-backed core implementation is present; no aggregate completion percentage is asserted |
| Base-paper methodology reproduction | 85% (historical claim) | Partial: a paper-aligned circuit variant is implemented, while exact reproduction remains limited by documented omissions and paper inconsistencies |
| Required datasets | 4/4 claimed | 4/4 represented in canonical and multi-seed artifacts |
| Required feature maps | 4/4 claimed | Z, ZZ, Pauli, legacy Hybrid, and a separate paper-aligned Hybrid variant are represented; AH-QKNN selects from configured candidates |
| Verified enhancements | 11 claimed | Canonical metrics, invariant checks, engine parity, paper-aligned mapping, adaptive selection, weighting, multi-seed records, ablations, figures, report isolation, and live-result resolution are implemented |
| Mandatory pending tasks | 3 claimed | None at the code-validation scope; remaining limitations are documented research constraints, not hidden feature gaps |
| Tests passed / failed | Historical claims conflict | Backend: 62 passed, 3 skipped, 0 failed. Frontend: 10 passed, 0 failed. Production build: passed (bundle-size advisory only) |
| Performance compared to paper | Mixed | Local artifacts are retained separately from Table III; direct reproduction or superiority is not claimed |
| Novelty validation | Partial | The workflow and ablation evidence support a narrow reproducibility claim, not a quantum-advantage claim |
| Backend/frontend status | Partial / unverified | Flask is primary, FastAPI is deprecated compatibility only, the frontend reads live canonical artifacts, and the live dashboard/prediction/circuit workflow was verified |
| README updated | Yes | Final benchmark/ablation evidence and limitations are recorded |

The project now has reproducible simulator artifacts and clearly scoped implementation evidence. It still makes no claim of 100% compliance, quantum computational advantage, exact paper reproduction, or final submission certification.
