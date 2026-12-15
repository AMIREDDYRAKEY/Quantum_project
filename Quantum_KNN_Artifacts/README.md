# Quantum KNN Project Artifacts — Documentation, Screenshots & UML Diagrams

This directory contains academic documentation artifacts generated from the running **Quantum k-Nearest Neighbour (QKNN) Classification Platform** (`../Quantum_project/`) without modifying any source code in the original application.

---

## Folder Structure

```text
Quantum_KNN_Artifacts/
├── screenshots/
│   ├── 01_home_page.png
│   ├── 02_dataset_upload.png
│   ├── 03_dataset_preview.png
│   ├── 04_data_analysis.png
│   ├── 05_data_visualization.png
│   ├── 06_model_configuration.png
│   ├── 07_classical_knn_results.png
│   ├── 08_quantum_knn_results.png
│   ├── 09_model_comparison.png
│   ├── 10_prediction_results.png
│   └── 11_report_page.png
├── uml_diagrams/
│   ├── use_case_diagram/
│   │   ├── use_case_diagram.mmd
│   │   └── use_case_diagram.png
│   ├── activity_diagram/
│   │   ├── activity_diagram.mmd
│   │   └── activity_diagram.png
│   ├── system_architecture/
│   │   ├── system_architecture.mmd
│   │   └── system_architecture.png
│   ├── sequence_diagrams/
│   │   ├── sequence_dataset_upload_analysis.mmd
│   │   ├── sequence_dataset_upload_analysis.png
│   │   ├── sequence_model_training_comparison.mmd
│   │   ├── sequence_model_training_comparison.png
│   │   ├── sequence_prediction.mmd
│   │   └── sequence_prediction.png
│   ├── class_diagram/
│   │   ├── class_diagram.mmd
│   │   └── class_diagram.png
│   └── data_flow_diagram/
│       ├── data_flow_diagram.mmd
│       └── data_flow_diagram.png
└── README.md
```

---

## 1. Application Screenshots (`screenshots/`)

All 11 screenshots were captured directly from the live React + Vite frontend (`http://localhost:3000`) connected to the Flask REST API (`http://localhost:5000`) running PennyLane `default.qubit` at a desktop viewport of **1440 × 900**.

| File | Application Page / Workflow | Description & Real Observed Data |
| :--- | :--- | :--- |
| `01_home_page.png` | **Executive Dashboard** (`Dashboard.jsx`) | Landing overview displaying the platform banner, KPI cards (`90.0%` Proposed AH-QKNN Accuracy on Iris with `ZZ, K=1`, Quantum Distance Metric `1 - Fidelity`, `default.qubit` backend), Live Model Comparison grouped bar chart, and AH-QKNN Confusion Matrix (`30` test samples). |
| `02_dataset_upload.png` | **Custom Dataset Studio — Step 1** (`CustomDatasetStudio.jsx`) | Dataset ingestion screen featuring the CSV/XLSX/XLS file upload dropzone (50 MB limit) and instant test benchmark presets (Iris Flower, Student Grades, Crop Harvest, Social Ads Action, Wine Dataset, Indian Liver Patient). |
| `03_dataset_preview.png` | **Custom Dataset Studio — Step 2 (Preview)** | Real uploaded dataset preview (`sample_datasets/agriculture_crop_recommendation.csv`, 160 rows, 8 columns) showing the bottom of descriptive feature statistics and the **First 10 Records** table (`nitrogen_ratio`, `phosphorus_ratio`, `potassium_ratio`, `temperature_celsius`, `humidity_percentage`, `soil_ph`, `rainfall_mm`, `recommended_crop`). |
| `04_data_analysis.png` | **Custom Dataset Studio — Step 2 (Profiling)** | Automated profiling and task detection view for `agriculture_crop_recommendation.csv`: 6 overview KPI cards (`160` records, `7` input features, target `recommended_crop`), Multiclass Classification detection, class balance validation (`All 4 classes contain 40 samples each`), scientific disclosure on $2^N$ qubit simulation scaling, and Agritech domain context. |
| `05_data_visualization.png` | **Dataset Explorer** (`DatasetExplorer.jsx`) | Exploratory visualization for `Iris Dataset` (`150` rows, `4` features, `3` classes) featuring the Recharts **Class Balance Distribution** bar chart (`setosa`, `versicolor`, `virginica`), Data Integrity & Cleaning Log, Continuous Feature Statistics table, and sample raw rows. |
| `06_model_configuration.png` | **Custom Dataset Studio — Step 3 (Configuration)** | Target column selector (`recommended_crop`), Qubit Count slider (`4 Qubits`), Dimensionality Reduction (`ANOVA F-Value`), Train/Test Split (`80:20`), Feature Scaler (`StandardScaler`), Sampling Tier selector, Feature Selection & Inclusion Checklist (`7` candidate features), and dimensionality reduction notice (`F_CLASSIF` extracts top 4 features for 4 qubits). |
| `07_classical_knn_results.png` | **Classical KNN** (`ClassicalKNN.jsx`) | Live Scikit-Learn KNN baseline execution on Iris (`k=3`, Euclidean metric, uniform voting): `93.3%` Accuracy, `94.4%` Weighted Precision, `93.3%` Weighted Recall, `93.3%` Weighted F1-Score, Confusion Matrix (`30` test samples), and Execution Latency Telemetry (`6.99 ms` fit, `3.01 ms` inference). |
| `08_quantum_knn_results.png` | **Quantum KNN** (`QuantumKNN.jsx`) | Live PennyLane `default.qubit` QKNN execution on Iris (`Hybrid` feature map, `k=3`, `4` qubits, depth `1`): `80.0%` Accuracy, `81.5%` Weighted Precision, `80.0%` Weighted Recall, `80.4%` Weighted F1-Score, Confusion Matrix (`30` test samples), and Quantum Execution Details (`481.68 ms` state prep, `101.33 ms` overlap inversion). |
| `09_model_comparison.png` | **Custom Dataset Studio — Step 5 (Comparison)** | Side-by-side empirical results on `agriculture_crop_recommendation.csv` comparing **Quantum KNN (PennyLane, 4 Qubits, Hybrid)** (`100.0%` Accuracy, `100.0%` Macro F1) against **Classical KNN (Scikit-Learn, k=3)** (`100.0%` Accuracy, `100.0%` Macro F1), plus the multi-model benchmark matrix (`Classical KNN`, `Z`, `ZZ`, `Pauli`, `Hybrid`, and `Paper-aligned Hybrid`) and Hybrid delta cards. |
| `10_prediction_results.png` | **Custom Dataset Studio — Step 6 (Prediction)** | Real-time inference interface on the trained `agriculture_crop_recommendation.csv` session using `Hybrid QKNN`: predicts class `Maize` with `100.0%` Weighted Voting Score (`Quantum & Classical Agree`) and lists the top-3 nearest neighbors with exact Quantum State Fidelity (`72.18%`, `49.83%`, `47.26%`), Quantum Distance (`1 - F`), and Voting Influence. |
| `11_report_page.png` | **Custom Dataset Studio — Step 7 (Report Preview)** | Executive Research Dossier summary page displaying Dataset Architecture & Quality Health (`160` rows, `0` missing, balanced 4 classes), Mathematical Preprocessing & Qubit Dimension Mapping (`128 Train / 32 Test`, `4 Qubits`, $\theta = 2\cdot\arctan(x) \in [-\pi,\pi]$), benchmark summary, and the **Download Official PDF Report** action (`GET /api/dataset/<id>/report`). |

---

## 2. UML & Software Engineering Diagrams (`uml_diagrams/`)

Each diagram is provided in two formats:
1. **Editable Source** (`.mmd`, Mermaid diagram source)
2. **High-Resolution Raster Image** (`.png`, rendered at `2x` device scale factor on crisp white academic background)

| Category | Files | Scope & Code Alignment |
| :--- | :--- | :--- |
| **A. Use Case Diagram** | `use_case_diagram/use_case_diagram.mmd`<br>`use_case_diagram/use_case_diagram.png` | Shows primary actor (`Researcher / End User`), secondary simulator actor (`PennyLane default.qubit`), and all 8 core use cases (`Upload Dataset`, `Analyze Dataset`, `Configure Classification`, `Train Classical KNN`, `Train Quantum KNN`, `Compare Models`, `Predict Class`, `Generate Report`) plus `Optimize AH-QKNN & XAI`, with `«include»` and `«extend»` relationships. |
| **B. Activity Diagram** | `activity_diagram/activity_diagram.mmd`<br>`activity_diagram/activity_diagram.png` | Models the complete workflow from Start to End across file validation, empty-column cleanup, profiling, target selection, leakage-free preprocessing, multi-model training, evaluation, comparison, prediction, and PDF reporting, including decision branches for **invalid dataset**, **unsupported task**, **missing target column**, **preprocessing failure**, and **model training failure**. |
| **C. System Architecture Diagram** | `system_architecture/system_architecture.mmd`<br>`system_architecture/system_architecture.png` | Reflects the **actual implemented stack**: React 18 SPA frontend, active **Flask** REST API (`backend/app.py`, port 5000) with 8 Blueprints, explicitly annotated legacy/deprecated FastAPI compatibility layer (`backend/main.py`, `api/fastapi_routes.py`, `schemas/dataset_schemas.py`), Application Services (`DatasetService`, `DataPreprocessor`, `TrainingService`, `ReportGenerator`), Core ML/Quantum/XAI modules, PennyLane `default.qubit`, in-memory `DATASET_STORE`, and local file storage. |
| **D. Sequence — Dataset Upload & Analysis** | `sequence_diagrams/sequence_dataset_upload_analysis.mmd`<br>`sequence_diagrams/sequence_dataset_upload_analysis.png` | Traces `POST /api/dataset/upload` and `GET /api/dataset/{id}/profile` across User, React Frontend, Flask API, `parse_and_store_file`, `DatasetService`, and `DATASET_STORE` / `data/uploads/`, including the `alt` error branch for invalid formats/sizes/empty files. |
| **E. Sequence — Model Training & Comparison** | `sequence_diagrams/sequence_model_training_comparison.mmd`<br>`sequence_diagrams/sequence_model_training_comparison.png` | Traces `POST /api/dataset/{id}/configure` (`DataPreprocessor`) and `POST /api/dataset/{id}/train` (`TrainingService`), Classical KNN training, the `loop` across `[z, zz, pauli, hybrid, paper_hybrid]` on `QuantumSimilarityEngine` (`default.qubit`), canonical `evaluation.py` metrics, and Step 5 UI rendering. |
| **F. Sequence — Prediction** | `sequence_diagrams/sequence_prediction.mmd`<br>`sequence_diagrams/sequence_prediction.png` | Traces `POST /api/dataset/{id}/predict` across User, Frontend Step 6, Flask API, `TrainingService.predict_single`, `DATASET_STORE`, cached `ClassicalKNN`, and cached `QuantumSimilarityEngine` statevectors, including error handling for untrained/missing sessions. |
| **G. Class Diagram** | `class_diagram/class_diagram.mmd`<br>`class_diagram/class_diagram.png` | Documents **only actually implemented Python classes** (`DatasetService`, `DataManager`, `DataPreprocessor`, `TrainingService`, `ReportGenerator`, `ClassicalKNNBaseline`, `QuantumSimilarityEngine`, `QuantumSimilarityEngine_Shim`, `QuantumKNNClassifier`, `AdaptiveHybridQKNN`, `ExplainabilityEngine`) and accurately stereotypes function-only modules as `«module»` (`evaluation.py`, `quantum_circuits.py`, `file_parser.py`). |
| **H. Data Flow Diagram (Level 1)** | `data_flow_diagram/data_flow_diagram.mmd`<br>`data_flow_diagram/data_flow_diagram.png` | Illustrates data movement between external entity `User / Researcher`, processes `1.0` through `7.0` (`Upload & Validate`, `Profile & Detect Task`, `Configure & Preprocess`, `Train Classical & Quantum KNN`, `Evaluate & Compare`, `Predict Class`, `Generate PDF Report`), and stores `D1` (raw/uploaded files), `D2` (`DATASET_STORE`), and `D3` (generated PDFs). |

---

## 3. Implementation Findings & Unavailable / Divergent Features

Per audit requirements, the following observations reflect the exact state of `Quantum_project`:

1. **Flask is the Active Backend Runtime (FastAPI is Deprecated/Unused at Runtime)**:
   - `backend/app.py` (Flask + Flask-CORS on port `5000`) serves all active API endpoints consumed by the React frontend.
   - `backend/main.py` explicitly notes it is a deprecated entry point that forwards to `backend.app`. While `backend/api/fastapi_routes.py` (`APIRouter`) and `backend/schemas/dataset_schemas.py` (Pydantic models) exist in the codebase, no FastAPI ASGI server is started or wired in the documented runtime setup.
2. **No Database Engine Is Used**:
   - The application does not connect to SQLite, PostgreSQL, MongoDB, or any external DBMS. Session state (`raw_df`, cleaned `df`, `preprocessed_data`, `trained_models`) is stored in the Python in-memory dictionary `DATASET_STORE` (`backend/services/dataset_service.py`), while CSV/XLSX uploads, benchmark outputs, and compiled PDFs are stored on local disk under `backend/data/`.
3. **Exploratory Data Visualization Scope**:
   - The UI provides class-distribution bar charts (`Dataset Explorer`), multi-model performance comparison bar charts (`Executive Dashboard`, `Model Comparison`, `Custom Dataset Studio Step 5`), interactive confusion matrices, PennyLane circuit diagrams (`Quantum Feature Maps`, `Circuit Visualizer`), and XAI sensitivity/SHAP bar charts (`Explainable AI`).
   - Although `DatasetService.generate_profile()` computes per-feature 10-bin histogram arrays (`distribution`) and `correlation_matrix` in `/api/dataset/<id>/profile` and `/api/dataset/<id>/statistics`, dedicated UI charts for feature distribution histograms, box plots, scatter plots, or correlation heatmaps are not rendered in the React frontend.
4. **Sidebar Entry for Standalone Prediction Playground**:
   - `PredictionPlayground.jsx` is implemented in `frontend/src/pages/` and rendered by `App.jsx` when clicking `"Try Live Q-KNN Demo"` on `Executive Dashboard`, but `Sidebar.jsx` leaves the `INFERENCE` section empty (`NAV_PAGES` does not include a `'prediction'` entry). Uploaded-dataset inference is fully available in `Custom Dataset Studio` Step 6.
5. **Report Preview vs. Inline PDF Viewer**:
   - Step 7 of `CustomDatasetStudio.jsx` renders an HTML summary dossier preview and triggers ReportLab PDF generation/download via `GET /api/dataset/<id>/report`; it does not embed an in-browser PDF frame (`<iframe>`/`pdf.js`).
6. **Simulation Hardware Disclosure**:
   - All quantum circuits and state overlaps execute on PennyLane's classical `default.qubit` statevector simulator rather than physical QPU hardware.
