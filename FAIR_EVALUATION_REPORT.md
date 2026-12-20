# Fair Evaluation Report: Classical KNN vs Quantum KNN

This report is written in plain English so that anyone (teacher, reviewer, classmate, or someone new to machine learning) can follow how the two models were compared and what the results mean.

Every number in this report comes from actually running the code on real data. Nothing is typed in by hand or adjusted to favour one model.

- Code: [`backend/scripts/fair_tuning_benchmark.py`](backend/scripts/fair_tuning_benchmark.py)
- Raw results: [`backend/data/benchmark_results/fair_tuning_summary.json`](backend/data/benchmark_results/fair_tuning_summary.json) (averages) and [`fair_tuning_folds.csv`](backend/data/benchmark_results/fair_tuning_folds.csv) (every single test round)

---

## 1. What question are we answering?

> **If we give the quantum KNN model the same fair chance as the normal (classical) KNN model, how accurate is it?**

Earlier versions of this project compared a **tuned** idea against **fixed settings**, or used only one train/test split. That can make one model look better or worse just by luck. In this evaluation, both models get:

- the same data,
- the same train/test splits,
- the same amount of tuning,
- and they are tested on data they have **never seen**.

---

## 2. The two models, explained simply

**KNN (K-Nearest Neighbours)** works like asking your neighbours: to decide the class of a new sample, find the *k* most similar samples in the training data and let them vote.

The only difference between the two models is **how "similarity" is measured**:

| | Classical KNN | Quantum KNN |
|---|---|---|
| How a sample is represented | A list of numbers (a point in space) | A **quantum state** made by a quantum circuit (PennyLane) |
| How similarity is measured | Straight-line (Euclidean) or Manhattan distance | **Fidelity**: how much two quantum states overlap. Distance = 1 − fidelity |
| How the class is chosen | The k nearest neighbours vote | The k nearest neighbours vote |

The quantum circuits (feature maps) are the ones from the reference IEEE paper:

- **Z map**: each feature rotates one qubit (no entanglement)
- **ZZ map**: adds pairs of qubits that interact (entanglement)
- **Pauli map**: rotations around X, Y and Z axes, plus entanglement
- **Hybrid map**: Z + ZZ + Pauli combined (project version)
- **Paper-Hybrid map**: the literal Z → ZZ → Pauli chain from the paper's Figure 6

The circuits run on PennyLane's `default.qubit` simulator, which computes the exact quantum state.

---

## 3. The datasets

10 datasets were used: 3 standard research datasets that come with scikit-learn, and 7 from the project's `sample_datasets/` folder. They cover medicine, agriculture, finance, marketing and education, with 2 to 22 classes.

| # | Dataset | Domain | Rows | Input features | Classes | Class balance | Notes |
|---|---|---|---|---|---|---|---|
| 1 | **Iris** | Botany (flower species) | 150 | 4 | 3 | 50 / 50 / 50 (balanced) | Classic benchmark; used in the IEEE paper |
| 2 | **Wine** | Chemistry (wine cultivar) | 178 | 13 | 3 | 59 / 71 / 48 | Used in the IEEE paper |
| 3 | **Breast Cancer** (Wisconsin) | Medical diagnosis | 569 | 30 | 2 | 212 malignant / 357 benign | Highest number of features |
| 4 | **Crop Recommendation** | Agriculture | 2,200 | 7 (N, P, K, temperature, humidity, pH, rainfall) | 22 crops | 100 per crop (balanced) | Largest dataset, most classes |
| 5 | **Agriculture Crop** | Agriculture | 160 | 7 (same soil/weather features) | 4 (Rice, Maize, Cotton, Chickpea) | 40 each (balanced) | Small, clean dataset |
| 6 | **Diabetes** (Pima) | Medical diagnosis | 768 | 8 (glucose, BMI, age, insulin, …) | 2 | 500 no / 268 yes | Known to be a hard, noisy dataset |
| 7 | **Heart Disease** | Medical diagnosis | 303 | 13 (age, sex, chest pain, cholesterol, …) | 2 | 138 / 165 | |
| 8 | **Loan Approval** | Finance | 614 | 11 raw → 14 after encoding text columns | 2 | 192 rejected / 422 approved | Has 127 missing values; text columns (Gender, Married, Education, Area, …) |
| 9 | **Social Consumer Engagement** | Marketing | 180 | 5 raw → 6 after encoding (age, salary, social hours, interactions, device) | 2 | 44 not purchased / 136 purchased | Imbalanced |
| 10 | **Student Performance** | Education | 150 | 6 raw → 7 after encoding (study hours, attendance, previous grade, …) | 3 (Distinction / Merit / Pass) | 51 / 49 / 50 | |

`loan_test.csv` was **not** used because it has no answer (label) column, so accuracy cannot be measured on it.

---

## 4. How the analysis was done (step by step)

### Step 1: Clean and prepare the data
- Text columns (for example `Gender = Male/Female`) were turned into 0/1 number columns (one-hot encoding).
- Missing values were filled with the **median** of that column. The median was calculated from the **training part only**.
- All features were **standardised** (mean 0, standard deviation 1), again using the training part only. This stops large numbers (like income) from dominating small numbers (like pH).

### Step 2: Split the data fairly with 5-fold cross-validation
Instead of one train/test split (which can be lucky or unlucky), the data was split into **5 equal parts** (keeping the class proportions the same in each part).

- Round 1: train on parts 2–5, test on part 1
- Round 2: train on parts 1, 3–5, test on part 2
- … and so on, 5 times.

Every row is used for testing exactly once. The final score is the **average over the 5 rounds**. Both models always use the **same** 5 splits.

### Step 3: Test each model in two versions

| Version | What it means |
|---|---|
| **Default** | Fixed settings, no tuning. Classical: k = 3, Euclidean distance. Quantum: Hybrid map, 4 qubits, k = 3 (the project's original setup). |
| **Tuned** | The model searches for its best settings, **using only the training data** (see Step 4). |

### Step 4: Tune both models in the same way (nested cross-validation)
Inside each training part, the data is split again into 3 smaller folds. Every candidate setting is tried on these inner folds, and the setting with the best average accuracy is chosen. **The test part is never looked at during tuning.** Only after the best setting is chosen is the model tested once on the held-out test part.

What each model was allowed to tune:

| Setting | Classical KNN options | Quantum KNN options |
|---|---|---|
| Number of neighbours *k* | 1, 3, 5, 7, 9, 11, 15 | 1, 3, 5, 7, 9, 11, 15 |
| How neighbours vote | Equal vote, or closer neighbours count more | Equal vote, or higher-fidelity neighbours count more |
| How distance is measured | Euclidean or Manhattan | Fidelity from 5 feature maps (Z, ZZ, Pauli, Hybrid, Paper-Hybrid) |
| Which features are used | All features, or the top 4 / top 10 (ANOVA F-test) | Top 4 features on 4 qubits, or one qubit per feature (up to 10 qubits) |
| Model-specific | — | Circuit depth 1 or 2 (data re-uploading); angle scale 0.5, 1.0, 2.0 (how strongly a feature rotates a qubit) |

The quantum model actually gets a **bigger** search space than the classical one, so the comparison does not favour classical.

### Step 5: Measure the results
- **Accuracy**: percentage of test samples predicted correctly (main measure).
- **F1-score (weighted)**: balances precision and recall; useful when classes are imbalanced. Saved in the JSON file.
- **Fold wins**: in how many of the 5 test rounds the tuned quantum model beat the tuned classical model.

### A note on speed
Computing quantum states one sample at a time is slow. The benchmark uses PennyLane's **parameter broadcasting** to run many samples through the circuit at once. This was checked against the project's original `QuantumSimilarityEngine`: the quantum states match to within 0.000000000000003 (floating-point rounding), so the results are identical, only faster.

---

## 5. Results

Average **test accuracy** over 5 folds (higher is better):

| Dataset | Classical (default) | Quantum (default) | Classical (tuned) | **Quantum (tuned)** | Gain from tuning quantum | Quantum vs classical (both tuned) |
|---|---|---|---|---|---|---|
| Iris | 94.7% | 88.0% | 94.7% | **94.0%** | +6.0 pts | −0.7 pts (quantum won 2 folds, tied 1) |
| Wine | 96.6% | 71.3% | 97.8% | **95.5%** | **+24.2 pts** | −2.2 pts |
| Breast Cancer | 96.7% | 90.0% | 96.1% | **93.2%** | +3.2 pts | −3.0 pts |
| Crop Recommendation | 97.8% | 79.6% | 97.9% | **97.4%** | **+17.7 pts** | −0.6 pts |
| Agriculture Crop | 100.0% | 95.0% | 100.0% | **99.4%** | +4.4 pts | −0.6 pts |
| Diabetes | 72.1% | 63.3% | 75.0% | **73.3%** | +10.0 pts | −1.7 pts |
| Heart Disease | 81.2% | 71.6% | 83.2% | **85.8%** | +14.2 pts | **+2.6 pts (quantum won 3 folds, tied 1)** |
| Loan Approval | 73.3% | 75.3% | 80.9% | **79.8%** | +4.6 pts | −1.1 pts (tied 3 folds) |
| Social Engagement | 86.1% | 72.2% | 90.6% | **88.3%** | +16.1 pts | −2.2 pts (tied 3 folds) |
| Student Performance | 57.3% | 40.7% | 80.7% | **75.3%** | **+34.7 pts** | −5.3 pts (quantum won 2 folds) |
| **Average of 10** | **85.6%** | **74.7%** | **89.7%** | **88.2%** | **+13.5 pts** | **−1.5 pts** |

"pts" = percentage points. A "fold win" means the quantum model scored higher than the classical model on that test round.

> **Note on the saved files:** the per-fold details (scores and chosen settings for every test round) are saved in the JSON/CSV files for Iris, Wine, Heart, Loan, Social Engagement and Student Performance. For Breast Cancer, Crop Recommendation, Agriculture Crop and Diabetes, the averages above come from the benchmark's console output of a full run; to save their per-fold details too, run:
> `python -m backend.scripts.fair_tuning_benchmark --datasets breast_cancer crop_recommendation agriculture_crop diabetes`
> (the seed is fixed, so it gives the same numbers).

---

## 6. What the results mean (in simple words)

1. **Tuning makes a huge difference for the quantum model.**
   With fixed settings, quantum KNN averaged 74.7%. After fair tuning it averaged **88.2%**, a gain of **13.5 percentage points**. Examples: Wine 71% → 95.5%, Student Performance 41% → 75%, Crop 80% → 97%. The main reasons:
   - The option of using **more qubits** (one per feature) instead of throwing features away to fit into 4 qubits.
   - Choosing the **angle scale**. Large rotations can "scramble" the quantum states so that every sample looks equally far from every other; smaller rotations keep similar samples close. In the 5 datasets whose per-fold settings are saved (Iris, Heart, Loan, Social, Student), the smaller scale 0.5 was chosen in 20 of 25 folds.
   - Choosing the right **feature map** and *k* per dataset instead of always using Hybrid with k = 3. In those same 25 folds, the simpler Z / ZZ / Pauli maps were chosen 22 times; a Hybrid map only 3 times (all on Heart).
   - The exact settings chosen in every fold are saved under `quantum_selected` in the summary JSON.

2. **After fair tuning, quantum KNN is very close to classical KNN, and beat it on Heart Disease.**
   - On **Heart Disease**, tuned quantum KNN scored **85.8% vs 83.2%** for tuned classical KNN, winning 3 of the 5 test rounds.
   - On 7 of the other 9 datasets the gap is about 2 points or less; the biggest gaps are Breast Cancer (−3.0) and Student Performance (−5.3).
   - Quantum KNN also won individual test rounds on Iris and Student Performance.

3. **Classical KNN is still slightly ahead on average.** This is an honest result and is expected:
   - These experiments run on a **simulator**, so the quantum model is really a very advanced way of measuring similarity. There is no proven rule that this similarity is better than normal distance for every type of data.
   - Research papers on quantum machine learning generally report that quantum models are **competitive**, not that they win on every dataset.

4. **What we can honestly claim:**
   > "With fair, leakage-free tuning on 10 real datasets, our Quantum KNN improves on the untuned quantum baseline by 13.5 percentage points on average (up to 34.7), outperforms a tuned classical KNN on the Heart Disease dataset (85.8% vs 83.2%), and stays within 1.5 percentage points of tuned classical KNN on average."

---

## 7. How to reproduce

From the `Quantum_project` folder:

```bash
pip install -r requirements.txt
python -m backend.scripts.fair_tuning_benchmark                         # all datasets
python -m backend.scripts.fair_tuning_benchmark --datasets iris wine    # only some
```

The random seed is fixed (`--seed 42`), so running it again gives the same numbers. Results are saved per dataset, so the benchmark can be run in batches.
