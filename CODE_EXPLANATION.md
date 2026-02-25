# Detailed Code Explanation: Immunotherapy Project

This document provides a comprehensive breakdown of the code logic within `ImmunotherapyProject.ipynb`. The workflow is divided into three main phases: **Data Engineering**, **Statistical Signal Detection**, and **Machine Learning for Early Warning**.

## Phase 1: Data Engineering & Processing
**Goal**: Ingest raw FAERS ASCII files, filter for relevant drugs, and create a clean master dataset.

### 1. Setup & Configuration
- **Libraries**: Imports `pandas`, `os`, `zipfile` for data handling.
- **Paths**: Defines input/output directories (`Downloads/FAERS`).
- **Target Drugs**: Specifies the immunotherapy drugs of interest:
    - *Pembrolizumab, Nivolumab, Ipilimumab, Lifileucel*.
- **Target Quarters**: Defines the timeline (2021 Q1 to 2025 Q3).

### 2. Quarterly Data Processing Loop
The code iterates through every Year and Quarter in the defined range. For each quarter:
1.  **Unzipping**: Checks if the `ASCII` subfolder exists; if not, it unzips the source zip file.
2.  **File Loading**: Loads three critical files:
    - `DRUG...txt`: Contains Drug Name, Role (Primary Suspect vs Concomitant), and Case ID.
    - `REAC...txt`: Contains Adverse Events (Preferred Terms) linked to Case ID.
    - `DEMO...txt`: Contains Demographics (Age, Sex, Country, Dates).
3.  **Filtering**:
    - Reduces the huge DRUG file to only rows where `drugname` matches the **Target Drugs** list.
    - Extract unique `primaryid` (Case IDs) associated with these drugs.
    - Filters REAC and DEMO files to keep only records matching those Case IDs.
4.  **Merging**: joins DRUG, DEMO, and REAC tables on `primaryid`.
5.  **Deduplication**: Removes duplicate records based on `primaryid` and `pt` (Preferred Term / Adverse Event) to prevent double-counting.
6.  **Date parsing**: Converts string dates (`event_dt`, `rept_dt`) to standard datetime objects.

### 3. Aggregation
- All processed quarterly partial dataframes are concatenated into a **Master DataFrame**.
- This master file is saved as `FAERS_Master_2021_2025Q3_WithTimeIndex.csv`.

---

## Phase 2: Statistical Signal Detection (FDA Methodology)
**Goal**: Calculate Disproportionality Scores (PRR) to detect safety signals based on FDA criteria.

### 1. Metric: Proportional Reporting Ratio (PRR)
For selected Adverse Events (Pneumonitis, Acute Kidney Injury, Colitis), the code calculates:
- $a$: Cases with Target Drug + Target Event
- $b$: Cases with Target Drug + Other Events
- $c$: Cases with Other Drugs + Target Event
- $d$: Cases with Other Drugs + Other Events

$$ PRR = \frac{a / (a + b)}{c / (c + d)} $$

### 2. Time Series Construction
- Group records by `time_index` (0 to 18, representing quarters sequentially).
- Calculate PRR for every Drug-AE pair for *each quarter*.
- **Train/Test Split**:
    - **Train**: Quarters 0-11 (2021-2023).
    - **Test**: Quarters 12+ (2024-2025).

### 3. Signal Identification
Flags a "Signal" if:
1.  **PRR** $\ge$ 2.0
2.  **Case Count** $\ge$ 3

Identify the **First Crossing Date**: The specific quarter when a Drug-AE pair first met these criteria.

---

## Phase 3: Machine Learning for Early Warning
**Goal**: Predict *future* signals 1 quarter in advance using Random Forest.

### 1. Feature Engineering
The code builds a rich feature set to capture the *dynamics* of safety signals:
- **Velocity**: Rate of change in PRR (1st derivative). Is the signal growing fast?
- **Acceleration**: Rate of change in velocity (2nd derivative). Is the growth speeding up?
- **Proximity**: How close is the PRR to the 2.0 threshold? (e.g., `distance_from_threshold`).
- **Trend**: Consecutive quarters of increase.
- **Cross-Signal Learning**: Does this drug have other concurrent safety signals?
- **Lags**: Historical PRR values ($t-1$, $t-2$, $t-3$).

### 2. Target Variable
- `signal_next_quarter`: A boolean flag shifted by -1.
- *Value*: True if the Drug-AE pair triggers an FDA signal in the *next* quarter.

### 3. Model Training
- **Algorithm**: Random Forest Classifier.
- **Training Data**: Uses the Train split (2021-2023) to learn patterns.
- **Prediction**: Generates a probability score (0 to 1) for the Test split (2024-2025).

### 4. Early Warning Evaluation
- **Threshold**: If ML Probability $\ge$ 0.5, an "Early Warning" is flagged.
- **Comparison**:
    - The code compares the **ML Warning Date** vs. the **Actual FDA Signal Date**.
    - **Lead Time**: Calculates how many quarters *earlier* the ML model detected the risk.
    - *Example Result*: Computed that ML warned about *Pembrolizumab + Acute Kidney Injury* **1 quarter earlier** than the standard FDA PRR threshold.

---

## Summary of Outputs
| File | Description |
| :--- | :--- |
| `FAERS_Master...csv` | Cleaned raw data of all selected cases. |
| `FAERS_PRR_TimeSeries.csv` | Calculated stats (PRR, Cases) for every quarter. |
| `FAERS_Threshold_Crossing_Dates.csv` | When signals officially triggered FDA rules. |
| `FAERS_FDA_vs_ML_EarlyDetection.csv` | Comparison of ML prediction speed vs. Standard detection. |
