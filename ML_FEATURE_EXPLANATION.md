# Machine Learning Feature Engineering Explanation

This document explains the "Feature Engineering" section of your code in detail. This specific block handles transforming raw Statistical Data (PRR scores) into a rich dataset suitable for predictive Machine Learning.

## **Goal: Predicting the Future**
Standard PRR analysis tells you if a safety signal exists **right now**.
This Machine Learning code builds features to answer: *"Is a safety signal likely to emerge **next quarter**?"*

It does this by analyzing the **movement**, **speed**, and **context** of the PRR trends, not just the current value.

---

## **1. Basic Features**
**What it does:** Sets up the foundational data and handles missing values.
*   **Imputation**: Fills `NaN` values with 0 (`fillna(0)`). This is crucial because standard ML models cannot handle missing data.
*   **One-Hot Encoding**: Converts categorical text data (Drug Name, Adverse Event) into numerical binary columns (0 or 1).
    *   Example: `drug`="nivolumab" $\rightarrow$ `drug_nivolumab`=1, `drug_pembrolizumab`=0.
    *   *Why*: Algorithms like Random Forest require numerical input.
*   **Lag Features**: Creates columns for *past* values (`prr_lag1` = PRR 1 quarter ago).
    *   *Why*: Safety signals often develop slowly. Knowing the history helps predict the future.

## **2. Velocity & Acceleration (The "Physics" of Signals)**
This is the most advanced part of your feature set. It treats the PRR score like a moving object.

*   **Velocity (`prr_velocity`)**:
    *   Total change from last quarter: $PRR_{t} - PRR_{t-1}$.
    *   *Meaning*: How fast is the risk score rising?
*   **Acceleration (`prr_acceleration`)**:
    *   Change in velocity: $Velocity_{t} - Velocity_{t-1}$.
    *   *Meaning*: Is the rise speeding up (accelerating) or slowing down?
*   **Rolling Average Velocity (`prr_velocity_avg`)**:
    *   Smooths out noise by taking the average velocity over 3 quarters.
    *   *Why*: One bad quarter might be noise; a sustained 3-quarter rise is a trend.

## **3. Proximity to Threshold**
These features explicitly tell the model how "dangerous" the current situation is relative to the FDA signal criteria (PRR $\ge$ 2.0).

*   **`distance_from_threshold`**: $(2.0 - CurrentPRR)$.
    *   Smaller numbers mean higher risk.
*   **`quarters_to_threshold`**: A projection.
    *   *Formula*: $\frac{\text{Distance to 2.0}}{\text{Current Velocity}}$
    *   *Meaning*: "At the current rate of increase, how many quarters until we hit the danger zone?"
*   **Binary Flags** (`within_20pct_threshold`):
    *   Simple "Yes/No" alerts if the PRR is already close (e.g., $\ge$ 1.6).

## **4. Trend Features**
Captures the "shape" of the curve.

*   **`consecutive_increases`**:
    *   Counts how many quarters in a row the PRR has gone up.
    *   *Example*: Up, Up, Up $\rightarrow$ 3.
*   **`strong_upward_trend`**:
    *   A custom composite flag. True ONLY if velocity is high ($>0.1$) AND it has been rising for 2+ quarters.
*   **`approaching_with_momentum`**:
    *   Flags items that are high ($PRR \ge 1.3$) AND moving fast ($Velocity > 0.05$) AND not slowing down ($Accel \ge 0$). This identifies the most concerning "breakout" signals.

## **5. Cross-Signal Learning (Context)**
Safety signals rarely happen in a vacuum. These features look at the broader picture.

*   **`other_ae_signals_same_quarter`**:
    *   "Is this drug triggering alerts for *other* side effects right now?"
    *   *Why*: If a drug is causing Colitis signals, it might mean the batch quality is poor or the patient population is vulnerable, increasing the risk of Pneumonitis signals too.
*   **`drug_signal_history`**:
    *   How many total signals has this drug generated in the last year? Captures the drug's overall "safety noise."

## **6. The Target Variable (`signal_next_quarter`)**
This is the **Label** ($Y$) the model tries to predict.

*   **Shift Logic (`shift(-1)`)**:
    *   Takes the `is_signal` (True/False) from the *next row* (future quarter) and pulls it back to the current row.
    *   *Result*: The model looks at *Q1 Status*, *Q1 Velocity*, *Q1 Trends* to predict **Q2 Outcome**.

---

## **Summary Table**

| Category | Key Features | Purpose |
| :--- | :--- | :--- |
| **Basic** | `prr_filled`, `drug_nivolumab` | Statistical foundation. |
| **History** | `prr_lag1`, `cases_lag1` | Context from the past. |
| **Dynamics** | `prr_velocity`, `prr_acceleration` | Detecting *movement* and *speed* of risk. |
| **Risk** | `distance_from_threshold`, `quarters_to_threshold` | Explicit warning of how close danger is. |
| **Patterns** | `consecutive_increases`, `strong_upward_trend` | Identifying sustained problematic behavior. |
| **Context** | `drug_signal_history` | Checking if the drug is generally acting "noisy." |
