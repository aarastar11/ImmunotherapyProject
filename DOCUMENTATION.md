# Immunotherapy FAERS Analysis Project

## Overview
This project analyzes Adverse Event (AE) reports from the FDA Adverse Event Reporting System (FAERS) for specific immunotherapy drugs. The goal is to detect potential safety signals using the Proportional Reporting Ratio (PRR) method over a time series from 2021 to 2025.

## Project Structure
- **ImmunotherapyProject.ipynb**: The main Jupyter Notebook containing the end-to-end workflow.
- **Data Files**: The notebook expects FAERS ASCII zip files organized by year in `C:/Users/bodhi/Downloads/FAERS`.
- **Output Files**:
    - `FAERS_Master_2021_2025Q3.csv`: Aggregated dataset of all processed records.
    - `FAERS_Analysis_DrugAE_Quarterly.csv`: Quarterly counts of specific Drug-AE pairs.
    - `FAERS_PRR_TimeSeries.csv`: Calculated PRR values over time.
    - `FAERS_Threshold_Crossing_Dates.csv`: Records of when safety signals first met FDA criteria.

## Code Pipeline Steps

### 1. Data Ingestion
The code iterates through FAERS quarterly data (2021-2025), unzipping relevant files (`DRUG`, `REAC`, `DEMO`).

### 2. Filtering & Merging
For each quarter, the raw text files are filtered for specific drugs of interest:
- **PEMBROLIZUMAB** (Keytruda)
- **NIVOLUMAB** (Opdivo)
- **IPILIMUMAB** (Yervoy)
- **LIFILEUCEL** (Amtagvi)

The datasets are merged on `primaryid` (Case ID) to link drugs with demographics and reaction data.

### 3. Data Cleaning
- **Deduplication**: Removes duplicate reports based on Case ID, Drug Name, and Reaction (PT).
- **Normalization**: Standardizes drug names to lowercase.
- **Date Conversion**: Parses event dates (`event_dt`) and reporting dates (`rept_dt`) into standard datetime formats.

### 4. Statistical Analysis (Signal Detection)
The project uses **Disproportionality Analysis** to identify safety signals.

#### Methodology: Proportional Reporting Ratio (PRR)
For selected Adverse Events (Pneumonitis, Acute Kidney Injury, Colitis), the PRR is calculated as:

$$ PRR = \frac{a / (a + b)}{c / (c + d)} $$

Where:
- **a**: Cases with the *Specific Drug* and *Specific Event*
- **b**: Cases with the *Specific Drug* but *NO Specific Event*
- **c**: Cases with *Other Drugs* and *Specific Event*
- **d**: Cases with *Other Drugs* and *NO Specific Event*

#### Detection Criteria
A simplified FDA criterion is applied to flag a valid signal:
1.  **PRR** $\ge$ 2.0
2.  **Number of cases (a)** $\ge$ 3

### 5. Time Series Analysis
The dataset is split into **Train** (time_index 0-11) and **Test** (time_index 12+) sets to observe when signals effectively emerge. The analysis tracks the first quarter where a Drug-AE pair crosses the safety threshold.
