import os
import zipfile
import pandas as pd
import numpy as np
import warnings
from sklearn.ensemble import RandomForestClassifier

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# --- Configuration ---
BASE_FAERS_PATH = r'C:/Users/bodhi/Downloads/FAERS'
EXTRACT_BASE_PATH = r'C:/Users/bodhi/Downloads/FAERS_Unzipped'
OUTPUT_MASTER_CSV = r'C:/Users/bodhi/Downloads/FAERS_Master_2021_2025Q3.csv'
OUTPUT_PRR_CSV = r'C:/Users/bodhi/Downloads/FAERS_PRR_TimeSeries.csv'
OUTPUT_FDA_VS_ML_CSV = r'C:/Users/bodhi/Downloads/FAERS_FDA_vs_ML_EarlyDetection.csv'

TARGET_DRUGS = ['PEMBROLIZUMAB', 'NIVOLUMAB', 'IPILIMUMAB', 'LIFILEUCEL']
SELECTED_AES = ['Pneumonitis', 'Acute kidney injury', 'Colitis']
YEARS = ['2021', '2022', '2023', '2024', '2025']
QUARTERS = ['Q1', 'Q2', 'Q3', 'Q4']

def process_quarter(year, quarter, target_drugs):
    """
    Processes a single quarter of FAERS data.
    """
    quarter_path = os.path.join(EXTRACT_BASE_PATH, f'{year}_{quarter}', 'ASCII')
    year_short = year[2:]
    
    # Construct file paths
    drug_file = os.path.join(quarter_path, f'DRUG{year_short}{quarter}.txt')
    reac_file = os.path.join(quarter_path, f'REAC{year_short}{quarter}.txt')
    demo_file = os.path.join(quarter_path, f'DEMO{year_short}{quarter}.txt')

    if not all([os.path.exists(f) for f in [drug_file, reac_file, demo_file]]):
        return None

    try:
        print(f"Loading {year} {quarter}...", end='')
        drug_df = pd.read_csv(drug_file, sep='$', encoding='utf-8', low_memory=False)
        reac_df = pd.read_csv(reac_file, sep='$', encoding='utf-8', low_memory=False)
        demo_df = pd.read_csv(demo_file, sep='$', encoding='utf-8', low_memory=False)

        if 'deug_seq' in drug_df.columns:
            drug_df.rename(columns={'deug_seq': 'drug_seq'}, inplace=True)

        drug_df = drug_df[drug_df['drugname'].isin(target_drugs)]
        
        if len(drug_df) == 0:
            print(f" No target drugs found.")
            return None

        case_ids = drug_df['primaryid'].unique()
        reac_df = reac_df[reac_df['primaryid'].isin(case_ids)]
        demo_df = demo_df[demo_df['primaryid'].isin(case_ids)]

        merged = drug_df.merge(demo_df, on='primaryid', how='left')
        merged = merged.merge(reac_df, on='primaryid', how='left')
        merged = merged.drop_duplicates(subset=['primaryid', 'pt'])

        merged['drugname_normalized'] = merged['drugname'].str.lower().str.strip()

        date_columns = ['event_dt', 'init_fda_dt', 'mfr_dt', 'fda_dt', 'rept_dt']
        for col in date_columns:
            if col in merged.columns:
                merged[col] = pd.to_datetime(merged[col], format='%Y%m%d', errors='coerce')

        keep_columns = ['primaryid', 'caseid', 'drugname', 'drugname_normalized', 
                        'drug_seq', 'role_cod', 'pt', 'age', 'sex', 'age_cod', 
                        'wt', 'reporter_country', 'event_dt', 'init_fda_dt', 
                        'fda_dt', 'rept_dt', 'i_f_code']
        
        existing_cols = [col for col in keep_columns if col in merged.columns]
        merged = merged[existing_cols].copy()
        merged['year'] = year
        merged['quarter'] = quarter

        print(f" ({len(merged):,} rows)")
        return merged

    except Exception as e:
        print(f" Error: {e}")
        return None

def calculate_prr(drug, ae, data):
    a = len(data[(data['drugname_normalized'] == drug) & (data['pt'] == ae)])
    b = len(data[(data['drugname_normalized'] == drug) & (data['pt'] != ae)])
    c = len(data[(data['drugname_normalized'] != drug) & (data['pt'] == ae)])
    d = len(data[(data['drugname_normalized'] != drug) & (data['pt'] != ae)])

    if (a + b) == 0 or (c + d) == 0 or c == 0:
        return np.nan, a

    prr = (a / (a + b)) / (c / (c + d))
    return prr, a

def feature_engineering(prr_df):
    """
    Adds advanced features for ML early detection.
    """
    print("\n[Phase 3] Generating Features...")
    
    # 1. Basic Features
    prr_df['prr_filled'] = prr_df['prr'].fillna(0)
    prr_df['cases_filled'] = prr_df['cases'].fillna(0)
    
    # One-hot encoding
    for drug in prr_df['drug'].unique():
        prr_df[f'drug_{drug}'] = (prr_df['drug'] == drug).astype(int)
    for ae in prr_df['ae'].unique():
        prr_df[f'ae_{ae}'] = (prr_df['ae'] == ae).astype(int)

    prr_df = prr_df.sort_values(['drug', 'ae', 'time_index']).reset_index(drop=True)

    # 2. Lag Features
    for lag in [1, 2, 3]:
        prr_df[f'prr_lag{lag}'] = prr_df.groupby(['drug', 'ae'])['prr_filled'].shift(lag).fillna(0)
        prr_df[f'cases_lag{lag}'] = prr_df.groupby(['drug', 'ae'])['cases_filled'].shift(lag).fillna(0)

    # 3. Velocity & Acceleration
    prr_df['prr_velocity'] = prr_df.groupby(['drug', 'ae'])['prr_filled'].diff().fillna(0)
    prr_df['prr_acceleration'] = prr_df.groupby(['drug', 'ae'])['prr_velocity'].diff().fillna(0)
    
    # 4. Proximity to Threshold (2.0)
    prr_df['distance_from_threshold'] = 2.0 - prr_df['prr_filled']
    
    # 5. Target Variable (Shift -1 to predict NEXT quarter)
    # FDA Criteria: PRR >= 2.0 and Cases >= 3
    prr_df['is_signal'] = (prr_df['prr'] >= 2.0) & (prr_df['cases'] >= 3)
    prr_df['signal_next_quarter'] = prr_df.groupby(['drug', 'ae'])['is_signal'].shift(-1).fillna(False).astype(bool)
    
    return prr_df

def run_ml_training(prr_df):
    print("\n[Phase 4] Training Early Warning Model...")
    
    # Train/Test Split (Manual time-based split at index 11)
    train_data = prr_df[prr_df['time_index'] <= 11].copy()
    test_data = prr_df[prr_df['time_index'] > 11].copy()
    
    features = [c for c in prr_df.columns if c.startswith(('prr_', 'cases_', 'drug_', 'ae_', 'distance_')) 
                and 'signal' not in c and 'next' not in c]
    
    X_train = train_data[features]
    y_train = train_data['signal_next_quarter']
    
    # Simple Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=6, class_weight='balanced', random_state=42)
    rf.fit(X_train, y_train)
    
    # Predict probabilities for ALL data
    prr_df['ml_probability_next_quarter'] = rf.predict_proba(prr_df[features])[:, 1]
    
    return prr_df

def main():
    print("=== FAERS Analysis & Early Detection Pipeline ===")
    
    # --- Step 1: Data Processing ---
    all_quarters = []
    for year in YEARS:
        for quarter in QUARTERS:
            if year == '2025' and quarter == 'Q4': continue
            df = process_quarter(year, quarter, TARGET_DRUGS)
            if df is not None: all_quarters.append(df)

    if not all_quarters:
        return

    master_df = pd.concat(all_quarters, ignore_index=True)
    
    # Calculate Time Index
    master_df['quarter_num'] = master_df['quarter'].str.replace('Q', '').astype(int)
    master_df['time_index'] = (master_df['year'].astype(int) - 2021) * 4 + (master_df['quarter_num'] - 1)
    
    # --- Step 2: PRR Calculation ---
    print("\n[Phase 2] Computing PRR Statistics...")
    analysis_df = master_df[master_df['pt'].isin(SELECTED_AES)].copy()
    target_drugs_lower = [d.lower() for d in TARGET_DRUGS]
    analysis_df = analysis_df[analysis_df['drugname_normalized'].isin(target_drugs_lower)]

    prr_results = []
    time_indices = sorted(analysis_df['time_index'].unique())
    drugs = analysis_df['drugname_normalized'].unique()
    aes = analysis_df['pt'].unique()

    for time_idx in time_indices:
        quarter_data = master_df[master_df['time_index'] == time_idx]
        y, q = quarter_data[['year', 'quarter']].iloc[0]
        
        for drug in drugs:
            for ae in aes:
                prr_val, count = calculate_prr(drug, ae, quarter_data)
                prr_results.append({
                    'time_index': time_idx, 'year': y, 'quarter': q,
                    'drug': drug, 'ae': ae, 'prr': prr_val, 'cases': count
                })

    prr_df = pd.DataFrame(prr_results)
    
    # --- Step 3: Machine Learning ---
    prr_df = feature_engineering(prr_df)
    prr_df = run_ml_training(prr_df)
    
    # --- Step 4: Evaluation ---
    print("\n[Phase 5] Evaluation: ML vs FDA...")
    
    # Flag Early Warnings (Prob >= 0.5)
    prr_df['ml_early_warning'] = prr_df['ml_probability_next_quarter'] >= 0.5
    
    # Identify Signal Dates
    signals = prr_df[prr_df['is_signal']].groupby(['drug', 'ae'])['time_index'].min().reset_index()
    signals.rename(columns={'time_index': 'fda_signal_time'}, inplace=True)
    
    warnings = prr_df[prr_df['ml_early_warning']].groupby(['drug', 'ae'])['time_index'].min().reset_index()
    warnings.rename(columns={'time_index': 'ml_warning_time'}, inplace=True)
    
    comparison = signals.merge(warnings, on=['drug', 'ae'], how='left')
    comparison['lead_time'] = comparison['fda_signal_time'] - comparison['ml_warning_time']
    
    print("\nSignal Detection Summary:")
    print(comparison)
    
    # Save artifacts
    prr_df.to_csv(OUTPUT_PRR_CSV, index=False)
    comparison.to_csv(OUTPUT_FDA_VS_ML_CSV, index=False)
    print("\nAnalysis Complete. Outputs saved.")

if __name__ == "__main__":
    main()
