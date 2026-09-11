import os
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_squared_error

try:
    from fastdtw import fastdtw
    HAS_DTW = True
except ImportError:
    HAS_DTW = False

def run_advanced_validation():
    # 1. Directory & Logging Setup
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "validation_metrics.txt"
    
    # Clears previous run data
    with open(log_path, "w") as f:
        f.write("Carbon Monitor Baseline Cross-Validation (2019-2021)\n")

    def log(message):
        """Prints to terminal and appends to the log file simultaneously."""
        print(message)
        with open(log_path, "a") as f:
            f.write(message + "\n")

    log("\nInitializing Carbon Monitor Baseline Cross-Validation (2019-2021)")
    
    # 2. Load Datasets
    try:
        df_yours = pd.read_csv("data/validation/master_carbon_emission_dataset_2019_2021.csv") 
        df_cm = pd.read_csv("data/validation/carbon_monitor_dataset_2019_2021.csv")
    except FileNotFoundError as e:
        log(f"Error loading files: {e}")
        return

    # 3. Preprocess Carbon Monitor Baseline
    sector_map = {
        'Power': 'power_mt',
        'Ground Transport': 'transport_mt',
        'Industry': 'industry_mt',
        'Residential': 'residential_mt',
        'Domestic Aviation': 'aviation_mt'
    }
    
    df_cm = df_cm[df_cm['sector'].isin(sector_map.keys())].copy()
    df_cm['sector'] = df_cm['sector'].map(sector_map)
    df_cm['date'] = pd.to_datetime(df_cm['date'], format='%d/%m/%Y')
    df_yours['date'] = pd.to_datetime(df_yours['date'])
    df_cm['value'] = df_cm['value'] * 1_000_000
    
    df_cm_wide = df_cm.pivot_table(
        index=['date', 'state'], 
        columns='sector', 
        values='value', 
        aggfunc='sum'
    ).reset_index()

    # 4. State-Level Merge (Node Level)
    state_df = pd.merge(
        df_yours, 
        df_cm_wide, 
        on=['date', 'state'], 
        how='inner', 
        suffixes=('_yours', '_cm')
    )

    # 5. National Aggregation (Daily Total Level)
    your_sectors = [c for c in df_yours.columns if c.endswith('_mt')]
    national_yours = df_yours.groupby('date')[your_sectors].sum().reset_index()
    
    cm_sectors = list(sector_map.values())
    national_cm = df_cm_wide.groupby('date')[cm_sectors].sum().reset_index()

    national_df = pd.merge(
        national_yours,
        national_cm,
        on='date',
        how='inner',
        suffixes=('_yours', '_cm')
    ).sort_values('date')

    log("\nADVANCED Carbon Monitor Baseline Cross-Validation Results(2019-2021)")
    sectors = ['power', 'transport', 'industry', 'residential', 'aviation']
    
    for sector in sectors:
        col_yours = f"{sector}_mt_yours"
        col_cm = f"{sector}_mt_cm"
        
        if col_yours in state_df.columns and col_cm in state_df.columns:
            log(f"\nSECTOR: {sector.upper()}")

            # A. STATE-LEVEL (NODE) METRICS
            mask_state = (state_df[col_cm] > 0) & (state_df[col_yours] > 0)
            df_s = state_df[mask_state]
            r_state, _ = pearsonr(df_s[col_yours], df_s[col_cm])
            rho_state, _ = spearmanr(df_s[col_yours], df_s[col_cm])
            
            log(f"  [State/Node Level - Spatial + Temporal Across All States]")
            log(f"    -> Pearson (r):       {r_state:.4f}")
            log(f"    -> Spearman (rho):    {rho_state:.4f}")

            # B. NATIONAL AGGREGATE METRICS
            mask_nat = (national_df[col_cm] > 0) & (national_df[col_yours] > 0)
            df_n = national_df[mask_nat]
            
            y_yours = df_n[col_yours].values
            y_cm = df_n[col_cm].values

            r_nat, _ = pearsonr(y_yours, y_cm)
            rho_nat, _ = spearmanr(y_yours, y_cm)
            
            z_yours = (y_yours - np.mean(y_yours)) / np.std(y_yours)
            z_cm = (y_cm - np.mean(y_cm)) / np.std(y_cm)
            z_rmse = np.sqrt(mean_squared_error(z_yours, z_cm))
            
            log(f"[National Level - Temporal Time-Series Sum]")
            log(f"-> Pearson (r):       {r_nat:.4f}")
            log(f"-> Spearman (rho):    {rho_nat:.4f}")
            log(f"-> Z-Score RMSE:      {z_rmse:.4f}")

            if HAS_DTW:
                dtw_dist, _ = fastdtw(z_yours, z_cm, dist=lambda a, b: abs(a - b))
                norm_dtw = dtw_dist / len(z_yours)
                log(f"-> Normalized DTW:    {norm_dtw:.4f}")
                
    log(f"\nAnalysis complete. Metrics permanently saved to {log_path}")

if __name__ == "__main__":
    run_advanced_validation()