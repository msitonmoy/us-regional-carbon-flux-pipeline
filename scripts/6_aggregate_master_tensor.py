import pandas as pd
import numpy as np
from pathlib import Path

# GLOBAL CONFIGURATION

START_YEAR = 2023
END_YEAR = 2025

suffix = f"{str(START_YEAR)[-2:]}_{str(END_YEAR)[-2:]}"

STATES_51 = sorted([
    'Alabama', 'Alaska', 'Arizona', 'Arkansas', 'California', 'Colorado', 'Connecticut', 'Delaware',
    'District of Columbia', 'Florida', 'Georgia', 'Hawaii', 'Idaho', 'Illinois', 'Indiana', 'Iowa',
    'Kansas', 'Kentucky', 'Louisiana', 'Maine', 'Maryland', 'Massachusetts', 'Michigan', 'Minnesota',
    'Mississippi', 'Missouri', 'Montana', 'Nebraska', 'Nevada', 'New Hampshire', 'New Jersey',
    'New Mexico', 'New York', 'North Carolina', 'North Dakota', 'Ohio', 'Oklahoma', 'Oregon',
    'Pennsylvania', 'Rhode Island', 'South Carolina', 'South Dakota', 'Tennessee', 'Texas', 'Utah',
    'Vermont', 'Virginia', 'Washington', 'West Virginia', 'Wisconsin', 'Wyoming'
])

FILE_PATHS = {
    'power_mt': f'data/processed/us_power_emissions_{suffix}.csv',
    'transport_mt': f'data/processed/us_transport_emissions_{suffix}.csv',
    'aviation_mt': f'data/processed/us_aviation_emissions_{suffix}.csv',
    'industry_mt': f'data/processed/us_industrial_emissions_{suffix}.csv',
    'residential_mt': f'data/processed/us_residential_emissions_{suffix}.csv'
}

def create_master_skeleton():
    """Creates a perfect Cartesian grid matching the configured timeline across all 51 states."""
    # Dynamically establish the spatial-temporal index boundary
    start_date = f"{START_YEAR}-01-01"
    end_date = f"{END_YEAR}-12-31"
    
    dates = pd.date_range(start=start_date, end=end_date, freq='D').strftime('%Y-%m-%d')
    
    # Create the Cartesian product of all Dates and all States
    idx = pd.MultiIndex.from_product([dates, STATES_51], names=['date', 'state'])
    df_skeleton = pd.DataFrame(index=idx).reset_index()
    return df_skeleton

def merge_and_impute(df_master):
    """Left-merges all sectors onto the skeleton and zero-imputes missing data."""
    print("Mapping Sector Data onto the Cartesian Skeleton...")
    
    for sector_name, file_path in FILE_PATHS.items():
        if not Path(file_path).exists():
            print(f"ERROR: Cannot find {file_path}")
            continue
            
        df_sector = pd.read_csv(file_path)
        
        # Standardize columns
        df_sector['date'] = df_sector['date'].astype(str)
        if 'carbon_emission_mt' in df_sector.columns:
            df_sector = df_sector.rename(columns={'carbon_emission_mt': sector_name})
            
        # Select only the columns we need to merge
        df_sector = df_sector[['date', 'state', sector_name]]
        
        # LEFT MERGE: This forces the data onto the skeleton. Missing states become NaN.
        df_master = pd.merge(df_master, df_sector, on=['date', 'state'], how='left')
        
        # ZERO IMPUTATION: Convert NaN to 0.0 (Safely pads disconnected nodes like HI/DC)
        missing_count = df_master[sector_name].isna().sum()
        if missing_count > 0:
            print(f"  -> {sector_name}: Imputed {missing_count} missing daily nodes with 0.0")
            df_master[sector_name] = df_master[sector_name].fillna(0.0)
        else:
            print(f"  -> {sector_name}: Perfect mapping. No imputation needed.")
            
    return df_master

def validate_tensor(df_master, expected_days):
    """Academic Sanity Checks"""
    print("\nRunning Final Tensor Validation")
    
    expected_rows = expected_days * len(STATES_51)
    actual_rows = len(df_master)
    if actual_rows == expected_rows:
        print(f"[PASS] Exact Row Count: {actual_rows:,} (Perfect Dimensionality)")
    else:
        print(f"[FAIL] Dimensions broken. Expected {expected_rows:,}, got {actual_rows:,}")
        
    if df_master.isnull().sum().sum() == 0:
        print(f"[PASS] Zero nulls. Tensor is completely solid.")
    else:
        print(f"[FAIL] Nulls detected in the tensor!")

def main():
    print(f"Initializing Advanced Cartesian Tensor Merge for {START_YEAR}-{END_YEAR}")
    
    # 1. Build the Skeleton
    df_master = create_master_skeleton()
    total_days = df_master['date'].nunique()
    
    # 2. Merge and Zero-Impute
    df_master = merge_and_impute(df_master)
    
    # 3. Calculate Total
    df_master['total_carbon_mt'] = (
        df_master['power_mt'] + 
        df_master['transport_mt'] + 
        df_master['aviation_mt'] + 
        df_master['industry_mt'] + 
        df_master['residential_mt']
    )
    
    # 4. Sort and Validate
    df_master = df_master.sort_values(by=['date', 'state'])
    cols = ['date', 'state', 'power_mt', 'transport_mt', 'aviation_mt', 'industry_mt', 'residential_mt', 'total_carbon_mt']
    df_master = df_master[cols]
    
    validate_tensor(df_master, total_days)
    
    # 5. Save
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"master_carbon_emission_dataset_{START_YEAR}_{END_YEAR}.csv"
    
    df_master.to_csv(out_path, index=False)
    print(f"\nMAGNIFICENT SUCCESS: Master Dataset Generated!")
    print(f"Saved to: {out_path}")

if __name__ == "__main__":
    main()