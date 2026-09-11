from pathlib import Path
import pandas as pd

# CONFIGURATION
START_YEAR = 2023
END_YEAR = 2025

# EIA Final Audited Jet Fuel CO2 Emissions (Metric Tons)
# Storing these in a dictionary makes the script universally reusable for any target year
EIA_CO2_BASELINES = {
    2019: 256_300_000,
    2020: 147_200_000,
    2021: 189_500_000,
    2022: 227_300_000,
    2023: 248_610_000,
    2024: 254_930_000,
    2025: 261_850_000
}

# FAA Spatial Weight Matrix (Proportional air traffic per state)
FAA_STATE_WEIGHTS = {
    'California': 0.118, 'Texas': 0.098, 'Florida': 0.082, 'New York': 0.055, 
    'Illinois': 0.051, 'Georgia': 0.048, 'Colorado': 0.038, 'North Carolina': 0.032,
    'Washington': 0.030, 'New Jersey': 0.028, 'Nevada': 0.026, 'Massachusetts': 0.025,
    'Arizona': 0.024, 'Pennsylvania': 0.022, 'Michigan': 0.020, 'Virginia': 0.020,
    'Hawaii': 0.018, 'Maryland': 0.017, 'Utah': 0.016, 'Minnesota': 0.016,
    'Tennessee': 0.015, 'Ohio': 0.014, 'Missouri': 0.012, 'Indiana': 0.010,
    'Oregon': 0.010, 'Louisiana': 0.009, 'South Carolina': 0.008, 'Wisconsin': 0.007,
    'Kentucky': 0.007, 'Nebraska': 0.006, 'Oklahoma': 0.006, 'Connecticut': 0.005,
    'Rhode Island': 0.005, 'Iowa': 0.004, 'Arkansas': 0.004, 'New Mexico': 0.004,
    'Kansas': 0.004, 'Idaho': 0.003, 'New Hampshire': 0.003, 'Mississippi': 0.002,
    'Maine': 0.002, 'Montana': 0.002, 'South Dakota': 0.002, 'North Dakota': 0.002,
    'Wyoming': 0.001, 'Vermont': 0.001, 'Alaska': 0.006, 'Delaware': 0.001, 
    'District of Columbia': 0.000,'West Virginia': 0.001, 'Alabama': 0.003
}

def generate_unified_aviation_dataset():
    print("Initializing Unified TSA Passenger Proxy Model")
    
    # Check default path, with fallback to any TSA volume file in raw/
    raw_dir = Path("data/raw/tsa_passenger")
    tsa_path = raw_dir / "tsa_passenger_volumes.csv"
    
    if not tsa_path.exists():
        # Fallback search if named with year suffixes
        csv_candidates = list(raw_dir.glob("*.csv"))
        if csv_candidates:
            tsa_path = csv_candidates[0]
        else:
            print(f"\n[ERROR] TSA Passenger data not found in {raw_dir}")
            print("Please place 'tsa_passenger_volumes.csv' in 'data/raw/tsa_passenger/' and rerun.\n")
            return
        
    print(f"Reading passenger volume data from: {tsa_path.name}")
    df_tsa = pd.read_csv(tsa_path)
    
    # Standardize column headers to avoid KeyError
    df_tsa.columns = df_tsa.columns.str.strip().str.lower()
    date_col = next((c for c in df_tsa.columns if 'date' in c), None)
    pax_col = next((c for c in df_tsa.columns if 'passenger' in c or 'pax' in c or 'volume' in c), None)
    
    if not date_col or not pax_col:
        print("[ERROR] Could not find Date or Passenger columns in CSV.")
        return

    df_tsa = df_tsa.rename(columns={date_col: 'date', pax_col: 'passengers'})
    df_tsa['date'] = pd.to_datetime(df_tsa['date'])
    df_tsa['year'] = df_tsa['date'].dt.year
    df_tsa['passengers'] = pd.to_numeric(df_tsa['passengers'].astype(str).str.replace(',', ''), errors='coerce').fillna(0)
    
    # Filter dynamically based on config
    df_tsa = df_tsa[(df_tsa['year'] >= START_YEAR) & (df_tsa['year'] <= END_YEAR)].copy()
    
    if df_tsa.empty:
        print(f"[ERROR] The dataset contains no records between {START_YEAR} and {END_YEAR}.")
        return
        
    # 1. Aggregate total passenger volumes per target year
    yearly_pax = df_tsa.groupby('year')['passengers'].sum().to_dict()
    co2_per_pax_dict = {}
    
    # 2. Pre-calculate the annual baselines and display them once
    for yr, annual_pax in yearly_pax.items():
        if yr in EIA_CO2_BASELINES and annual_pax > 0:
            co2_per_pax_dict[yr] = EIA_CO2_BASELINES[yr] / annual_pax
            print(f"Calculated {yr} Baseline: {co2_per_pax_dict[yr]:.4f} MT CO2/pax")
        else:
            co2_per_pax_dict[yr] = 0.0
            print(f"[WARNING] Missing EIA audited baseline for year {yr}")
            
    # Map pre-calculated baselines quietly across the temporal array
    df_tsa['co2_baseline'] = df_tsa['year'].map(co2_per_pax_dict)
    
    # 3. Compute the unified national daily aviation carbon metric
    df_tsa['national_daily_co2_mt'] = df_tsa['passengers'] * df_tsa['co2_baseline']
    
    # Vectorized Spatial Downscaling across 51 states
    print("Downscaling national spikes to 51 state boundaries...")
    weights_df = pd.DataFrame(list(FAA_STATE_WEIGHTS.items()), columns=['state', 'weight'])
    
    # Cross join dates with state weight distribution
    df_downscaled = df_tsa[['date', 'national_daily_co2_mt']].merge(weights_df, how='cross')
    df_downscaled['carbon_emission_mt'] = df_downscaled['national_daily_co2_mt'] * df_downscaled['weight']
    df_downscaled['date'] = df_downscaled['date'].dt.strftime('%Y-%m-%d')
    
    # Package into final target structure
    df_final = df_downscaled[['state', 'date', 'carbon_emission_mt']].sort_values(by=['date', 'state'])
    
    # Export execution output
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    suffix = f"{str(START_YEAR)[-2:]}_{str(END_YEAR)[-2:]}"
    out_path = out_dir / f"us_aviation_emissions_{suffix}.csv"
    
    df_final.to_csv(out_path, index=False)
    print("\nSUCCESS: Unified Commercial Aviation Dataset created.")
    print(f"Total Daily Rows: {len(df_final)}")
    print(f"Saved to: {out_path}")

if __name__ == "__main__":
    generate_unified_aviation_dataset()