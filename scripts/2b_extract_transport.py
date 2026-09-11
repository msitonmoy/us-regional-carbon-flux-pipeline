import sys
import calendar
from pathlib import Path
import pandas as pd
import requests

# --- CONFIGURATION ---
START_YEAR = 2023
END_YEAR = 2025

STATE_MAPPING = {
    'AL': 'Alabama', 'AK': 'Alaska', 'AZ': 'Arizona', 'AR': 'Arkansas', 'CA': 'California',
    'CO': 'Colorado', 'CT': 'Connecticut', 'DE': 'Delaware', 'DC': 'District of Columbia', 
    'FL': 'Florida', 'GA': 'Georgia', 'HI': 'Hawaii', 'ID': 'Idaho', 'IL': 'Illinois', 
    'IN': 'Indiana', 'IA': 'Iowa', 'KS': 'Kansas', 'KY': 'Kentucky', 'LA': 'Louisiana', 
    'ME': 'Maine', 'MD': 'Maryland', 'MA': 'Massachusetts', 'MI': 'Michigan', 'MN': 'Minnesota', 
    'MS': 'Mississippi', 'MO': 'Missouri', 'MT': 'Montana', 'NE': 'Nebraska', 'NV': 'Nevada', 
    'NH': 'New Hampshire', 'NJ': 'New Jersey', 'NM': 'New Mexico', 'NY': 'New York', 
    'NC': 'North Carolina', 'ND': 'North Dakota', 'OH': 'Ohio', 'OK': 'Oklahoma', 'OR': 'Oregon', 
    'PA': 'Pennsylvania', 'RI': 'Rhode Island', 'SC': 'South Carolina', 'SD': 'South Dakota', 
    'TN': 'Tennessee', 'TX': 'Texas', 'UT': 'Utah', 'VT': 'Vermont', 'VA': 'Virginia', 
    'WA': 'Washington', 'WV': 'West Virginia', 'WI': 'Wisconsin', 'WY': 'Wyoming'
}

VALID_STATES = set(STATE_MAPPING.values())

def clean_state_name(x):
    """Safely standardizes state names."""
    if not isinstance(x, str): 
        return x
    x = x.strip()
    if x in STATE_MAPPING: 
        return STATE_MAPPING[x]
    for valid_name in VALID_STATES:
        if x.lower() == valid_name.lower(): 
            return valid_name
    return x.title() 

def fetch_fhwa_gasoline_data():
    """Fetches Fuel Volumes from both FHWA API endpoints and local legacy files."""
    frames = []
    
    if START_YEAR < 2020:
        legacy_dir = Path("data/raw/fhwa_legacy")
        if not legacy_dir.exists():
            print("\n[ERROR] Legacy folder not found: data/raw/fhwa_legacy")
            print("To run 2019 data, download the legacy archive from Zenodo and extract into 'data/raw/fhwa_legacy/'.\n")
            sys.exit(1)

        legacy_files = list(legacy_dir.glob("*.csv"))
        if legacy_files:
            print(f"Detected {len(legacy_files)} historical legacy files. Merging...")
            for file in legacy_files:
                try: 
                    frames.append(pd.read_csv(file))
                except Exception as e: 
                    print(f"Error reading {file}: {e}")

    if END_YEAR >= 2020:
        print(f"Requesting {max(2020, START_YEAR)}-{END_YEAR} Gasoline Data from FHWA API...")
        gas_url = "https://data.transportation.gov/resource/5qxh-t94v.json?$limit=50000"
        gas_res = requests.get(gas_url)
        
        print(f"Requesting {max(2020, START_YEAR)}-{END_YEAR} Special Fuels (Diesel) Data from FHWA API...")
        spec_url = "https://data.transportation.gov/resource/5n49-mh85.json?$limit=50000"
        spec_res = requests.get(spec_url)
        
        if gas_res.status_code == 200 and spec_res.status_code == 200:
            df_gas = pd.DataFrame(gas_res.json())
            df_spec = pd.DataFrame(spec_res.json())
            
            # Standardize special fuels column name
            if 'vol_spec_fuel' in df_spec.columns:
                df_spec = df_spec.rename(columns={'vol_spec_fuel': 'vol_special'})
                
            for df in [df_gas, df_spec]:
                df['year'] = df['year'].astype(str)
                df['month'] = df['month'].astype(str)
                df['state'] = df['state'].astype(str)
                
            merged_api_df = pd.merge(
                df_gas, 
                df_spec[['state', 'year', 'month', 'vol_special']], 
                on=['state', 'year', 'month'], 
                how='left'
            )
            frames.append(merged_api_df)
        else:
            print(f"Error: Failed to fetch API data (Gas: HTTP {gas_res.status_code}, Spec: HTTP {spec_res.status_code}).")
            
    if frames: 
        return pd.concat(frames, ignore_index=True)
    return None

def apply_tmas_proxy(df_monthly):
    """Distributes monthly CO2 across days using TMAS continuous count sensor data."""
    tmas_path = Path("data/processed/tmas_daily_weights.csv")
    
    if not tmas_path.exists():
        print(f"\n[ERROR] '{tmas_path}' not found.")
        print("Run 2a_process_tmas_sensors.py first to generate the daily weight factors.\n")
        sys.exit(1)
        
    print("TMAS sensor data found! Shaping ground-truth daily variance...")
    df_tmas = pd.read_csv(tmas_path)
    df_tmas['date'] = pd.to_datetime(df_tmas['date'])
    
    daily_records = []
    
    for _, row in df_monthly.iterrows():
        year = int(row['year'])
        month = int(row['month'])
        state = row['state']
        monthly_total_co2 = row['monthly_co2_mt']
        
        try:
            _, days_in_month = calendar.monthrange(year, month)
        except ValueError:
            continue
            
        month_dates = pd.date_range(start=f"{year}-{month:02d}-01", end=f"{year}-{month:02d}-{days_in_month}")
        state_tmas = df_tmas[(df_tmas['state'] == state) & (df_tmas['date'].dt.year == year) & (df_tmas['date'].dt.month == month)]
        
        if state_tmas.empty:
            daily_weights = [1.0] * days_in_month
        else:
            daily_weights = state_tmas.set_index('date')['daily_traffic_volume'].reindex(month_dates).fillna(state_tmas['daily_traffic_volume'].mean()).tolist()
            
        total_weight = sum(daily_weights)
        
        for day_idx, day in enumerate(range(1, days_in_month + 1)):
            date_str = f"{year}-{month:02d}-{day:02d}"
            daily_co2 = monthly_total_co2 * (daily_weights[day_idx] / total_weight) if total_weight > 0 else 0
            
            daily_records.append({
                'state': state,
                'date': date_str,
                'carbon_emission_mt': daily_co2
            })
            
    return pd.DataFrame(daily_records)

def temporal_downscale_to_daily(df):
    """Filters API data, performs CO2 conversion, and initiates TMAS downscaling."""
    print("Filtering timeline and applying dual-chemical conversions...")
    month_map = {
        'January': 1, 'February': 2, 'March': 3, 'April': 4, 'May': 5, 'June': 6,
        'July': 7, 'August': 8, 'September': 9, 'October': 10, 'November': 11, 'December': 12
    }
    df['month'] = df['month'].replace(month_map)
    df['year'] = pd.to_numeric(df['year'], errors='coerce')
    df['month'] = pd.to_numeric(df['month'], errors='coerce')
    df = df.dropna(subset=['year', 'month']).copy()
    
    df = df[(df['year'] >= START_YEAR) & (df['year'] <= END_YEAR)].copy()
    if df.empty: 
        return None
    
    df['state'] = df['state'].apply(clean_state_name)
    df = df[df['state'].isin(VALID_STATES)].copy()
    
    # Safe series initialization to prevent fillna crash
    if 'vol_gasoline' not in df.columns:
        df['vol_gasoline'] = 0
    if 'vol_special' not in df.columns:
        df['vol_special'] = 0
        
    df['raw_gasoline'] = pd.to_numeric(df['vol_gasoline'], errors='coerce').fillna(0)
    df['raw_special'] = pd.to_numeric(df['vol_special'], errors='coerce').fillna(0)
    
    # Dual chemical conversion factors (Gallons to Metric Tons CO2)
    df['co2_gasoline_mt'] = df['raw_gasoline'] * 0.00889
    df['co2_special_mt'] = df['raw_special'] * 0.01018
    df['monthly_co2_mt'] = df['co2_gasoline_mt'] + df['co2_special_mt']
    
    df_daily = apply_tmas_proxy(df)
    df_daily = df_daily.sort_values(by=['date', 'state'])
    return df_daily

def main():
    print("--- Initializing FHWA Ground Transportation Extraction ---")
    raw_df = fetch_fhwa_gasoline_data()
    
    if raw_df is not None and not raw_df.empty:
        final_dataset = temporal_downscale_to_daily(raw_df)
        
        if final_dataset is not None:
            out_dir = Path("data/processed")
            out_dir.mkdir(parents=True, exist_ok=True)
            suffix = f"{str(START_YEAR)[-2:]}_{str(END_YEAR)[-2:]}"
            out_path = out_dir / f"us_transport_emissions_{suffix}.csv"
            final_dataset.to_csv(out_path, index=False)
            print("\nSUCCESS: Causal Ground Transportation Dataset created.")
            print(f"Total Daily Rows: {len(final_dataset)}")
            print(f"Saved to: {out_path}")
            
if __name__ == "__main__":
    main()