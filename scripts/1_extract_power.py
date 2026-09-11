import os
import sys
import time
from io import StringIO
from pathlib import Path
import pandas as pd
import requests

# CONFIGURATION
START_YEAR = 2023
END_YEAR = 2025

# Get your API key for the power sector from US power 
API_KEY = "PUT_YOUR_EPA_API_KEY_HERE"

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

# ISOLATED GRID PROXY WEIGHTS
# Historically audited proportions of total U.S. power grid emissions (EIA SEDS)
# Used to scale the daily national curve for states disconnected from the EPA API mainland monitors
PROXY_WEIGHTS = {
    'Alaska': 0.0018,  # Historically ~0.18% of national grid
    'Hawaii': 0.0040   # Historically ~0.40% of national grid
}

def fetch_epa_data(year):
    """Downloads a specific year of power plant data from the EPA API."""
    if API_KEY == "PUT_YOUR_EPA_API_KEY_HERE":
        print("[ERROR] Please set your EPA API key via the EPA_API_KEY environment variable or in the script config.")
        sys.exit(1)

    url = "https://api.epa.gov/easey/streaming-services/emissions/apportioned/daily"
    headers = {
        "x-api-key": API_KEY,
        "Accept": "text/csv"
    }
    
    # Request all states combined in one query
    state_codes = "|".join(STATE_MAPPING.keys())
    params = {
        "beginDate": f"{year}-01-01",
        "endDate": f"{year}-12-31",
        "stateCode": state_codes
    }
    
    print(f"Requesting {year} data from EPA servers...")
    response = requests.get(url, headers=headers, params=params)
    
    if response.status_code != 200:
        print(f"Error fetching {year}: HTTP {response.status_code} - {response.text}")
        return None
        
    print(f"Successfully downloaded {year} data.")
    return pd.read_csv(StringIO(response.text), low_memory=False)

def process_data(df):
    """Cleans raw EPA data, applies Dynamic National Proxy, and aggregates by state/date."""
    df.columns = df.columns.str.strip().str.lower()
    
    date_col = next((c for c in df.columns if 'date' in c), None)
    state_col = next((c for c in df.columns if 'state' in c), None)
    co2_col = next((c for c in df.columns if 'co2 mass' in c or 'co2mass' in c), None)
    
    if not all([date_col, state_col, co2_col]):
        print("ERROR: Could not locate Date, State, or CO2 columns in the dataset.")
        return None
        
    df_clean = df[[date_col, state_col, co2_col]].copy()
    df_clean.columns = ['date', 'state_code', 'co2_mass_short_tons']
    
    df_clean['co2_mass_short_tons'] = pd.to_numeric(df_clean['co2_mass_short_tons'], errors='coerce').fillna(0)
    # Convert US Short Tons to Metric Tons (MT)
    df_clean['carbon_emission_mt'] = df_clean['co2_mass_short_tons'] * 0.907185
    
    # Aggregate contiguous states
    df_agg = df_clean.groupby(['state_code', 'date'])['carbon_emission_mt'].sum().reset_index()
    df_agg['state'] = df_agg['state_code'].map(STATE_MAPPING)
    
    # DYNAMIC NATIONAL PROXY SYSTEM
    print("Calculating real-time API curves for isolated grids...")
    national_daily = df_agg.groupby('date')['carbon_emission_mt'].sum().to_dict()
    
    missing_records = []
    for date, nat_total in national_daily.items():
        # Alaska: Scales against national demand curve
        missing_records.append({
            'state': 'Alaska',
            'date': date,
            'carbon_emission_mt': nat_total * PROXY_WEIGHTS['Alaska']
        })
        # Hawaii: Scales against national demand curve
        missing_records.append({
            'state': 'Hawaii',
            'date': date,
            'carbon_emission_mt': nat_total * PROXY_WEIGHTS['Hawaii']
        })
        # District of Columbia: 0.0 (Imports electricity, zero active major power plants)
        missing_records.append({
            'state': 'District of Columbia',
            'date': date,
            'carbon_emission_mt': 0.0
        })
        
    df_missing = pd.DataFrame(missing_records)
    
    # Strip any empty fragments the API might have returned for these regions
    df_agg = df_agg[~df_agg['state'].isin(['Alaska', 'Hawaii', 'District of Columbia'])]
    
    # Merge mainland data with calculated proxy grids
    df_final_raw = pd.concat([df_agg[['state', 'date', 'carbon_emission_mt']], df_missing], ignore_index=True)
    df_final_raw['date'] = pd.to_datetime(df_final_raw['date']).dt.strftime('%Y-%m-%d')
    df_final = df_final_raw.sort_values(by=['date', 'state'])
    
    return df_final

def main():
    print(f"Initializing EPA CAMPD Power Grid Extraction ({START_YEAR}-{END_YEAR})")
    years = list(range(START_YEAR, END_YEAR + 1))
    all_years_data = []
    
    for year in years:
        df_year = fetch_epa_data(year)
        if df_year is not None:
            all_years_data.append(df_year)
        time.sleep(2) 
        
    if not all_years_data:
        print("Extraction failed. No data was downloaded.")
        return
        
    print("\nProcessing, aggregating, and converting units to Metric Tons...")
    master_raw_df = pd.concat(all_years_data, ignore_index=True)
    final_dataset = process_data(master_raw_df)
    
    if final_dataset is not None:
        out_dir = Path("data/processed")
        out_dir.mkdir(parents=True, exist_ok=True)
        
        suffix = f"{str(START_YEAR)[-2:]}_{str(END_YEAR)[-2:]}"
        out_path = out_dir / f"us_power_emissions_{suffix}.csv"
        
        final_dataset.to_csv(out_path, index=False)
        print("\nSUCCESS: Power Sector Dataset created.")
        print(f"Total Rows: {len(final_dataset)}")
        print(f"Saved to: {out_path}")

if __name__ == "__main__":
    main()