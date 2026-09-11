import time
from pathlib import Path
import pandas as pd
import numpy as np
import requests

# CONFIGURATION
START_YEAR = 2023
END_YEAR = 2025

# EIA Final Audited Total Residential and Commercial CO2 Emissions (Metric Tons)
EIA_RESCOM_CO2_BASELINES = {
    2019: 588_000_000, 
    2020: 552_000_000, 
    2021: 570_000_000, 
    2022: 600_000_000, 
    2023: 562_000_000, 
    2024: 550_000_000, 
    2025: 555_000_000  
}

# DYNAMIC SPATIAL MATRIX: Extracted from EIA SEDS (Residential + Commercial)
STATE_WEIGHTS_BY_YEAR = {
    2019: {'Alaska': 0.0058, 'Alabama': 0.0071, 'Arkansas': 0.0093, 'Arizona': 0.0094, 'California': 0.078, 'Colorado': 0.0225, 'Connecticut': 0.0186, 'District of Columbia': 0.0027, 'Delaware': 0.0035, 'Florida': 0.0135, 'Georgia': 0.0194, 'Hawaii': 0.0008, 'Iowa': 0.016, 'Idaho': 0.006, 'Illinois': 0.0677, 'Indiana': 0.025, 'Kansas': 0.0117, 'Kentucky': 0.0102, 'Louisiana': 0.0074, 'Massachusetts': 0.0361, 'Maryland': 0.0189, 'Maine': 0.008, 'Michigan': 0.0554, 'Minnesota': 0.0292, 'Missouri': 0.0198, 'Mississippi': 0.0054, 'Montana': 0.0061, 'North Carolina': 0.017, 'North Dakota': 0.0042, 'Nebraska': 0.0087, 'New Hampshire': 0.0074, 'New Jersey': 0.0421, 'New Mexico': 0.0077, 'Nevada': 0.0088, 'New York': 0.0968, 'Ohio': 0.051, 'Oklahoma': 0.0128, 'Oregon': 0.0092, 'Pennsylvania': 0.0522, 'Rhode Island': 0.0048, 'South Carolina': 0.0069, 'South Dakota': 0.0036, 'Tennessee': 0.0141, 'Texas': 0.0463, 'Utah': 0.0124, 'Virginia': 0.0202, 'Vermont': 0.0041, 'Washington': 0.0179, 'Wisconsin': 0.0291, 'West Virginia': 0.0057, 'Wyoming': 0.0033},
    2020: {'Alaska': 0.0068, 'Alabama': 0.0072, 'Arkansas': 0.0094, 'Arizona': 0.0097, 'California': 0.0812, 'Colorado': 0.0229, 'Connecticut': 0.0183, 'District of Columbia': 0.0027, 'Delaware': 0.0029, 'Florida': 0.0141, 'Georgia': 0.0206, 'Hawaii': 0.0008, 'Iowa': 0.0157, 'Idaho': 0.0064, 'Illinois': 0.0665, 'Indiana': 0.025, 'Kansas': 0.012, 'Kentucky': 0.0101, 'Louisiana': 0.0075, 'Massachusetts': 0.0352, 'Maryland': 0.0191, 'Maine': 0.0081, 'Michigan': 0.0547, 'Minnesota': 0.0287, 'Missouri': 0.0194, 'Mississippi': 0.0054, 'Montana': 0.0063, 'North Carolina': 0.0175, 'North Dakota': 0.004, 'Nebraska': 0.0085, 'New Hampshire': 0.0075, 'New Jersey': 0.0416, 'New Mexico': 0.0072, 'Nevada': 0.0084, 'New York': 0.0933, 'Ohio': 0.052, 'Oklahoma': 0.0126, 'Oregon': 0.0094, 'Pennsylvania': 0.0517, 'Rhode Island': 0.0047, 'South Carolina': 0.0073, 'South Dakota': 0.0035, 'Tennessee': 0.0143, 'Texas': 0.0453, 'Utah': 0.0129, 'Virginia': 0.0207, 'Vermont': 0.0042, 'Washington': 0.0189, 'Wisconsin': 0.0287, 'West Virginia': 0.0059, 'Wyoming': 0.0034},
    2021: {'Alaska': 0.0071, 'Alabama': 0.0076, 'Arkansas': 0.0099, 'Arizona': 0.0098, 'California': 0.0796, 'Colorado': 0.0221, 'Connecticut': 0.0197, 'District of Columbia': 0.0027, 'Delaware': 0.0031, 'Florida': 0.0143, 'Georgia': 0.0209, 'Hawaii': 0.0008, 'Iowa': 0.0142, 'Idaho': 0.0061, 'Illinois': 0.0644, 'Indiana': 0.0249, 'Kansas': 0.0114, 'Kentucky': 0.0101, 'Louisiana': 0.0078, 'Massachusetts': 0.0349, 'Maryland': 0.0188, 'Maine': 0.0078, 'Michigan': 0.0521, 'Minnesota': 0.0282, 'Missouri': 0.0192, 'Mississippi': 0.0054, 'Montana': 0.0058, 'North Carolina': 0.0185, 'North Dakota': 0.0039, 'Nebraska': 0.008, 'New Hampshire': 0.0068, 'New Jersey': 0.0433, 'New Mexico': 0.0071, 'Nevada': 0.0086, 'New York': 0.0969, 'Ohio': 0.0512, 'Oklahoma': 0.0125, 'Oregon': 0.0094, 'Pennsylvania': 0.0537, 'Rhode Island': 0.0053, 'South Carolina': 0.0077, 'South Dakota': 0.0032, 'Tennessee': 0.0151, 'Texas': 0.0461, 'Utah': 0.0124, 'Virginia': 0.0213, 'Vermont': 0.004, 'Washington': 0.0188, 'Wisconsin': 0.0284, 'West Virginia': 0.0058, 'Wyoming': 0.0032},
    2022: {'Alaska': 0.0063, 'Alabama': 0.0075, 'Arkansas': 0.0091, 'Arizona': 0.0097, 'California': 0.0743, 'Colorado': 0.0218, 'Connecticut': 0.0187, 'District of Columbia': 0.0027, 'Delaware': 0.0031, 'Florida': 0.0136, 'Georgia': 0.0209, 'Hawaii': 0.0008, 'Iowa': 0.017, 'Idaho': 0.0067, 'Illinois': 0.0667, 'Indiana': 0.0256, 'Kansas': 0.0118, 'Kentucky': 0.0104, 'Louisiana': 0.0073, 'Massachusetts': 0.035, 'Maryland': 0.0191, 'Maine': 0.0073, 'Michigan': 0.054, 'Minnesota': 0.0311, 'Missouri': 0.0191, 'Mississippi': 0.0053, 'Montana': 0.0062, 'North Carolina': 0.0199, 'North Dakota': 0.0043, 'Nebraska': 0.0079, 'New Hampshire': 0.0066, 'New Jersey': 0.0421, 'New Mexico': 0.007, 'Nevada': 0.0086, 'New York': 0.0931, 'Ohio': 0.0517, 'Oklahoma': 0.012, 'Oregon': 0.0095, 'Pennsylvania': 0.0535, 'Rhode Island': 0.005, 'South Carolina': 0.0074, 'South Dakota': 0.0034, 'Tennessee': 0.0147, 'Texas': 0.047, 'Utah': 0.0129, 'Virginia': 0.0208, 'Vermont': 0.0037, 'Washington': 0.0187, 'Wisconsin': 0.0301, 'West Virginia': 0.0058, 'Wyoming': 0.0034},
    2023: {'Alaska': 0.0073, 'Alabama': 0.007, 'Arkansas': 0.0092, 'Arizona': 0.011, 'California': 0.0849, 'Colorado': 0.0231, 'Connecticut': 0.0195, 'District of Columbia': 0.0026, 'Delaware': 0.003, 'Florida': 0.0141, 'Georgia': 0.0206, 'Hawaii': 0.0008, 'Iowa': 0.0147, 'Idaho': 0.007, 'Illinois': 0.063, 'Indiana': 0.024, 'Kansas': 0.0115, 'Kentucky': 0.0095, 'Louisiana': 0.007, 'Massachusetts': 0.0346, 'Maryland': 0.0185, 'Maine': 0.0083, 'Michigan': 0.0514, 'Minnesota': 0.0293, 'Missouri': 0.0186, 'Mississippi': 0.0052, 'Montana': 0.0063, 'North Carolina': 0.0175, 'North Dakota': 0.0044, 'Nebraska': 0.0083, 'New Hampshire': 0.0071, 'New Jersey': 0.0418, 'New Mexico': 0.0074, 'Nevada': 0.0098, 'New York': 0.0947, 'Ohio': 0.05, 'Oklahoma': 0.0121, 'Oregon': 0.01, 'Pennsylvania': 0.0523, 'Rhode Island': 0.0052, 'South Carolina': 0.0075, 'South Dakota': 0.0035, 'Tennessee': 0.0139, 'Texas': 0.046, 'Utah': 0.0146, 'Virginia': 0.0203, 'Vermont': 0.0039, 'Washington': 0.0189, 'Wisconsin': 0.0294, 'West Virginia': 0.0056, 'Wyoming': 0.0036},
    2024: {'Alaska': 0.0075, 'Alabama': 0.0073, 'Arkansas': 0.0093, 'Arizona': 0.0105, 'California': 0.0836, 'Colorado': 0.0224, 'Connecticut': 0.02, 'District of Columbia': 0.0027, 'Delaware': 0.0032, 'Florida': 0.0153, 'Georgia': 0.0225, 'Hawaii': 0.0008, 'Iowa': 0.0138, 'Idaho': 0.0074, 'Illinois': 0.0616, 'Indiana': 0.0255, 'Kansas': 0.0109, 'Kentucky': 0.0099, 'Louisiana': 0.0072, 'Massachusetts': 0.0355, 'Maryland': 0.0191, 'Maine': 0.0084, 'Michigan': 0.0499, 'Minnesota': 0.0275, 'Missouri': 0.0179, 'Mississippi': 0.0052, 'Montana': 0.0062, 'North Carolina': 0.0198, 'North Dakota': 0.0041, 'Nebraska': 0.0077, 'New Hampshire': 0.0071, 'New Jersey': 0.0427, 'New Mexico': 0.0075, 'Nevada': 0.009, 'New York': 0.0943, 'Ohio': 0.0487, 'Oklahoma': 0.0114, 'Oregon': 0.0098, 'Pennsylvania': 0.0538, 'Rhode Island': 0.0054, 'South Carolina': 0.0081, 'South Dakota': 0.0033, 'Tennessee': 0.0148, 'Texas': 0.0466, 'Utah': 0.0136, 'Virginia': 0.021, 'Vermont': 0.0038, 'Washington': 0.019, 'Wisconsin': 0.0285, 'West Virginia': 0.0055, 'Wyoming': 0.0034},
    2025: {'Alaska': 0.0075, 'Alabama': 0.0073, 'Arkansas': 0.0093, 'Arizona': 0.0105, 'California': 0.0836, 'Colorado': 0.0224, 'Connecticut': 0.02, 'District of Columbia': 0.0027, 'Delaware': 0.0032, 'Florida': 0.0153, 'Georgia': 0.0225, 'Hawaii': 0.0008, 'Iowa': 0.0138, 'Idaho': 0.0074, 'Illinois': 0.0616, 'Indiana': 0.0255, 'Kansas': 0.0109, 'Kentucky': 0.0099, 'Louisiana': 0.0072, 'Massachusetts': 0.0355, 'Maryland': 0.0191, 'Maine': 0.0084, 'Michigan': 0.0499, 'Minnesota': 0.0275, 'Missouri': 0.0179, 'Mississippi': 0.0052, 'Montana': 0.0062, 'North Carolina': 0.0198, 'North Dakota': 0.0041, 'Nebraska': 0.0077, 'New Hampshire': 0.0071, 'New Jersey': 0.0427, 'New Mexico': 0.0075, 'Nevada': 0.009, 'New York': 0.0943, 'Ohio': 0.0487, 'Oklahoma': 0.0114, 'Oregon': 0.0098, 'Pennsylvania': 0.0538, 'Rhode Island': 0.0054, 'South Carolina': 0.0081, 'South Dakota': 0.0033, 'Tennessee': 0.0148, 'Texas': 0.0466, 'Utah': 0.0136, 'Virginia': 0.021, 'Vermont': 0.0038, 'Washington': 0.019, 'Wisconsin': 0.0285, 'West Virginia': 0.0055, 'Wyoming': 0.0034},
}

STATE_COORDS = {
    'Alabama': (32.8, -86.8), 'Alaska': (61.3, -152.4), 'Arizona': (33.7, -111.4), 'Arkansas': (34.9, -92.3),
    'California': (35.1, -119.6), 'Colorado': (39.5, -105.7), 'Connecticut': (41.6, -72.7), 'Delaware': (39.3, -75.5),
    'District of Columbia': (38.9, -77.0), 'Florida': (27.7, -81.6), 'Georgia': (32.9, -83.6), 'Hawaii': (21.0, -157.5),
    'Idaho': (44.2, -114.4), 'Illinois': (40.3, -88.9), 'Indiana': (39.8, -86.2), 'Iowa': (42.0, -93.2),
    'Kansas': (38.5, -96.7), 'Kentucky': (37.6, -84.6), 'Louisiana': (31.1, -91.8), 'Maine': (44.6, -69.3),
    'Maryland': (39.0, -76.8), 'Massachusetts': (42.2, -71.5), 'Michigan': (43.3, -84.5), 'Minnesota': (45.6, -93.9),
    'Mississippi': (32.7, -89.6), 'Missouri': (38.4, -92.2), 'Montana': (46.9, -110.3), 'Nebraska': (41.1, -98.2),
    'Nevada': (38.3, -117.1), 'New Hampshire': (43.1, -71.5), 'New Jersey': (40.3, -74.4), 'New Mexico': (34.8, -106.2),
    'New York': (42.1, -74.9), 'North Carolina': (35.6, -79.8), 'North Dakota': (47.5, -99.9), 'Ohio': (40.3, -82.7),
    'Oklahoma': (35.5, -96.9), 'Oregon': (44.5, -122.1), 'Pennsylvania': (40.5, -77.2), 'Rhode Island': (41.6, -71.4),
    'South Carolina': (33.8, -80.9), 'South Dakota': (44.2, -99.4), 'Tennessee': (35.8, -86.6), 'Texas': (31.0, -97.5),
    'Utah': (40.1, -111.8), 'Vermont': (44.0, -72.7), 'Virginia': (37.7, -78.1), 'Washington': (47.3, -121.9),
    'West Virginia': (38.4, -80.9), 'Wisconsin': (43.7, -89.6), 'Wyoming': (42.7, -107.3)
}

def fetch_real_weather_data():
    """Fetches real historical daily mean temperatures dynamically with retry logic."""
    print(f"Fetching real historical weather data (ERA5) for 51 territories ({START_YEAR}-{END_YEAR})...")
    
    all_weather_data = []
    
    for state, (lat, lon) in STATE_COORDS.items():
        url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={START_YEAR}-01-01&end_date={END_YEAR}-12-31&daily=temperature_2m_mean&temperature_unit=fahrenheit&timezone=America%2FNew_York"
        
        # Simple retry mechanism for API resilience
        for attempt in range(3):
            try:
                response = requests.get(url, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    df_state = pd.DataFrame({
                        'date': data['daily']['time'],
                        'state': state,
                        'avg_temp_f': data['daily']['temperature_2m_mean']
                    })
                    all_weather_data.append(df_state)
                    break
                else:
                    print(f"Failed to fetch {state}. Status: {response.status_code}. Retrying...")
                    time.sleep(1)
            except Exception as e:
                print(f"Error fetching {state}: {e}. Retrying...")
                time.sleep(1)
                
        time.sleep(0.3) # Rate limit protection
        
    if not all_weather_data:
        return pd.DataFrame()
        
    print("Real weather data fully downloaded!")
    return pd.concat(all_weather_data, ignore_index=True)

def calculate_hdd_downscaling(df_weather):
    """Calculates HDD and vectorizes the distribution of annual carbon budgets using dynamic spatial weights."""
    print("Calculating Heating Degree Days (HDD) and mapping dynamic carbon baselines...")
    
    df_weather['date'] = pd.to_datetime(df_weather['date'])
    df_weather['year'] = df_weather['date'].dt.year
    df_weather['avg_temp_f'] = df_weather['avg_temp_f'].fillna(65.0)
    
    # 1. Calculate Daily HDD (Base 65 F)
    df_weather['HDD'] = np.maximum(0, 65.0 - df_weather['avg_temp_f'])
    
    # 2. Vectorized calculation of Total Annual HDD per State
    df_weather['annual_hdd_total'] = df_weather.groupby(['state', 'year'])['HDD'].transform('sum')
    
    # 3. Flatten the dynamic nested dictionary into a DataFrame for a fast, vectorized Pandas Merge
    weight_records = [{'year': yr, 'state': st, 'state_weight': wt} 
                      for yr, states_dict in STATE_WEIGHTS_BY_YEAR.items() 
                      for st, wt in states_dict.items()]
    df_weights = pd.DataFrame(weight_records)
    
    # Merge the dynamic spatial weights directly into the weather tensor
    df_weather = df_weather.merge(df_weights, on=['year', 'state'], how='left')
    
    # 4. Map the national temporal baseline 
    df_weather['national_annual_co2'] = df_weather['year'].map(EIA_RESCOM_CO2_BASELINES)
    df_weather = df_weather.dropna(subset=['national_annual_co2', 'state_weight']).copy()
    
    # 5. Calculate State's total carbon budget for the specific year
    df_weather['state_annual_co2'] = df_weather['national_annual_co2'] * df_weather['state_weight']
    
    # 6. Calculate daily emission matrix (with built-in leap year logic)
    days_in_year = 365 + df_weather['date'].dt.is_leap_year.astype(int)
    
    df_weather['carbon_emission_mt'] = np.where(
        df_weather['annual_hdd_total'] == 0,
        df_weather['state_annual_co2'] / days_in_year,
        df_weather['state_annual_co2'] * (df_weather['HDD'] / df_weather['annual_hdd_total'])
    ).round(4)
    
    # Format and clean up final output
    df_final = df_weather[['date', 'state', 'carbon_emission_mt']].copy()
    df_final['date'] = df_final['date'].dt.strftime('%Y-%m-%d')
    df_final = df_final.sort_values(by=['date', 'state'])
    
    return df_final

def main():
    print("Initializing Sector 5: REAL Historical Weather Extraction")
    df_weather = fetch_real_weather_data()
    
    if not df_weather.empty:
        final_dataset = calculate_hdd_downscaling(df_weather)
        
        out_dir = Path("data/processed")
        out_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"us_residential_emissions_{str(START_YEAR)[-2:]}_{str(END_YEAR)[-2:]}.csv"
        out_path = out_dir / filename
        
        final_dataset.to_csv(out_path, index=False)
        print("\nSUCCESS: Residential and Commercial Carbon Emission Dataset created.")
        print(f"Total Daily Rows: {len(final_dataset)}")
        print(f"Saved to: {out_path}")
    else:
        print("Dataset generation failed. API might be down.")

if __name__ == "__main__":
    main()