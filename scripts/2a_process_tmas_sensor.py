import pandas as pd
from pathlib import Path

# --- CONFIGURATION ---
FIPS_TO_STATE = {
    1: 'Alabama', 2: 'Alaska', 4: 'Arizona', 5: 'Arkansas', 6: 'California',
    8: 'Colorado', 9: 'Connecticut', 10: 'Delaware', 11: 'District of Columbia',
    12: 'Florida', 13: 'Georgia', 15: 'Hawaii', 16: 'Idaho', 17: 'Illinois',
    18: 'Indiana', 19: 'Iowa', 20: 'Kansas', 21: 'Kentucky', 22: 'Louisiana',
    23: 'Maine', 24: 'Maryland', 25: 'Massachusetts', 26: 'Michigan', 27: 'Minnesota',
    28: 'Mississippi', 29: 'Missouri', 30: 'Montana', 31: 'Nebraska', 32: 'Nevada',
    33: 'New Hampshire', 34: 'New Jersey', 35: 'New Mexico', 36: 'New York',
    37: 'North Carolina', 38: 'North Dakota', 39: 'Ohio', 40: 'Oklahoma',
    41: 'Oregon', 42: 'Pennsylvania', 44: 'Rhode Island', 45: 'South Carolina',
    46: 'South Dakota', 47: 'Tennessee', 48: 'Texas', 49: 'Utah', 50: 'Vermont',
    51: 'Virginia', 53: 'Washington', 54: 'West Virginia', 55: 'Wisconsin', 56: 'Wyoming'
}

RAW_DATA_DIR = Path("data/raw/tmas_volume")
PROCESSED_DIR = Path("data/processed")
CHUNK_SIZE = 500_000  

def process_vol_chunk(chunk):
    """Dynamically parses both legacy Fixed-Width and modern Pipe-Delimited FHWA formats."""
    records = []
    raw_lines = chunk.iloc[:, 0].astype(str)
    
    for line in raw_lines:
        if len(line.strip()) < 50:
            continue
            
        try:
            # MODERN PIPE-DELIMITED FORMAT (2021+)
            if '|' in line:
                parts = line.split('|')
                if len(parts) < 34: 
                    continue
                    
                fips_code = int(parts[1].strip())
                yy = parts[6].strip()
                year = int(f"20{yy}") if len(yy) == 2 else int(yy) 
                month = int(parts[7].strip())
                day = int(parts[8].strip())
                
                hourly_counts = []
                for val in parts[10:34]:
                    clean_val = val.strip()
                    hourly_counts.append(int(clean_val) if clean_val.isdigit() else 0)

            # LEGACY FIXED-WIDTH FORMAT (2019-2020)
            else:
                if len(line) < 140:
                    continue
                    
                fips_code = int(line[1:3].strip())
                raw_year_block = line[11:15].strip()
                if len(raw_year_block) < 2: 
                    continue
                yy = raw_year_block[-2:]
                year = int(f"20{yy}")
                
                month = int(line[15:17].strip())
                day = int(line[17:19].strip())
                
                hourly_counts = []
                for i in range(24):
                    start_idx = 20 + (i * 5)
                    end_idx = start_idx + 5
                    val_str = line[start_idx:end_idx].strip()
                    hourly_counts.append(int(val_str) if val_str.isdigit() else 0)
                    
            records.append({
                'state_fips': fips_code,
                'year': year,
                'month': month,
                'day': day,
                'daily_traffic_volume': sum(hourly_counts)
            })
            
        except ValueError:
            continue
            
    return pd.DataFrame(records)

def process_tmas_files():
    print("Initializing FHWA .VOL Continuous Count Aggregation")
    
    if not RAW_DATA_DIR.exists():
        print(f"\n[ERROR] Raw directory not found: {RAW_DATA_DIR}")
        print("Please download the TMAS .VOL files and extract them into 'data/raw/tmas_volume/'.\n")
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        return
        
    vol_files = list(RAW_DATA_DIR.rglob("*.VOL")) + list(RAW_DATA_DIR.rglob("*.vol"))
    
    if not vol_files:
        print(f"\n[ERROR] No .VOL files found inside {RAW_DATA_DIR}.")
        print("Place your extracted TMAS monthly data in this folder and rerun.\n")
        return

    aggregated_chunks = []

    for file_path in vol_files:
        print(f"Processing Volume File: {file_path.name}")
        
        try:
            chunk_iterator = pd.read_csv(
                file_path, chunksize=CHUNK_SIZE, header=None, 
                sep="\t", lineterminator="\n", on_bad_lines='skip'
            )
            
            for chunk in chunk_iterator:
                parsed_df = process_vol_chunk(chunk)
                
                if not parsed_df.empty:
                    parsed_df['date'] = pd.to_datetime(
                        parsed_df['year'].astype(str) + '-' + 
                        parsed_df['month'].astype(str).str.zfill(2) + '-' + 
                        parsed_df['day'].astype(str).str.zfill(2), 
                        errors='coerce',
                        format='%Y-%m-%d'
                    )
                    
                    parsed_df['state'] = parsed_df['state_fips'].map(FIPS_TO_STATE)
                    parsed_df = parsed_df.dropna(subset=['date', 'state'])
                    
                    daily_summary = parsed_df.groupby(['date', 'state'])['daily_traffic_volume'].sum().reset_index()
                    aggregated_chunks.append(daily_summary)

        except Exception as e:
            print(f"Error processing {file_path.name}: {e}")
            
    if not aggregated_chunks:
        print("\nERROR: No valid TMAS data could be extracted.")
        return
        
    print("\nMerging chunk aggregations into master timeline...")
    final_df = pd.concat(aggregated_chunks, ignore_index=True)
    master_timeline = final_df.groupby(['date', 'state'])['daily_traffic_volume'].sum().reset_index()
    master_timeline = master_timeline.sort_values(by=['state', 'date'])
    
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "tmas_daily_weights.csv"
    master_timeline.to_csv(out_path, index=False)
    
    print("\nSUCCESS: TMAS Continuous Count extraction complete.")
    print(f"Master Daily Weights created with {len(master_timeline):,} records.")
    print(f"Saved directly to: {out_path}")

if __name__ == "__main__":
    process_tmas_files()