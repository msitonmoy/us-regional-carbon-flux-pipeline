import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.stats import pearsonr

def generate_validation_plots():
    print("Initializing Visual Validation Suite")
    os.makedirs("validation_plots", exist_ok=True)

    # 1. Load Datasets
    try:
        df_yours = pd.read_csv("data/validation/master_carbon_emission_dataset_2019_2021.csv") 
        df_cm = pd.read_csv("data/validation/carbon_monitor_dataset_2019_2021.csv")
    except FileNotFoundError as e:
        print(f"Error loading files: {e}")
        return

    # 2. Preprocess Carbon Monitor Baseline
    sector_map = {
        'Power': 'power_mt',
        'Ground Transport': 'transport_mt',
        'Industry': 'industry_mt',
        'Residential': 'residential_mt',
        'Domestic Aviation': 'aviation_mt'
    }
    
    df_cm = df_cm[df_cm['sector'].isin(sector_map.keys())].copy()
    df_cm['sector'] = df_cm['sector'].map(sector_map)
    df_cm['value'] = df_cm['value'] * 1_000_000
    
    df_cm['date'] = pd.to_datetime(df_cm['date'], format='%d/%m/%Y')
    df_yours['date'] = pd.to_datetime(df_yours['date'])

    df_cm_wide = df_cm.pivot_table(
        index=['date', 'state'], 
        columns='sector', 
        values='value', 
        aggfunc='sum'
    ).reset_index()

    # 3. State-Level Merge
    state_df = pd.merge(
        df_yours, 
        df_cm_wide, 
        on=['date', 'state'], 
        how='inner', 
        suffixes=('_yours', '_cm')
    )

    # 4. National Aggregation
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

    # 5. Plotting Loop
    plt.style.use('seaborn-v0_8-whitegrid')
    sectors = ['power', 'transport', 'industry', 'residential', 'aviation']

    for sector in sectors:
        col_yours = f"{sector}_mt_yours"
        col_cm = f"{sector}_mt_cm"
        col_raw = f"{sector}_mt"

        # --- Calculate State/Node Correlation ---
        mask_s = (state_df[col_cm] > 0) & (state_df[col_yours] > 0)
        r_state, _ = pearsonr(state_df[mask_s][col_yours], state_df[mask_s][col_cm])

        # --- Calculate National Daily Correlation ---
        mask_n = (national_df[f"{col_raw}_cm"] > 0) & (national_df[f"{col_raw}_yours"] > 0)
        df_nat_clean = national_df[mask_n]
        r_national, _ = pearsonr(df_nat_clean[f"{col_raw}_yours"], df_nat_clean[f"{col_raw}_cm"])

        print(f"  -> Generated {sector.upper()} plot | National r: {r_national:.4f} | State Node r: {r_state:.4f}")

        # Start Figure
        fig, ax1 = plt.subplots(figsize=(14, 7))

        # AXIS 1 (Left) - YOUR DATA
        ax1.plot(df_nat_clean['date'], df_nat_clean[f"{col_raw}_yours"], label='Your Dataset (Bottom-Up API)', color='#1f77b4', linewidth=1.8)
        ax1.set_ylabel('Metric Tons CO2 (Your Dataset)', color='#1f77b4', fontsize=12)
        ax1.tick_params(axis='y', labelcolor='#1f77b4')

        # AXIS 2 (Right) - CARBON MONITOR
        ax2 = ax1.twinx()
        ax2.plot(df_nat_clean['date'], df_nat_clean[f"{col_raw}_cm"], label='Carbon Monitor (Top-Down Estimate)', color='#ff7f0e', linestyle='--', linewidth=1.5)
        ax2.set_ylabel('Metric Tons CO2 (Carbon Monitor)', color='#ff7f0e', fontsize=12)
        ax2.tick_params(axis='y', labelcolor='#ff7f0e')

        # Title displaying both metrics clearly
        plt.title(
            f'Temporal Validation: {sector.upper()} Sector (2019-2021)\n'
            f'National Time-Series Pearson (r) = {r_national:.4f}  |  State-Level Node Pearson (r) = {r_state:.4f}', 
            fontsize=13, fontweight='bold'
        )
        
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax1.get_xticklabels(), rotation=30, ha='right')

        # Legend & Save
        fig.legend(loc='upper center', bbox_to_anchor=(0.5, 0.05), ncol=2, fontsize=11)
        fig.tight_layout()
        plt.subplots_adjust(bottom=0.15)

        os.makedirs("results/validation_plots", exist_ok=True)
        plt.savefig(f"results/validation_plots/{sector}_validation.png", dpi=300)
        plt.close(fig)

    print(f"\nAnalysis complete. All plots saved in validation_plots.")

if __name__ == "__main__":
    generate_validation_plots()