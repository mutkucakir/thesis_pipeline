"""
Optical Biomarker Data Restructuring & Excel Pivot Table Generation Pipeline
----------------------------------------------------------------------------
This script converts raw long-format optical imaging ROI outputs into structured, 
wide-format Excel sheets segregated by individual Region of Interest (ROI).

Workflow & Standardizations:
  1. Column Renaming & Standardization: Standardizes raw optical parameter headers 
     (e.g., Raw Intensity, Calibrated Concentration, Optical Density) and timepoints.
  2. Analyte Filtering: Isolates valid metabolic and chromophore biomarkers (NADH, FAD, HbO2, dHb).
  3. Pivot Transformation (Long-to-Wide): Reshapes multi-ROI datasets to pair subjects 
     with longitudinal timepoint measurements (T0, T1, T2) across both raw intensity 
     and calibrated concentration (uM) metrics.
  4. Multi-Sheet Export: Generates a multi-tab workbook (.xlsx) where each tab 
     corresponds to an individual ROI sheet structured for downstream statistical software (e.g., SPSS, Prism).
"""

import os
import re
import numpy as np
import pandas as pd

# =========================================================================
# --- CONFIGURATION & PLACEHOLDER DIRECTORIES ---
# =========================================================================

# Set local filepath to raw optical calibration output file
file_path = r"path/to/your/calibration_data.xlsx"
output_file_path = "Structured_Optical_Biomarker_Dataset.xlsx"

try:
    # Read raw Excel sheet and standardize core column headers
    df_raw = pd.read_excel(file_path, sheet_name='Sheet1')
    
    df_raw.rename(columns={
        'Grup Adı, Hayvan No': 'Group_Subject_ID',
        'Zaman Noktası': 'Timepoint',
        'Parametre': 'Analyte_Type',
        'ROI Adı': 'ROI_Name',
        'Ham Yoğunluk (ortalama)': 'Raw_Intensity_Mean',
        'Kalibre Edilmiş Değer (μM)': 'Calibrated_Concentration_uM',
        'Ham Yoğunluk (std)': 'Raw_Intensity_SD',
        'Log Absorbans': 'Log_Absorbance',
        'Blank Yoğunluğu': 'Blank_Intensity'
    }, inplace=True)

    # Standardize string capitalization
    df_raw['Analyte_Type'] = df_raw['Analyte_Type'].str.lower()
    df_raw['Timepoint'] = df_raw['Timepoint'].str.upper()

    # Filter target optical analytes (NADH, FAD, Oxy-hemoglobin, Deoxy-hemoglobin)
    valid_params = df_raw['Analyte_Type'].str.contains('nadh|fad|oksi|deoksi', regex=True, na=False)
    df_filtered = df_raw[valid_params].copy()

    # Extract unique experiment metadata parameters
    unique_animals = df_filtered['Group_Subject_ID'].unique()
    unique_rois = df_filtered['ROI_Name'].unique()
    unique_time_points = df_filtered['Timepoint'].unique()

    # Initialize multi-tab Excel Writer engine
    with pd.ExcelWriter(output_file_path, engine='xlsxwriter') as writer:
        
        # Iterate and restructure dataset per discrete ROI
        for roi in unique_rois:
            df_roi_specific = df_filtered[df_filtered['ROI_Name'] == roi].copy()

            # Reshape long-format data into wide-format pivot table
            df_wide = df_roi_specific.pivot_table(
                index=['Group_Subject_ID'],
                columns=['Analyte_Type', 'Timepoint'],
                values=['Raw_Intensity_Mean', 'Calibrated_Concentration_uM'],
                dropna=False
            )

            # Flatten multi-level pivot column headers into single-string identifiers
            df_wide.columns = [' - '.join(col).strip() for col in df_wide.columns]
            df_wide.reset_index(inplace=True)

            # Construct subject skeleton DataFrame and merge pivoted data
            output_df = pd.merge(
                pd.DataFrame(unique_animals, columns=['Group_Subject_ID']), 
                df_wide,
                on='Group_Subject_ID', 
                how='left'
            )

            # Split combined Subject string into discrete 'Group ID' and 'Subject No'
            output_df[['Group Identifier', 'Subject No']] = output_df['Group_Subject_ID'].str.rsplit('_', n=1, expand=True)
            output_df.drop(columns=['Group_Subject_ID'], inplace=True)

            # Rename columns to publication-ready English headers
            renamed_cols = {}
            for col in output_df.columns:
                if ' - ' in col:
                    parts = col.split(' - ')
                    param_type = parts[0]
                    param_key = parts[1]
                    time_point = parts[2]
                    
                    if 'Calibrated_Concentration_uM' in param_type:
                        new_name = f'Calibrated {param_key.upper()} (uM) - {time_point}'
                    else:
                        new_name = f'Raw Intensity {param_key.upper()} - {time_point}'
                    renamed_cols[col] = new_name
            
            output_df.rename(columns=renamed_cols, inplace=True)

            # Re-order final output columns logically
            final_cols_order = ['Subject No', 'Group Identifier']
            unique_roi_params = df_roi_specific['Analyte_Type'].unique()

            # Populate ordered column list: Calibrated concentrations first, followed by Raw Intensities
            for val_type_prefix in ['Calibrated', 'Raw Intensity']:
                for param in unique_roi_params:
                    for time in unique_time_points:
                        if val_type_prefix == 'Calibrated':
                            col_name = f'{val_type_prefix} {param.upper()} (uM) - {time}'
                        else:
                            col_name = f'{val_type_prefix} {param.upper()} - {time}'
                            
                        if col_name in output_df.columns:
                            final_cols_order.append(col_name)

            # Write finalized ROI wide-table to dedicated worksheet tab
            output_df[final_cols_order].to_excel(writer, sheet_name=str(roi), index=False)
            print(f"[SUCCESS] Wide-table for '{roi}' compiled into worksheet tab '{roi}'.")

    print(f"\n Restructuring Complete. Consolidated dataset saved to: '{output_file_path}'")

except FileNotFoundError:
    print(f"[ERROR] Target file path not found: '{file_path}'. Verify local directory structure.")
except Exception as e:
    print(f"[ERROR] An unexpected execution error occurred: {e}")