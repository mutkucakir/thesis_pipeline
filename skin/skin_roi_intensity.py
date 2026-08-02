"""
Skin Tissue ROI Processing & Quantitative Biomarker Concentration Pipeline
-------------------------------------------------------------------------
This script processes optical Region of Interest (ROI) images from skin experiments 
to extract raw channel intensities, compute optical absorbance (Beer-Lambert Law), 
and convert values into absolute concentrations (uM) using skin-validated Power Law models.

Output:
  - Structured Excel workbook (.xlsx) containing parsed subject metadata, raw channel metrics,
    optical absorbance, and calibrated biomolecular concentrations in micromolar (uM).
"""

import os
import re
import cv2
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog
from natsort import natsorted

# =========================================================================
# --- 1. CONFIGURATION & CALIBRATION PARAMETERS (SKIN MODEL) ---
# =========================================================================

# Preprocessing: Apply 2D Spatial Gaussian Filter to reduce pixel shot noise
# MUST BE SET TO TRUE if calibration curves were derived using blurred ROI data
APPLY_GAUSSIAN_BLUR = True
BLUR_KERNEL = (5, 5)  # Matches experimental calibration protocol

# Skin experimental reference blank intensities (I_0) measured under standard conditions
BLANK_INTENSITIES = {
    'oksi': 254.936,
    'oksi2': 254.936,
    'deoksi_sodyumdithionite': 250.669,
    'nadh': 5.4889,
    'nadh2': 5.4889,
    'fad': 9.0809,
    'fad2': 9.0809
}

# Standardized parameter alias mapping
TYPE_MAPPING = {
    '577': 'oksi',
    '550': 'deoksi_sodyumdithionite',
    'ndh': 'nadh',
    'nadh2': 'nadh'
}


# =========================================================================
# --- 2. CALIBRATION MATHEMATICAL MODELS (POWER LAW FOR SKIN) ---
# =========================================================================

def calibrate_value(fluor_type, intensity, absorbance=None):
    """
    Converts raw mean intensity or optical absorbance into absolute concentration (x in uM)
    using skin-specific Power Law calibration equations:
        Power Law Formulation: y = a * x^b  =>  x = (y / a)^(1 / b)

    Parameters:
        fluor_type (str): Target analyte ('oksi', 'deoksi_sodyumdithionite', 'nadh', 'fad').
        intensity (float): Background-corrected fluorescence or raw reflectance intensity.
        absorbance (float, optional): Optical absorbance value derived via Beer-Lambert law.

    Returns:
        float: Estimated biomolecular concentration in micromolar (uM).
    """
    intensity = float(intensity)

    # ---------------------------------------------------------------------
    # A. Hemoglobin Species (Absorption Spectroscopy Calibration)
    # ---------------------------------------------------------------------
    if absorbance is not None:
        y_val = absorbance

        # 1. Oxy-hemoglobin (HbO2): POWER LAW MODEL
        # Formula: y = 0.1336 * x^0.3174  =>  x = (y / 0.1336)^(1 / 0.3174)
        if fluor_type.lower().startswith('oksi'):
            a = 0.1336
            b = 0.3174

            if y_val <= 0:
                return 0.0

            try:
                x_val = (y_val / a) ** (1.0 / b)
                return max(x_val, 0.0)
            except (ZeroDivisionError, OverflowError, ValueError):
                return 0.0

        # 2. Deoxy-hemoglobin (dHb - Sodium Dithionite Reduced): POWER LAW MODEL
        # Formula: y = 0.052738 * x^0.528243  =>  x = (y / 0.052738)^(1 / 0.528243)
        elif fluor_type == 'deoksi_sodyumdithionite':
            a = 0.052738
            b = 0.528243

            if y_val <= 0:
                return 0.0

            try:
                x_val = (y_val / a) ** (1.0 / b)
                return max(x_val, 0.0)
            except (ZeroDivisionError, OverflowError, ValueError):
                return 0.0

    # ---------------------------------------------------------------------
    # B. Fluorophores: NADH & FAD (Fluorescence Emission Calibration)
    # ---------------------------------------------------------------------
    else:
        # FAD Fluorophore: POWER LAW MODEL (y = 1.3126 * x^0.9683)
        if fluor_type.lower().startswith('fad'):
            a = 1.3126
            b = 0.9683
            y = intensity
            if y <= 0 or a <= 0 or b == 0:
                return 0.0
            x_val = (y / a) ** (1.0 / b)
            return max(x_val, 0.0)

        # NADH Fluorophore: POWER LAW MODEL (y = 0.9251 * x^1.0933)
        elif fluor_type.lower().startswith('nadh'):
            a = 0.9251
            b = 1.0933
            y = intensity
            if y <= 0 or a <= 0 or b == 0:
                return 0.0
            x_val = (y / a) ** (1.0 / b)
            return max(x_val, 0.0)

    return np.nan


# =========================================================================
# --- 3. FILENAME PARSING FUNCTION ---
# =========================================================================

def parse_filename(filename):
    """
    Parses ROI image filenames using Regular Expressions (RegEx) to extract experimental metadata:
    Group/Subject ID, Timepoint, Target Analyte, and ROI Index.
    """
    norm_filename = filename.lower().replace('-', '_').replace(',', '_')

    patterns = [
        r'(.+)_t(\d+)_((?:nadh|fad|oksi|deoksi)\d*)_roi(\d+)',
        r'(.+)_((?:nadh|fad|oksi|deoksi)\d*)_t(\d+)_roi(\d+)',
        r'(.+)_((?:nadh|fad|oksi|deoksi)\d*)_roi(\d+)',
        r'(.+)_t(\d+)_nadh_roi(\d+)',
        r'nadh_ir(\d+)_t(\d+)_roi(\d+)'
    ]

    for pattern in patterns:
        match = re.search(pattern, norm_filename)
        if match:
            groups = match.groups()

            if len(groups) == 4:
                if pattern == patterns[0]:
                    group_name, time_point, fluor_type_raw, roi_number = groups
                elif pattern == patterns[1]:
                    group_name, fluor_type_raw, time_point, roi_number = groups
            elif len(groups) == 3:
                if pattern == patterns[2]:
                    group_name, fluor_type_raw, roi_number = groups
                    time_point = '0'
                elif pattern == patterns[3]:
                    group_name, time_point, roi_number = groups
                    fluor_type_raw = 'nadh'
                elif pattern == patterns[4]:
                    group_number, time_point, roi_number = groups
                    group_name = f'ir{group_number}'
                    fluor_type_raw = 'nadh'
            else:
                continue

            time_point_std = f"T{time_point}"
            fluor_type_std = TYPE_MAPPING.get(fluor_type_raw, fluor_type_raw).lower()

            if 'deoksi' in fluor_type_std:
                fluor_type_std = 'deoksi'

            return {
                "group_name": group_name,
                "time_point": time_point_std,
                "fluor_type": fluor_type_std,
                "roi_number": roi_number
            }
    return None


# =========================================================================
# --- 4. GUI & DIRECTORY SELECTION ---
# =========================================================================

root = tk.Tk()
root.withdraw()  # Suppress default Tkinter main window

# Prompt user for input ROI folder
roi_folder = filedialog.askdirectory(title="Select Directory Containing ROI Images")
if not roi_folder:
    print("[INFO] No input directory selected. Exiting execution.")
    exit()

# Prompt user for output Excel file destination
output_excel = filedialog.asksaveasfilename(
    title="Save Consolidated Results As Excel",
    defaultextension=".xlsx",
    filetypes=[("Excel Files", "*.xlsx"), ("All Files", "*.*")]
)
if not output_excel:
    print("[INFO] No output file selected. Exiting execution.")
    exit()

results = []
print("\n--- Starting Skin Biomarker Extraction Pipeline ---\n")

# =========================================================================
# --- 5. BATCH PROCESSING LOOP ---
# =========================================================================

for roi_file in natsorted(os.listdir(roi_folder)):
    if not roi_file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
        continue

    parsed_data = parse_filename(roi_file)

    if not parsed_data:
        print(f"[WARNING] Filename structure not recognized: {roi_file}")
        continue

    group_name = parsed_data['group_name']
    time_point = parsed_data['time_point']
    fluor_type_standard = parsed_data['fluor_type']
    roi_number = parsed_data['roi_number']

    img_path = os.path.join(roi_folder, roi_file)
    img = cv2.imread(img_path)
    if img is None:
        continue

    # Preprocessing: Apply 2D Spatial Gaussian Filtering
    if APPLY_GAUSSIAN_BLUR:
        img = cv2.GaussianBlur(img, BLUR_KERNEL, 0)

    # Split channels (OpenCV BGR Format)
    b_channel, g_channel, r_channel = cv2.split(img)

    # Binary segmentation mask: Exclude background zero pixels (Green > 0)
    mask = g_channel > 0
    if np.sum(mask) == 0:
        continue

    # Signal Extraction
    calculated_intensity = 0.0
    mean_val = 0.0
    std_val = 0.0

    if fluor_type_standard.lower() in ['nadh', 'fad']:
        g_pixels = g_channel[mask]
        b_pixels = b_channel[mask]

        if fluor_type_standard.lower() == 'nadh':
            pixels = b_pixels
        else:  # FAD
            pixels = (g_pixels.astype(float) + b_pixels.astype(float)) / 2.0

        mean_val = np.mean(pixels)
        std_val = np.std(pixels)
        calculated_intensity = mean_val

    else:  # Oxy / Deoxy Hemoglobin
        roi_pixels = g_channel[mask]
        mean_val = np.mean(roi_pixels)
        std_val = np.std(roi_pixels)
        calculated_intensity = mean_val

    # ---------------------------------------------------------------------
    # Quantification & Absorbance/Concentration Calculations
    # ---------------------------------------------------------------------
    absorbance_val = np.nan
    calibrated_val = np.nan

    # Case A: Deoxy-hemoglobin (Sodium Dithionite Power Law Calibration)
    if fluor_type_standard == 'deoksi':
        blank_val_sod = BLANK_INTENSITIES.get('deoksi_sodyumdithionite', np.nan)
        if blank_val_sod > 0:
            # Optical Absorbance (Beer-Lambert): A = -log10(I / I_0)
            absorbance_val_sod = -np.log10(mean_val / blank_val_sod)
            calibrated_val_sod = calibrate_value('deoksi_sodyumdithionite', mean_val, absorbance_val_sod)
        else:
            absorbance_val_sod = np.nan
            calibrated_val_sod = np.nan

        results.append({
            "Group Identifier / Subject ID": group_name,
            "Time Point": time_point,
            "Analyte / Parameter": 'deoksi_sodyumdithionite',
            "ROI Name": f"ROI{roi_number}",
            "Mean Raw Intensity": mean_val,
            "Raw Intensity SD": std_val,
            "Optical Density / Absorbance": absorbance_val_sod,
            "Calibrated Concentration (uM)": calibrated_val_sod,
            "Blank Intensity": blank_val_sod
        })

    # Case B: Oxy-hemoglobin (Power Law Calibration)
    elif fluor_type_standard.lower().startswith('oksi'):
        blank_val = BLANK_INTENSITIES.get(fluor_type_standard, np.nan)
        if blank_val > 0:
            absorbance_val = -np.log10(mean_val / blank_val)
            calibrated_val = calibrate_value(fluor_type_standard, mean_val, absorbance_val)
        else:
            absorbance_val = np.nan
            calibrated_val = np.nan

        results.append({
            "Group Identifier / Subject ID": group_name,
            "Time Point": time_point,
            "Analyte / Parameter": fluor_type_standard,
            "ROI Name": f"ROI{roi_number}",
            "Mean Raw Intensity": mean_val,
            "Raw Intensity SD": std_val,
            "Optical Density / Absorbance": absorbance_val,
            "Calibrated Concentration (uM)": calibrated_val,
            "Blank Intensity": blank_val
        })

    # Case C: Fluorophores (NADH / FAD via background-subtracted intensity)
    else:
        blank_val = BLANK_INTENSITIES.get(fluor_type_standard, 0)
        normalized_intensity = max(calculated_intensity - blank_val, 0)
        calibrated_val = calibrate_value(fluor_type_standard, normalized_intensity)

        results.append({
            "Group Identifier / Subject ID": group_name,
            "Time Point": time_point,
            "Analyte / Parameter": fluor_type_standard,
            "ROI Name": f"ROI{roi_number}",
            "Mean Raw Intensity": mean_val,
            "Raw Intensity SD": std_val,
            "Optical Density / Absorbance": np.nan,
            "Calibrated Concentration (uM)": calibrated_val,
            "Blank Intensity": blank_val
        })

# =========================================================================
# --- 6. EXCEL EXPORT & DATASET SORTING ---
# =========================================================================

if not results:
    print("[WARNING] No valid ROI data were processed.")
else:
    df = pd.DataFrame(results)
    
    # Sort dataset logically: Subject ID -> Time Point -> Analyte -> ROI Name
    output_df = df.sort_values(
        by=['Group Identifier / Subject ID', 'Time Point', 'Analyte / Parameter', 'ROI Name']
    )
    
    output_df.to_excel(output_excel, index=False)
    print(f"\n Process Completed Successfully. Consolidated dataset saved to:\n{output_excel}")