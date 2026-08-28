"""
Optical Imaging ROI Processing & Quantitative Concentration Analysis Pipeline
-----------------------------------------------------------------------------
This script processes optical Region of Interest (ROI) images to extract raw channel 
intensities, computes optical absorbance/density using reference blank values, and 
applies fluorophore- and chromophore-specific calibration equations (Power Law Models)
to quantify absolute concentrations (in uM) for:
  - Oxy-hemoglobin (HbO2) [Power Law model: I_HbO2 = 0.1156 * C^0.3379, R^2=0.9981]
  - Deoxy-hemoglobin (dHb - SDT) [Power Law model: I_dHb(SDT) = 0.0531 * C^0.5270, R^2=0.9886]
  - Deoxy-hemoglobin (dHb - N2) [Power Law model: I_dHb(N2) = 0.1567 * C^0.2830, R^2=0.9429]
  - NADH & FAD coenzymes [Power Law models via net fluorescence intensity]

Output:
  - Structured Excel workbook (.xlsx) containing parsed metadata, raw intensity metrics,
    computed absorbance, and calibrated concentrations sorted by Subject, Timepoint, Parameter, and ROI.
"""

import os
import cv2
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog
from natsort import natsorted
import re

# =========================================================================
# --- 1. CONFIGURATION & CALIBRATION PARAMETERS ---
# =========================================================================

# Enable 2D Gaussian Spatial Filtering to reduce high-frequency shot noise prior to intensity extraction.
# MUST BE SET TO TRUE if calibration curves were generated using Gaussian-smoothed ROI data.
APPLY_GAUSSIAN_BLUR = True
BLUR_KERNEL = (5, 5)  # Kernel dimensions matching experimental calibration protocol

# Baseline optical reference (blank) intensities (I_0) measured under standardized setup
BLANK_INTENSITIES = {
    'oksi': 239.423,
    'oksi2': 239.423,
    'deoksi_n2': 164.306,
    'deoksi_sodyumdithionite': 250.669,
    'nadh': 5.4889,
    'nadh2': 5.4889,
    'fad': 9.0809,
    'fad2': 9.0809
}

# Standardized parameter alias mapping to handle legacy filename variations
TYPE_MAPPING = {
    '577': 'oksi',
    '550': 'deoksi_sodyumdithionite',
    'ndh': 'nadh',
    'nasdh': 'nadh'
}


# =========================================================================
# --- 2. CALIBRATION MATHEMATICAL MODELS ---
# =========================================================================

def calibrate_value(fluor_type, intensity, absorbance=None):
    """
    Converts raw mean intensity or optical absorbance into absolute concentration (C in uM)
    using empirically derived Power Law calibration models:
        y = a * C^b  =>  C = (y / a)^(1 / b)

    Parameters:
        fluor_type (str): Target biomolecule identifier ('oksi', 'deoksi_n2', 'deoksi_sodyumdithionite', 'nadh', 'fad').
        intensity (float): Background-corrected fluorescence intensity or raw reflectance mean.
        absorbance (float, optional): Optical absorbance value derived from Beer-Lambert law.

    Returns:
        float: Estimated biomolecular concentration in micromolar (uM).
    """
    intensity = float(intensity)

    # ---------------------------------------------------------------------
    # A. Hemoglobin Species (Absorption Spectroscopy Calibration - Power Law)
    # ---------------------------------------------------------------------
    if absorbance is not None:
        y_val = absorbance

        # 1. Oxy-hemoglobin (HbO2): POWER LAW MODEL (Equation 6)
        # Formula: y = 0.1156 * C^0.3379  =>  C = (y / 0.1156)^(1 / 0.3379)
        if fluor_type.lower().startswith('oksi'):
            a = 0.1156
            b = 0.3379

            if y_val <= 0:
                return 0.0

            try:
                x_val = (y_val / a) ** (1.0 / b)
                return max(x_val, 0.0)
            except (ZeroDivisionError, OverflowError, ValueError):
                return 0.0

        # 2. Deoxy-hemoglobin (dHb - Nitrogen Anoxia Standard): POWER LAW MODEL (Equation 8)
        # Formula: y = 0.1567 * C^0.2830  =>  C = (y / 0.1567)^(1 / 0.2830)
        elif fluor_type == 'deoksi_n2':
            a = 0.1567
            b = 0.2830

            if y_val <= 0:
                return 0.0

            try:
                x_val = (y_val / a) ** (1.0 / b)
                return max(x_val, 0.0)
            except (ZeroDivisionError, OverflowError, ValueError):
                return 0.0

        # 3. Deoxy-hemoglobin (dHb - Sodium Dithionite Standard): POWER LAW MODEL (Equation 7)
        # Formula: y = 0.0531 * C^0.5270  =>  C = (y / 0.0531)^(1 / 0.5270)
        elif fluor_type == 'deoksi_sodyumdithionite':
            a = 0.0531
            b = 0.5270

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
        # FAD Fluorophore: POWER LAW MODEL
        # Formula: y = 1.3126 * C^0.9683
        if fluor_type.lower().startswith('fad'):
            a = 1.3126
            b = 0.9683
            y = intensity
            if y <= 0 or a <= 0 or b == 0:
                return 0.0
            x_val = (y / a) ** (1.0 / b)
            return max(x_val, 0.0)

        # NADH Fluorophore: POWER LAW MODEL
        # Formula: y = 0.9251 * C^1.0933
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
# --- 3. FILENAME PARSING & METADATA EXTRACTION ---
# =========================================================================

def parse_filename(filename):
    """
    Parses ROI image filenames using Regular Expressions (RegEx) to extract experimental metadata:
    Subject/Group ID, Timepoint, Target Biomolecule, and ROI Index.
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
root.withdraw()  # Suppress default Tkinter GUI window

# Prompt user to select input folder containing ROI image files
roi_folder = filedialog.askdirectory(title="Select Directory Containing ROI Images")
if not roi_folder:
    print("[INFO] No input directory selected. Exiting execution.")
    exit()

# Prompt user to set output destination for the compiled Excel analysis workbook
output_excel = filedialog.asksaveasfilename(
    title="Save Consolidated Results As Excel",
    defaultextension=".xlsx",
    filetypes=[("Excel Files", "*.xlsx"), ("All Files", "*.*")]
)
if not output_excel:
    print("[INFO] No output file selected. Exiting execution.")
    exit()

results = []
print("\n--- Starting Batch Processing Pipeline ---\n")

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

    # Preprocessing: Apply 2D Spatial Gaussian Blur to remove pixel-level noise
    if APPLY_GAUSSIAN_BLUR:
        img = cv2.GaussianBlur(img, BLUR_KERNEL, 0)

    # Decompose image into discrete BGR color channels (OpenCV standard)
    b_channel, g_channel, r_channel = cv2.split(img)

    # Binary segmentation mask: Exclude zero-intensity background pixels (g_channel > 0)
    mask = g_channel > 0
    if np.sum(mask) == 0:
        continue

    # Signal Extraction based on target molecule spectral characteristics
    calculated_intensity = 0.0
    mean_val = 0.0
    std_val = 0.0

    if fluor_type_standard.lower() in ['nadh', 'fad']:
        g_pixels = g_channel[mask]
        b_pixels = b_channel[mask]

        if fluor_type_standard.lower() == 'nadh':
            # NADH emission isolated from Blue channel
            pixels = b_pixels
        else:
            # FAD emission isolated from Green and Blue channel average
            pixels = (g_pixels.astype(float) + b_pixels.astype(float)) / 2.0

        mean_val = np.mean(pixels)
        std_val = np.std(pixels)
        calculated_intensity = mean_val

    else:
        # Hemoglobin species (Oxy/Deoxy) extracted from Green channel reflectance
        roi_pixels = g_channel[mask]
        mean_val = np.mean(roi_pixels)
        std_val = np.std(roi_pixels)
        calculated_intensity = mean_val

    # ---------------------------------------------------------------------
    # Quantification & Absorbance/Concentration Calculations
    # ---------------------------------------------------------------------
    absorbance_val = np.nan
    calibrated_val = np.nan

    # Case A: Deoxy-hemoglobin (Evaluated against both N2 and SDT Power Law standards)
    if fluor_type_standard == 'deoksi':

        # 1. Deoxy-hemoglobin under Nitrogen (N2) Calibration
        blank_val_n2 = BLANK_INTENSITIES.get('deoksi_n2', np.nan)
        if blank_val_n2 > 0:
            absorbance_val_n2 = -np.log10(mean_val / blank_val_n2)
            calibrated_val_n2 = calibrate_value('deoksi_n2', mean_val, absorbance_val_n2)
        else:
            absorbance_val_n2 = np.nan
            calibrated_val_n2 = np.nan

        results.append({
            "Group Identifier / Subject ID": group_name,
            "Time Point": time_point,
            "Analyte / Parameter": 'deoksi_n2',
            "ROI Name": f"ROI{roi_number}",
            "Mean Raw Intensity": mean_val,
            "Raw Intensity SD": std_val,
            "Optical Density / Absorbance": absorbance_val_n2,
            "Calibrated Concentration (uM)": calibrated_val_n2,
            "Blank Intensity": blank_val_n2
        })

        # 2. Deoxy-hemoglobin under Sodium Dithionite (SDT) Calibration
        blank_val_sod = BLANK_INTENSITIES.get('deoksi_sodyumdithionite', np.nan)
        if blank_val_sod > 0:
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

    # Case B: Oxy-hemoglobin (Power Law model via optical absorbance)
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

    # Case C: Metabolic Fluorophores (NADH / FAD via background-subtracted intensity)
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
# --- 6. EXCEL EXPORT & DATA SORTING ---
# =========================================================================

if not results:
    print("[WARNING] No valid ROI data were processed.")
else:
    df = pd.DataFrame(results)
    
    # Sort dataset logically: Subject ID -> Time Point -> Analyte -> ROI Index
    output_df = df.sort_values(
        by=['Group Identifier / Subject ID', 'Time Point', 'Analyte / Parameter', 'ROI Name']
    )
    
    output_df.to_excel(output_excel, index=False)
    print(f"\n Process Completed Successfully. Consolidated dataset saved to:\n{output_excel}")