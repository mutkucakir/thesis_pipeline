"""
Spectrophotometric Absorbance Map Generation & Calibration Pipeline (577 nm)
-----------------------------------------------------------------------------
This script processes optical imaging datasets against a reference blank buffer 
image to compute 2D spatial log-absorbance maps based on the Beer-Lambert law:
  
                     A(x, y) = -log10( (I_sample(x, y) + eps) / (I_blank(x, y) + eps) )

Methodological Highlights:
  1. Green Channel Isolation (577 nm): Corresponding to the specific absorption peak 
     of Oxy-hemoglobin (HbO2) within the visible spectrum.
  2. Spatial Gaussian Filtering: Applied to both sample and blank images to suppress 
     high-frequency shot noise prior to logarithmic transformation.
  3. Quantitative Data Export: Aggregates mean optical absorbance across varying 
     biomolecular concentrations into a structured Excel workbook (.xlsx) for calibration curve fitting.
"""

import os
import cv2
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog

# Suppress default Tkinter main window
root = tk.Tk()
root.withdraw()

# =========================================================================
# --- 1. DIRECTORY & REFERENCE FILE SELECTION ---
# =========================================================================

# Select folder containing raw sample images at different concentrations
directory = filedialog.askdirectory(title="Select Sample Image Directory")
if not directory:
    print("[INFO] No directory selected. Exiting execution.")
    exit()

# Select reference blank (buffer/vehicle) image file for baseline intensity (I_0)
blank_buffer_path = filedialog.askopenfilename(
    title="Select Reference Blank (Buffer) Image",
    filetypes=[("Image Files", "*.jpg;*.png;*.tif;*.jpeg;*.bmp;*.tiff")]
)
if not blank_buffer_path:
    print("[INFO] No reference blank image selected. Exiting execution.")
    exit()

# =========================================================================
# --- 2. CONFIGURATION & PREPROCESSING PARAMETERS ---
# =========================================================================

# 2D Gaussian Kernel Dimensions for spatial smoothing
# Reduces camera pixel noise and stabilizes pixel ratio calculations (Must be odd integers)
BLUR_KERNEL = (5, 5)

# Small numerical offset to prevent zero-division or log(0) undefined errors
EPSILON = 1e-6

# Load reference blank image
blank_buffer = cv2.imread(blank_buffer_path)
if blank_buffer is None:
    raise FileNotFoundError(f"Failed to load reference blank image from: {blank_buffer_path}")

# Filter target sample images, excluding the reference blank file itself
image_files = [
    os.path.join(directory, f) for f in os.listdir(directory)
    if f.lower().endswith(('.jpg', '.png', '.tif', '.jpeg', '.bmp', '.tiff'))
    and os.path.abspath(os.path.join(directory, f)) != os.path.abspath(blank_buffer_path)
]

# Destination directory for spatial log-absorbance visual maps
output_dir = os.path.join(directory, "log_absorbance")
os.makedirs(output_dir, exist_ok=True)

results = []
print("\n--- Starting Absorbance Extraction & Processing Loop ---\n")

# =========================================================================
# --- 3. BATCH ABSORBANCE PROCESSING LOOP ---
# =========================================================================

for file in image_files:
    image = cv2.imread(file)
    if image is None:
        continue

    # Spatial alignment: Resize reference blank to match sample dimensions if resolution differs
    if blank_buffer.shape[:2] != image.shape[:2]:
        blank = cv2.resize(blank_buffer, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
    else:
        blank = blank_buffer.copy()

    # ---------------------------------------------------------------------
    # A. Preprocessing: Gaussian Spatial Filtering
    # ---------------------------------------------------------------------
    # Smooth both sample and blank images to eliminate high-frequency spatial noise
    image = cv2.GaussianBlur(image, BLUR_KERNEL, 0)
    blank = cv2.GaussianBlur(blank, BLUR_KERNEL, 0)

    # ---------------------------------------------------------------------
    # B. Spectral Channel Isolation: Green Channel (577 nm Peak)
    # ---------------------------------------------------------------------
    # OpenCV loads images in BGR format -> Index 1 corresponds to Green channel
    blank_green = blank[:, :, 1].astype(np.float32)
    sample_green = image[:, :, 1].astype(np.float32)

    # Pixel-wise Optical Absorbance calculation via Beer-Lambert Law
    ratio_green = (sample_green + EPSILON) / (blank_green + EPSILON)
    log_absorbance_green = -np.log10(ratio_green)
    mean_log_absorbance_green = np.mean(log_absorbance_green)

    # ---------------------------------------------------------------------
    # C. Broad Spectrum Analysis: Grayscale Intensity
    # ---------------------------------------------------------------------
    blank_gray = cv2.cvtColor(blank, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sample_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)

    ratio_gray = (sample_gray + EPSILON) / (blank_gray + EPSILON)
    log_absorbance_gray = -np.log10(ratio_gray)
    mean_log_absorbance_gray = np.mean(log_absorbance_gray)

    # ---------------------------------------------------------------------
    # D. Metadata Parsing & Data Logging
    # ---------------------------------------------------------------------
    base_name = os.path.splitext(os.path.basename(file))[0]

    # Parse numerical concentration from filename (assumes filename indicates numeric concentration)
    try:
        concentration = float(base_name)
    except ValueError:
        concentration = np.nan

    results.append({
        "Concentration (uM)": concentration,
        "Mean Absorbance (Green Channel - 577nm)": mean_log_absorbance_green,
        "Mean Absorbance (Grayscale)": mean_log_absorbance_gray,
        "Sample Intensity (Green Channel)": np.mean(sample_green),
        "Blank Intensity (Green Channel)": np.mean(blank_green),
        "Sample Intensity (Grayscale)": np.mean(sample_gray),
        "Blank Intensity (Grayscale)": np.mean(blank_gray)
    })

    # ---------------------------------------------------------------------
    # E. Spatial Absorbance Visualization Map Generation
    # ---------------------------------------------------------------------
    # Normalize log-absorbance maps to 8-bit dynamic range [0, 255] for visual inspection
    absorbance_green_img = np.clip(
        log_absorbance_green * 255.0 / (log_absorbance_green.max() + EPSILON), 0, 255
    ).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, f"{base_name}_green_log_absorbance.jpg"), absorbance_green_img)

    absorbance_gray_img = np.clip(
        log_absorbance_gray * 255.0 / (log_absorbance_gray.max() + EPSILON), 0, 255
    ).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, f"{base_name}_gray_log_absorbance.jpg"), absorbance_gray_img)

# =========================================================================
# --- 4. DATASET SORTING & EXCEL EXPORT ---
# =========================================================================

if not results:
    print("[WARNING] No valid sample images were processed.")
else:
    # Compile results and sort dataset by concentration in descending order
    df = pd.DataFrame(results).sort_values("Concentration (uM)", ascending=False)

    output_excel = os.path.join(directory, "abs_conversion.xlsx")
    df.to_excel(output_excel, index=False)
    print(f"\n Processing Completed Successfully. Consolidated calibration data saved to:\n{output_excel}")