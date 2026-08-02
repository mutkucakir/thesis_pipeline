"""
================================================================================
Thermal Image Pseudocolor to Temperature Matrix (.npy) Converter
================================================================================
Description:
This script extracts numerical temperature data from pseudocolored
thermal images. It dynamically crops the colorbar from the reference
image, interpolates a 256-level RGB-to-Temperature lookup table (LUT),
and maps the RGB pixels of the biological ROI to absolute temperature
matrices (.npy format) using Euclidean distance in 3D color space.

================================================================================
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================================
# 1. CONFIGURATION & PATHS
# ==============================================================================
BASE_DIR = r"C:\Users\user\Desktop\thermal_base_dir"
EXCEL_PATH = os.path.join(BASE_DIR, "thermal_t_min_t_max_list_template.xlsx")
THERMAL_IMG_DIR = os.path.join(BASE_DIR, "thermal_img")
ROI_DIR = os.path.join(BASE_DIR, "roi30")
OUTPUT_DIR = os.path.join(BASE_DIR, "thermalroi30")

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Fixed coordinates for the reference colorbar in the 240x320 thermal image
COLORBAR_COORDS = (58, 252, 225, 234)  # (y1, y2, x1, x2)


# ==============================================================================
# 2. COLORBAR EXTRACTION & LUT MAPPING FUNCTIONS
# ==============================================================================
def extract_colorbar(img: np.ndarray, full_img_path: str) -> np.ndarray:
    """
    Crops the colorbar from the full thermal image using predefined coordinates.
    """
    y1, y2, x1, x2 = COLORBAR_COORDS
    h, w, _ = img.shape

    # Safety boundary checks
    y1, y2 = max(0, y1), min(h, y2)
    x1, x2 = max(0, x1), min(w, x2)

    cropped_colorbar = img[y1:y2, x1:x2]

    if cropped_colorbar.size == 0:
        print(f"[ERROR] Cropped colorbar is empty for {full_img_path}. Check coordinates.")
        return np.array([])

    # Save the cropped colorbar for verification
    base_name = os.path.splitext(os.path.basename(full_img_path))[0]
    output_path = os.path.join(OUTPUT_DIR, f"{base_name}_colorbar_crop.png")
    cv2.imwrite(output_path, cropped_colorbar)

    return cropped_colorbar


def build_colormap(colorbar_img: np.ndarray, t_min: float, t_max: float) -> tuple:
    """
    Creates a Lookup Table (LUT) mapping 256 RGB colors to temperature values.
    """
    if colorbar_img.size == 0:
        return None, None

    # Resize the colorbar to exactly 256 height pixels to create a 1D palette
    bar = cv2.resize(colorbar_img, (1, 256), interpolation=cv2.INTER_LINEAR)
    colors = bar[:, 0, :]  # Shape: (256, 3)

    # Note: T_max is at index 0 (top of colorbar), T_min is at index 255 (bottom)
    temps = np.linspace(t_max, t_min, 256)

    return colors, temps


def match_temp(roi_img: np.ndarray, colors: np.ndarray, temps: np.ndarray) -> tuple:
    """
    Maps each ROI pixel to the closest temperature value by calculating
    the Euclidean distance in the 3D RGB color space against the LUT.
    """
    if colors is None or temps is None:
        return None, None

    # Exclude pure black background pixels (sum of BGR == 0)
    valid_pixels_mask = np.sum(roi_img, axis=2) > 0
    valid_pixels = roi_img[valid_pixels_mask]

    if valid_pixels.size == 0:
        return np.array([]), valid_pixels_mask

    valid_pixels_reshaped = valid_pixels.reshape(-1, 3).astype(float)
    colors_float = colors.astype(float)

    # Calculate Euclidean distance between each valid ROI pixel and all 256 palette colors
    dists_full = np.linalg.norm(valid_pixels_reshaped[:, None, :] - colors_float[None, :, :], axis=2)

    # Find the index of the minimum distance (closest color)
    nearest_idx_full = np.argmin(dists_full, axis=1)

    # Map index to temperature
    temp_vals = temps[nearest_idx_full]

    # Reconstruct the 2D temperature matrix (NaN for background)
    temp_map = np.full(roi_img.shape[:2], np.nan)
    temp_map[valid_pixels_mask] = temp_vals

    return temp_map, valid_pixels_mask


# ==============================================================================
# 3. DATA PREPARATION
# ==============================================================================
print("--- Loading Temperature Range Metadata ---")
try:
    temp_df = pd.read_excel(EXCEL_PATH)
    # Dictionary mapping: roi_name -> (Reference Image Name, T_min, T_max)
    temp_dict = {
        str(row["roiname"]).lower(): (str(row["Imagename"]), row["T_min"], row["T_max"])
        for _, row in temp_df.iterrows()
    }
except Exception as e:
    print(f"[FATAL ERROR] Could not read Excel file: {e}")
    exit()

summary_rows = []

# ==============================================================================
# 4. MAIN PROCESSING PIPELINE
# ==============================================================================
print("\n--- Starting ROI Processing Pipeline ---")

for roi_file in os.listdir(ROI_DIR):
    if not roi_file.lower().endswith((".bmp", ".png", ".jpg")):
        continue

    roi_file_key = roi_file.lower()
    if roi_file_key not in temp_dict:
        print(f"[WARN] No T_min/T_max entry for ROI {roi_file}, skipping...")
        continue

    base_name, t_min, t_max = temp_dict[roi_file_key]

    # --- Step 4.1: Load Reference Thermal Image ---
    full_img_path = os.path.join(THERMAL_IMG_DIR, base_name)
    full_img = cv2.imread(full_img_path)
    if full_img is None:
        print(f"[ERROR] Could not load reference image: {full_img_path}")
        continue

    # --- Step 4.2: Extract Colorbar and Build LUT ---
    colorbar_img = extract_colorbar(full_img, full_img_path)
    colors, temps = build_colormap(colorbar_img, t_min, t_max)
    if colors is None:
        print(f"[ERROR] Invalid colorbar extraction for {full_img_path}")
        continue

    # --- Step 4.3: Load ROI and Map to Temperature ---
    roi_path = os.path.join(ROI_DIR, roi_file)
    roi_img = cv2.imread(roi_path)
    if roi_img is None:
        print(f"[ERROR] Could not load ROI: {roi_path}")
        continue

    temp_map, valid_pixels_mask = match_temp(roi_img, colors, temps)
    if temp_map is None:
        continue

    valid_temps = temp_map[valid_pixels_mask]

    # --- Step 4.4: Statistical Summary & Output Generation ---
    if valid_temps.size == 0:
        print(f"[WARN] No valid (non-black) tissue pixels found in {roi_file}.")
        summary_rows.append({
            "ROI": os.path.splitext(roi_file)[0],
            "T_mean": np.nan, "T_min": np.nan, "T_max": np.nan, "T_std": np.nan
        })
        continue

    t_mean = float(np.mean(valid_temps))
    t_min_val = float(np.min(valid_temps))
    t_max_val = float(np.max(valid_temps))
    t_std = float(np.std(valid_temps))

    base_out = os.path.splitext(roi_file)[0]

    # Save Matrix Outputs (.npy and .txt)
    np.save(os.path.join(OUTPUT_DIR, base_out + ".npy"), temp_map)
    np.savetxt(os.path.join(OUTPUT_DIR, base_out + ".txt"), temp_map, fmt="%.2f")

    # Generate and Save Visual Heatmap
    plt.figure(figsize=(6, 4))
    plt.imshow(temp_map, cmap="jet")
    plt.colorbar(label="Temperature (°C)")
    plt.title(base_out)
    plt.axis("off")
    plt.savefig(os.path.join(OUTPUT_DIR, base_out + "_heatmap.png"), bbox_inches="tight", dpi=150)
    plt.close()

    # Append to Summary
    summary_rows.append({
        "ROI": base_out,
        "T_mean": t_mean,
        "T_min": t_min_val,
        "T_max": t_max_val,
        "T_std": t_std
    })

    print(f"[OK] Processed {roi_file} → T_mean: {t_mean:.2f}°C")

# ==============================================================================
# 5. FINAL EXCEL REPORT
# ==============================================================================
if summary_rows:
    summary_df = pd.DataFrame(summary_rows)
    report_path = os.path.join(OUTPUT_DIR, "thermal_conversion_summary.xlsx")
    summary_df.to_excel(report_path, index=False)
    print(f"\n=== DONE === Analysis completed successfully. Summary saved to: {report_path}")
else:
    print("\n=== WARN === No data processed.")