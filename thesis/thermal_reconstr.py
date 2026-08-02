"""
Thermal Image Processing & Quantitative Temperature Mapping Pipeline
---------------------------------------------------------------------
This script converts pseudo-color thermal ROI images into quantitative spatial 
temperature matrices (°C) using calibration colorbars extracted from thermal camera files.

Methodological Workflow:
  1. Colorbar Extraction: Crops reference thermal colorbar (58:252, 225:234) from 240x320 images.
  2. Palette Calibration: Interpolates the 2D cropped colorbar into a 256-step BGR palette 
     mapped linearly between metadata boundaries [T_min, T_max].
  3. L2 Euclidean Vector Matching: Calculates minimum Euclidean distance in BGR color space 
     for each non-background pixel to map optical color values to absolute temperatures (°C).
  4. Matrix Export & Visualization:
     - NumPy float matrices (.npy) and raw text matrices (.txt)
     - High-resolution pseudo-color heatmaps (.png)
     - Aggregated statistical summary workbook ('ver_summary.xlsx')
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================================
# --- 1. DIRECTORY CONFIGURATION & CONSTANTS ---
# =========================================================================

base_dir = r"path/to/your/thermal_data_directory"
excel_path = os.path.join(base_dir, "thermal_t_min_t_max_list_template.xlsx")
thermal_img_dir = os.path.join(base_dir, "thermal_img")
roi_dir = os.path.join(base_dir, "roi")
output_dir = os.path.join(base_dir, "thermal_outputs_roi")

os.makedirs(output_dir, exist_ok=True)

# Fixed colorbar bounding box coordinates (y1, y2, x1, x2) for 240x320 thermal camera frames
COLORBAR_COORDS = (58, 252, 225, 234)


# =========================================================================
# --- 2. COLORBAR EXTRACTION & PALETTE CALIBRATION ---
# =========================================================================

def extract_colorbar(img, full_img_path):
    """
    Crops the calibration colorbar region from raw thermal image frames.

    Parameters:
        img (np.ndarray): Full thermal image array in BGR format.
        full_img_path (str): Filepath of target thermal image.

    Returns:
        cropped_colorbar (np.ndarray): BGR image crop of the calibration scale.
    """
    y1, y2, x1, x2 = COLORBAR_COORDS
    h, w, _ = img.shape
    y1 = max(0, y1)
    y2 = min(h, y2)
    x1 = max(0, x1)
    x2 = min(w, x2)

    cropped_colorbar = img[y1:y2, x1:x2]

    if cropped_colorbar.size == 0:
        print(f"[ERROR] Crop area is empty for image: {full_img_path}. Verify bounding box coordinates.")

    base_name = os.path.splitext(os.path.basename(full_img_path))[0]
    output_path = os.path.join(output_dir, f"{base_name}_colorbar_crop.png")
    cv2.imwrite(output_path, cropped_colorbar)

    return cropped_colorbar


def build_colormap(colorbar_img, t_min, t_max):
    """
    Resamples cropped colorbar into a continuous 256-level palette and pairs 
    color indices with calibrated linear temperature values (°C).

    Parameters:
        colorbar_img (np.ndarray): Cropped calibration colorbar array.
        t_min (float): Minimum reference temperature recorded in metadata.
        t_max (float): Maximum reference temperature recorded in metadata.

    Returns:
        colors (np.ndarray): 256x3 array of BGR reference color vectors.
        temps (np.ndarray): 256-element array of temperature levels (°C).
    """
    if colorbar_img.size == 0:
        return None, None

    # Resample colorbar to 256 discrete vertical gradient steps
    bar = cv2.resize(colorbar_img, (1, 256), interpolation=cv2.INTER_LINEAR)
    colors = bar[:, 0, :]

    # Map temperature range from top (T_max) to bottom (T_min)
    temps = np.linspace(t_max, t_min, 256)

    return colors, temps


def match_temp(roi_img, colors, temps):
    """
    Performs vector-based L2 Euclidean distance matching between ROI pixel colors 
    and the calibrated 256-color thermal palette.

    Parameters:
        roi_img (np.ndarray): Segmented ROI image in BGR format.
        colors (np.ndarray): Reference 256x3 BGR palette.
        temps (np.ndarray): Reference 256-element temperature vector (°C).

    Returns:
        temp_map (np.ndarray): 2D floating-point array containing pixel temperature values (°C).
        valid_pixels_mask (np.ndarray): Boolean mask indicating non-background tissue pixels.
    """
    if colors is None or temps is None:
        return None, None

    # Exclude zero-intensity background pixels
    valid_pixels_mask = np.sum(roi_img, axis=2) > 0
    valid_pixels = roi_img[valid_pixels_mask]

    if valid_pixels.size == 0:
        return np.array([]), valid_pixels_mask

    # Vectorized L2 Euclidean distance evaluation across all valid pixels
    valid_pixels_reshaped = valid_pixels.reshape(-1, 3).astype(float)
    colors_float = colors.astype(float)
    
    # Pairwise distance calculation: (N_pixels, 1, 3) - (1, 256, 3)
    dists_full = np.linalg.norm(valid_pixels_reshaped[:, None, :] - colors_float[None, :, :], axis=2)
    nearest_idx_full = np.argmin(dists_full, axis=1)
    temp_vals = temps[nearest_idx_full]

    # Initialize temperature map populated with NaN for background regions
    temp_map = np.full(roi_img.shape[:2], np.nan)
    temp_map[valid_pixels_mask] = temp_vals

    return temp_map, valid_pixels_mask


# =========================================================================
# --- 3. BATCH PROCESSING PIPELINE ---
# =========================================================================

# Load metadata table establishing thermal bounds per image
temp_df = pd.read_excel(excel_path)
temp_dict = {
    str(row["roiname"]).lower(): (str(row["Imagename"]), row["T_min"], row["T_max"])
    for _, row in temp_df.iterrows()
}

summary_rows = []
print("\n--- Starting Thermal Image Temperature Mapping Pipeline ---\n")

for roi_file in os.listdir(roi_dir):
    if not roi_file.lower().endswith((".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")):
        continue

    roi_file_key = roi_file.lower()
    if roi_file_key not in temp_dict:
        print(f"[QUALITY CONTROL WARNING] No metadata temperature bounds (T_min/T_max) found for ROI '{roi_file}'. Skipping.")
        continue

    base_name, t_min, t_max = temp_dict[roi_file_key]

    full_img_path = os.path.join(thermal_img_dir, base_name)
    full_img = cv2.imread(full_img_path)
    if full_img is None:
        print(f"[ERROR] Failed to load full thermal frame: '{full_img_path}'")
        continue

    # Extract calibration colorbar and build reference temperature map
    colorbar_img = extract_colorbar(full_img, full_img_path)
    colors, temps = build_colormap(colorbar_img, t_min, t_max)

    if colors is None:
        print(f"[ERROR] Colorbar extraction failed for frame: '{full_img_path}'")
        continue

    # Load target ROI frame
    roi_path = os.path.join(roi_dir, roi_file)
    roi_img = cv2.imread(roi_path)
    if roi_img is None:
        print(f"[ERROR] Failed to load ROI image: '{roi_path}'")
        continue

    # Execute L2 Euclidean color-to-temperature matching
    temp_map, valid_pixels_mask = match_temp(roi_img, colors, temps)

    if temp_map is None:
        print(f"[ERROR] Temperature map generation failed for ROI: '{roi_file}'")
        continue

    valid_temps = temp_map[valid_pixels_mask]

    if valid_temps.size == 0:
        print(f"[QUALITY CONTROL WARNING] No valid non-black tissue pixels detected in ROI '{roi_file}'. Logging NaN.")
        summary_rows.append({
            "ROI Identifier": os.path.splitext(roi_file)[0],
            "Mean Temperature (°C)": np.nan,
            "Min Temperature (°C)": np.nan,
            "Max Temperature (°C)": np.nan,
            "Temperature SD (°C)": np.nan
        })
        continue

    # Calculate thermal descriptive statistics
    t_mean = float(np.mean(valid_temps))
    t_min_calc = float(np.min(valid_temps))
    t_max_calc = float(np.max(valid_temps))
    t_std = float(np.std(valid_temps))

    base_out = os.path.splitext(roi_file)[0]
    npy_path = os.path.join(output_dir, base_out + ".npy")
    txt_path = os.path.join(output_dir, base_out + ".txt")
    
    # Save quantitative matrix files
    np.save(npy_path, temp_map)
    np.savetxt(txt_path, temp_map, fmt="%.2f")

    # Generate pseudo-color temperature heatmap figure
    plt.figure(figsize=(6, 4))
    plt.imshow(temp_map, cmap="jet")
    plt.colorbar(label="Temperature (°C)")
    plt.title(base_out, fontsize=12, fontweight="bold")
    plt.axis("off")
    
    heatmap_path = os.path.join(output_dir, base_out + "_heatmap.png")
    plt.savefig(heatmap_path, bbox_inches="tight", dpi=150)
    plt.close()

    summary_rows.append({
        "ROI Identifier": base_out,
        "Mean Temperature (°C)": t_mean,
        "Min Temperature (°C)": t_min_calc,
        "Max Temperature (°C)": t_max_calc,
        "Temperature SD (°C)": t_std
    })

    print(f"[SUCCESS] Processed '{roi_file}' -> Mean Temperature: {t_mean:.2f}°C | Exported .npy, .txt, and heatmap.png")

# =========================================================================
# --- 4. EXCEL REPORT EXPORT ---
# =========================================================================

summary_df = pd.DataFrame(summary_rows)
summary_output_path = os.path.join(output_dir, "thermal_summary_metrics.xlsx")
summary_df.to_excel(summary_output_path, index=False)

print(f"\n Thermal Image Processing Completed. Consolidated summary workbook saved to:\n   '{summary_output_path}'")