"""
Optical Imaging Data Processing Pipeline: StO2 and ORR Map Generation
---------------------------------------------------------------------
This script processes raw optical tissue imaging data to compute spatial maps of:
1. Tissue Oxygen Saturation (StO2): Calculated from oxygenated (HbO2) and 
   deoxygenated (dHb) hemoglobin signals at native spatial resolution.
2. Optical Redox Ratio (ORR): Calculated from fluorescence emission signals of 
   FAD and NADH metabolic coenzymes [ORR = FAD / (FAD + NADH)], utilizing 2x2 
   spatial pixel binning to enhance the Signal-to-Noise Ratio (SNR).
"""

import cv2
import numpy as np
import os

# =========================================================================
# --- 1. CONFIGURATION AND DIRECTORY SETUP ---
# =========================================================================

# Path to the raw ROI image directory (.png / .tiff)
raw_image_path = r"path/to/your/data_directory"

# Path to the output directory for processed matrices (.npy) and visual maps (.png)
output_path = r"path/to/your/output_directory"

# Spatial binning factor for low-SNR fluorescence channels (NADH and FAD)
# A factor of 2 aggregates 2x2 pixel neighborhoods to boost Signal-to-Noise Ratio (SNR)
BIN_FACTOR = 2

if not os.path.exists(output_path):
    os.makedirs(output_path)


def matrix_saver(matrix, name):
    """
    Saves the 2D floating-point matrix as a binary NumPy file (.npy) for quantitative 
    post-processing and exports a min-max normalized 8-bit image (.png) for visual inspection.

    Parameters:
        matrix (np.ndarray): 2D floating-point quantitative image matrix.
        name (str): Output filename prefix without extension.
    """
    # Save raw floating-point data to preserve numerical precision
    np.save(os.path.join(output_path, f"{name}.npy"), matrix)
    
    # Normalize dynamic range to [0, 255] for 8-bit visual rendering
    norm_img = cv2.normalize(matrix, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(os.path.join(output_path, f"{name}_visual.png"), norm_img)


def apply_binning(matrix, bin_size=BIN_FACTOR):
    """
    Applies spatial pixel binning (block averaging) to reduce image spatial resolution 
    while improving the Signal-to-Noise Ratio (SNR) in fluorophore emission channels.

    Parameters:
        matrix (np.ndarray): Input 2D floating-point image array.
        bin_size (int): Spatial binning factor (e.g., 2 for 2x2 block reduction).

    Returns:
        binned_matrix (np.ndarray): Downsampled 2D array representing local photon mean intensities.
    """
    h, w = matrix.shape
    new_h = h // bin_size
    new_w = w // bin_size
    
    # Crop dimensions to divisible multiples of bin_size, reshape to 4D block, and average
    binned_matrix = matrix[:new_h * bin_size, :new_w * bin_size].reshape(new_h, bin_size, new_w, bin_size).mean(
        axis=(1, 3)
    )
    return binned_matrix


# =========================================================================
# --- 2. IMAGE PROCESSING AND CHANNEL EXTRACTION FUNCTIONS ---
# =========================================================================

def get_average_matrix_nadh(path, prefix, all_files, binning=True):
    """
    Extracts and averages NADH fluorescence emission across matching ROI files.
    NADH signal is isolated from the Blue color channel (Channel Index 0 in OpenCV BGR format).

    Parameters:
        path (str): Input directory path.
        prefix (str): File prefix identifying subject and experimental timepoint.
        all_files (list): Directory file listing.
        binning (bool): Enables 2x2 spatial binning when True (default: True).

    Returns:
        np.ndarray or None: Averaged 2D NADH intensity matrix.
    """
    target_files = [f for f in all_files if f.startswith(f"{prefix}_nadh_ROI")]
    if not target_files: 
        return None
        
    matrices = []
    for f in target_files:
        img = cv2.imread(os.path.join(path, f), cv2.IMREAD_COLOR)
        if img is not None:
            # 3x3 Median filtering for noise suppression (salt-and-pepper / shot noise)
            blurred = cv2.medianBlur(img, 3)
            
            # Extract Blue channel (OpenCV loads standard images in BGR order -> Index 0)
            nadh_ch = blurred[:, :, 0].astype(float)
            
            # Apply spatial binning if enabled to improve fluorescence SNR
            if binning:
                nadh_ch = apply_binning(nadh_ch)
            matrices.append(nadh_ch)
            
    return np.mean(matrices, axis=0) if matrices else None


def get_average_matrix_fad(path, prefix, all_files, binning=True):
    """
    Extracts and averages FAD fluorescence emission across matching ROI files.
    FAD channel intensity is estimated by averaging Green (Index 1) and Blue (Index 0) channels.

    Parameters:
        path (str): Input directory path.
        prefix (str): File prefix identifying subject and experimental timepoint.
        all_files (list): Directory file listing.
        binning (bool): Enables 2x2 spatial binning when True (default: True).

    Returns:
        np.ndarray or None: Averaged 2D FAD intensity matrix.
    """
    target_files = [f for f in all_files if f.startswith(f"{prefix}_fad_ROI")]
    if not target_files: 
        return None
        
    matrices = []
    for f in target_files:
        img = cv2.imread(os.path.join(path, f), cv2.IMREAD_COLOR)
        if img is not None:
            # 3x3 Median filtering for noise reduction
            blurred = cv2.medianBlur(img, 3)
            
            # Isolate FAD contribution: average of Green and Blue color channels
            fad_ch = (blurred[:, :, 1].astype(float) + blurred[:, :, 0].astype(float)) / 2.0
            
            # Apply spatial binning if enabled to improve fluorescence SNR
            if binning:
                fad_ch = apply_binning(fad_ch)
            matrices.append(fad_ch)
            
    return np.mean(matrices, axis=0) if matrices else None


def get_average_matrix_grayscale(path, prefix, keyword, all_files, binning=False):
    """
    Loads single-channel grayscale reflectance images for Oxy-hemoglobin ('oksi') 
    and Deoxy-hemoglobin ('deoksi') saturation processing.

    Parameters:
        path (str): Input directory path.
        prefix (str): Subject and timepoint prefix.
        keyword (str): Target string identifier ('oksi' or 'deoksi').
        all_files (list): Directory file listing.
        binning (bool): Spatial binning flag (default: False to preserve native resolution).

    Returns:
        np.ndarray or None: Averaged 2D grayscale intensity matrix.
    """
    target_files = [f for f in all_files if f.startswith(f"{prefix}_{keyword}_ROI")]
    if not target_files: 
        return None
        
    matrices = []
    for f in target_files:
        img = cv2.imread(os.path.join(path, f), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            # 3x3 Median filtering for noise reduction while preserving spatial edges
            blurred = cv2.medianBlur(img, 3)
            ch_float = blurred.astype(float)

            # Conditional spatial binning (disabled by default for StO2 to preserve spatial fidelity)
            if binning:
                ch_float = apply_binning(ch_float)

            matrices.append(ch_float)

    return np.mean(matrices, axis=0) if matrices else None


# =========================================================================
# --- 3. MAIN BATCH PROCESSING PIPELINE ---
# =========================================================================

# Retrieve file list from source directory
all_files = os.listdir(raw_image_path)

# Extract unique subject identifiers using naming convention (e.g., 'subject_t0')
subjects = sorted(list(set([f.split('_t')[0] for f in all_files if '_t' in f])))

# Signal quality control thresholds to eliminate background noise and camera pixel saturation
THRESHOLD_ORR = 0.1       # Lower intensity threshold for fluorescence channels
THRESHOLD_STO2 = 3.0      # Lower intensity threshold for reflectance channels
UPPER_THRESHOLD = 250.0   # Upper bound to discard overexposed/saturated detector pixels

for subj in subjects:
    for tp in ['t0', 't1', 't2']:
        prefix = f"{subj}_{tp}"

        # -----------------------------------------------------------------
        # A. Tissue Oxygen Saturation (StO2) Map Calculation (Native Resolution)
        # -----------------------------------------------------------------
        # StO2 is calculated without spatial binning (binning=False) to maintain spatial resolution
        hbo2_avg = get_average_matrix_grayscale(raw_image_path, prefix, "oksi", all_files, binning=False)
        dhb_avg = get_average_matrix_grayscale(raw_image_path, prefix, "deoksi", all_files, binning=False)

        if hbo2_avg is not None and dhb_avg is not None:
            # Construct logical binary mask: exclude low background noise and saturated pixels
            valid_mask_sto2 = (
                    (hbo2_avg > THRESHOLD_STO2) &
                    (dhb_avg > THRESHOLD_STO2) &
                    (hbo2_avg < UPPER_THRESHOLD) &
                    (dhb_avg < UPPER_THRESHOLD)
            )
            
            # Formulation: StO2 = HbO2 / (HbO2 + dHb)
            denom_sto2 = hbo2_avg + dhb_avg
            sto2 = np.zeros_like(hbo2_avg)
            np.divide(hbo2_avg, denom_sto2, out=sto2, where=valid_mask_sto2)
            
            # Export raw numerical array (.npy) and visualization preview (.png)
            matrix_saver(sto2, f"{prefix}_StO2_map")

        # -----------------------------------------------------------------
        # B. Optical Redox Ratio (ORR) Map Calculation (2x2 Spatial Binning)
        # -----------------------------------------------------------------
        # Fluorescence signals (FAD, NADH) are binned (binning=True) to improve Signal-to-Noise Ratio (SNR)
        fad_avg = get_average_matrix_fad(raw_image_path, prefix, all_files, binning=True)
        nadh_avg = get_average_matrix_nadh(raw_image_path, prefix, all_files, binning=True)

        if fad_avg is not None and nadh_avg is not None:
            # Construct logical binary mask for metabolic fluorescence channels
            valid_mask_orr = (
                    ((fad_avg > THRESHOLD_ORR) | (nadh_avg > THRESHOLD_ORR)) &
                    (fad_avg < UPPER_THRESHOLD) &
                    (nadh_avg < UPPER_THRESHOLD)
            )

            nadh_safe = np.zeros_like(nadh_avg)
            fad_safe = np.zeros_like(fad_avg)

            nadh_safe[valid_mask_orr] = nadh_avg[valid_mask_orr]
            fad_safe[valid_mask_orr] = fad_avg[valid_mask_orr]

            # Formulation: ORR = FAD / (FAD + NADH + epsilon)
            # Add small value (epsilon) to denominator to prevent division-by-zero numerical instability
            epsilon = 1e-8
            denom_orr = fad_safe + nadh_safe + epsilon

            orr = np.zeros_like(fad_safe)
            np.divide(fad_safe, denom_orr, out=orr, where=valid_mask_orr)

            # Export raw numerical arrays (.npy) and visualization previews (.png)
            matrix_saver(orr, f"{prefix}_ORR_map")
            matrix_saver(nadh_safe, f"{prefix}_NADH_map")
            matrix_saver(fad_safe, f"{prefix}_FAD_map")

print(" Analysis Completed: StO2 maps processed at native resolution; ORR, NADH, and FAD maps saved with 2x2 spatial binning.")