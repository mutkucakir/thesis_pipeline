"""
================================================================================
Targeted Image Comparison & Textural Analysis Pipeline
================================================================================
Description:
This script computes a focused set of structural, textural, and similarity 
metrics between longitudinal thermal imaging matrices (T0, T1, T2). It is 
specifically streamlined to calculate Root Mean Square Error (RMSE), 
Structural Similarity Index Measure (SSIM), Cosine Similarity, and 
Gray-Level Co-Occurrence Matrix (GLCM) Homogeneity.
================================================================================
"""

import os
import cv2
import numpy as np
import pandas as pd
import re
from collections import defaultdict

from skimage.metrics import structural_similarity as ssim
from scipy.spatial.distance import cosine
from skimage.feature import graycomatrix, graycoprops

# ==============================================================================
# 1. CONFIGURATION & PATHS
# ==============================================================================
DIRECTORY = r"C:\Users\user\Desktop\BNLR"
OUTPUT_EXCEL = os.path.join(DIRECTORY, 'FINAL_Thermal_AVG_numpy_Results_Simplified.xlsx')

BASE_GROUPS = ['irp', 'ir', 'kontrol', 'p']
TIMEPOINT_PAIRS = [('0', '1'), ('0', '2'), ('1', '2')]

# ==============================================================================
# 2. HELPER FUNCTIONS: FILE MANAGEMENT & PREPROCESSING
# ==============================================================================
def get_base_group(group_subject: str) -> str:
    """Extracts the experimental group prefix from the filename."""
    sub_lower = group_subject.lower()
    if sub_lower.startswith('iskemi'):
        return 'ir'

    sub_letters = ''.join(filter(str.isalpha, sub_lower))
    for g in BASE_GROUPS:
        if sub_lower.startswith(g):
            return g
    if sub_letters in BASE_GROUPS:
        return sub_letters
    return 'unknown'

def scale_to_8bit(mat: np.ndarray) -> np.ndarray:
    """Normalizes a float matrix to 0-255 uint8 format for structural analysis."""
    mat_min = np.min(mat)
    mat_max = np.max(mat)
    if mat_max == mat_min:
        return np.zeros_like(mat, dtype=np.uint8)
    return np.clip(((mat - mat_min) / (mat_max - mat_min)) * 255.0, 0, 255).astype(np.uint8)

def load_and_prepare_image(filepath: str) -> tuple:
    """Loads a matrix/image and returns both float and uint8 representations."""
    if filepath.lower().endswith('.npy'):
        mat = np.load(filepath)
        mat = np.nan_to_num(mat, nan=0.0)
        mat8 = scale_to_8bit(mat)
        return mat, mat8
    else:
        img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot read file: {filepath}")
        return img.astype(float), img

def calc_glcm_homogeneity(image_8bit: np.ndarray) -> float:
    """Calculates the GLCM Homogeneity feature to assess textural smoothness."""
    glcm = graycomatrix(image_8bit, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    homogeneity = float(graycoprops(glcm, 'homogeneity')[0, 0])
    return homogeneity

def organize_filenames(folder: str) -> dict:
    """Parses directory to group files by subject and timepoint."""
    organized = defaultdict(dict)
    pattern = re.compile(
        r'^(?:IMG_\d+_)?(?P<group>[a-zA-Z]+\d*).*_T(?P<time>[012]).*\.(npy|png|jpg|jpeg|bmp)$',
        re.IGNORECASE
    )
    for filename in os.listdir(folder):
        match = pattern.match(filename)
        if match:
            group_subject = match.group('group')
            time = match.group('time')
            organized[group_subject][time] = filename
    return organized

# ==============================================================================
# 3. MAIN EXECUTION PIPELINE
# ==============================================================================
print("\n[INFO] Phase 1: Scanning directory and initiating targeted thermal analysis...")
organized_files = organize_filenames(DIRECTORY)
results = []

for subj, time_files in organized_files.items():
    group = get_base_group(subj)

    for t1, t2 in TIMEPOINT_PAIRS:
        if t1 not in time_files or t2 not in time_files:
            continue

        f_path1 = os.path.join(DIRECTORY, time_files[t1])
        f_path2 = os.path.join(DIRECTORY, time_files[t2])

        matA, imgA_8bit = load_and_prepare_image(f_path1)
        matB, imgB_8bit = load_and_prepare_image(f_path2)

        # Ensure spatial dimensions match
        if matA.shape != matB.shape:
            matB = cv2.resize(matB, (matA.shape[1], matA.shape[0]), interpolation=cv2.INTER_LINEAR)
            imgB_8bit = cv2.resize(imgB_8bit, (imgA_8bit.shape[1], imgA_8bit.shape[0]), interpolation=cv2.INTER_LINEAR)

        matA_flat = matA.flatten().astype(float)
        matB_flat = matB.flatten().astype(float)

        # --- 1. RMSE Calculation ---
        mse = float(np.mean((matA_flat - matB_flat) ** 2))
        rmse = float(np.sqrt(mse))

        # --- 2. SSIM Calculation (with dynamic window size protection) ---
        min_dim = min(imgA_8bit.shape[0], imgA_8bit.shape[1])
        if min_dim >= 3:
            win_size = min(7, min_dim)
            if win_size % 2 == 0: 
                win_size -= 1
            ssim_val = float(ssim(imgA_8bit, imgB_8bit, data_range=255, win_size=win_size))
        else:
            ssim_val = np.nan

        # --- 3. Cosine Similarity Calculation ---
        if np.any(matA_flat) or np.any(matB_flat):
            cos_sim = float(1 - cosine(matA_flat + 1e-10, matB_flat + 1e-10))
        else:
            cos_sim = np.nan

        # --- 4. GLCM Homogeneity Calculation ---
        homA = calc_glcm_homogeneity(imgA_8bit)
        homB = calc_glcm_homogeneity(imgB_8bit)
        hom_diff = abs(homA - homB)

        # Aggregate Results
        res_dict = {
            'Group_Subject': subj,
            'Group': group,
            'Parameter': 'Pseudocolor_Thermal',
            'Timepoint Comparison': f"t{t1} vs t{t2}",
            'Cosine Similarity': cos_sim,
            'GLCM homogeneity Raw A': homA,
            'GLCM homogeneity Raw B': homB,
            'GLCM homogeneity Diff': hom_diff,
            'RMSE': rmse,
            'SSIM': ssim_val
        }
        results.append(res_dict)

# ==============================================================================
# 4. EXPORTING TO EXCEL
# ==============================================================================
if results:
    print(f"\n[INFO] Phase 2: Exporting {len(results)} evaluated pairs to Excel...")
    df = pd.DataFrame(results)

    # Standardized output column order
    column_order = [
        'Group_Subject', 'Group', 'Parameter', 'Timepoint Comparison',
        'Cosine Similarity',
        'GLCM homogeneity Raw A', 'GLCM homogeneity Raw B', 'GLCM homogeneity Diff',
        'RMSE', 'SSIM'
    ]

    # Filter columns to only those present in the dataframe
    column_order = [c for c in column_order if c in df.columns]
    df = df[column_order]

    df.to_excel(OUTPUT_EXCEL, index=False)
    print(f"\n[SUCCESS] Analysis complete. Results successfully saved to:\n   {OUTPUT_EXCEL}")
else:
    print("\n[WARN] No matching file pairs found. Please verify the directory path and naming conventions.")