"""
================================================================================
Advanced Image Comparison & Textural Analysis Pipeline
================================================================================
Description:
This script computes comprehensive structural, textural, and informational
metrics between longitudinal imaging matrices (T0, T1, T2). It integrates
basic vector distances (RMSE, Cosine), structural similarity (SSIM, FSIM, GMSD),
distribution divergences (Wasserstein, KL, Jensen-Shannon), and second-order
textural features (GLCM). It also includes a custom Bresenham-based 'Zeta'
roughness index.

Dependencies: opencv-python, numpy, pandas, scikit-image, scipy, piq (optional), imagehash
================================================================================
"""

import os
import cv2
import numpy as np
import pandas as pd
import re
from collections import defaultdict

# SciPy & scikit-image metrics
from skimage.metrics import structural_similarity as ssim
from skimage.feature import graycomatrix, graycoprops
from scipy.spatial.distance import euclidean, braycurtis, cosine, jaccard, jensenshannon
from scipy.stats import entropy, wasserstein_distance
import imagehash
from PIL import Image

# ==============================================================================
# 1. OPTIONAL GPU / PIQ INITIALIZATION (For Advanced Perceptual Metrics)
# ==============================================================================
try:
    import torch
    from piq import fsim as fsim_calc
    from piq import gmsd as gmsd_calc

    HAS_PIQ = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] PyTorch is active. Computations will run on: {device}")
except ImportError:
    HAS_PIQ = False
    print("[WARN] 'piq' or 'torch' libraries not found. FSIM and GMSD will be skipped.")

# ==============================================================================
# 2. CONFIGURATION & PATHS
# ==============================================================================
DIRECTORY = r"C:\Users\user\Desktop\yiter2"
OUTPUT_EXCEL = os.path.join(DIRECTORY, 'FINAL_Thermal_numpy_Results_Y.xlsx')

BASE_GROUPS = ['irp', 'ir', 'kontrol', 'p']
TIMEPOINT_PAIRS = [('0', '1'), ('0', '2'), ('1', '2')]
HIST_BINS = 256


# ==============================================================================
# 3. HELPER FUNCTIONS: FILE MANAGEMENT & PREPROCESSING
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
    """Normalizes a float matrix to 0-255 uint8 format."""
    mat_min = np.min(mat)
    mat_max = np.max(mat)
    if mat_max == mat_min:
        return np.zeros_like(mat, dtype=np.uint8)
    return np.clip(((mat - mat_min) / (mat_max - mat_min)) * 255.0, 0, 255).astype(np.uint8)


def load_and_prepare_image(filepath: str) -> tuple:
    """Loads an image or matrix and returns both float and uint8 representations."""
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
# 4. METRIC COMPUTATION FUNCTIONS
# ==============================================================================
def build_histogram_pdf(flat_array: np.ndarray, bins: int = HIST_BINS) -> np.ndarray:
    """Generates a probability density function (PDF) with Laplace smoothing."""
    hist, _ = np.histogram(flat_array, bins=bins, range=(flat_array.min(), flat_array.max()))
    hist = hist.astype(float) + 1e-10  # Laplace smoothing to prevent log(0)
    hist /= hist.sum()
    return hist


def calc_mutual_information(imgA_8bit: np.ndarray, imgB_8bit: np.ndarray, bins: int = HIST_BINS) -> float:
    """Calculates the Mutual Information (MI) between two images."""
    hist_2d, _, _ = np.histogram2d(
        imgA_8bit.flatten().astype(float),
        imgB_8bit.flatten().astype(float),
        bins=bins
    )
    hist_2d = hist_2d.astype(float) + 1e-10
    pxy = hist_2d / hist_2d.sum()
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    mi = np.sum(pxy * np.log(pxy / (px * py)))
    return float(mi)


def calc_nmi(mi: float, imgA_8bit: np.ndarray, imgB_8bit: np.ndarray) -> float:
    """Calculates Normalized Mutual Information (NMI)."""
    p_hist_a = build_histogram_pdf(imgA_8bit.flatten().astype(float))
    p_hist_b = build_histogram_pdf(imgB_8bit.flatten().astype(float))
    hA = float(entropy(p_hist_a))
    hB = float(entropy(p_hist_b))
    denom = hA + hB
    return float(2.0 * mi / denom) if denom > 0 else 0.0


def calc_wasserstein_histogram(flat_a: np.ndarray, flat_b: np.ndarray, bins: int = HIST_BINS) -> float:
    """Computes the Wasserstein (Earth Mover's) Distance between intensity distributions."""
    val_min = min(flat_a.min(), flat_b.min())
    val_max = max(flat_a.max(), flat_b.max())
    hist_a, edges = np.histogram(flat_a, bins=bins, range=(val_min, val_max))
    hist_b, _ = np.histogram(flat_b, bins=bins, range=(val_min, val_max))

    hist_a = hist_a.astype(float) + 1e-10
    hist_b = hist_b.astype(float) + 1e-10
    hist_a /= hist_a.sum()
    hist_b /= hist_b.sum()

    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    return float(wasserstein_distance(bin_centers, bin_centers, u_weights=hist_a, v_weights=hist_b))


def calc_glcm_features(image_8bit: np.ndarray) -> tuple:
    """Extracts 5 second-order textural features from the Gray-Level Co-Occurrence Matrix."""
    glcm = graycomatrix(image_8bit, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contrast = float(graycoprops(glcm, 'contrast')[0, 0])
    dissimilarity = float(graycoprops(glcm, 'dissimilarity')[0, 0])
    homogeneity = float(graycoprops(glcm, 'homogeneity')[0, 0])
    energy = float(graycoprops(glcm, 'energy')[0, 0])
    correlation = float(graycoprops(glcm, 'correlation')[0, 0])
    return contrast, dissimilarity, homogeneity, energy, correlation


# --- Custom Bresenham-based Zeta Roughness Index ---
def bresenham_line_algorithm(x0: int, y0: int, x1: int, y1: int) -> list:
    points = []
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    err = dx - dy
    while True:
        points.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy: err -= dy; x0 += sx
        if e2 < dx:  err += dx; y0 += sy
    return points


def compute_bresenham_zeta(roi_8bit: np.ndarray, sample_fraction: float = 0.01, seed: int = 42) -> float:
    """Calculates structural surface deviation (Zeta index) based on Bresenham line traversal."""
    np.random.seed(seed)
    non_zero_pixels = np.argwhere(roi_8bit > 0)
    if len(non_zero_pixels) < 2:
        return np.nan

    num_samples = min(500, max(1, int(len(non_zero_pixels) * sample_fraction)))
    n_needed = num_samples * 2
    replace = n_needed > len(non_zero_pixels)
    sampled_indices = np.random.choice(len(non_zero_pixels), n_needed, replace=replace)
    sampled_pixels = non_zero_pixels[sampled_indices]

    diffs = []
    for i in range(0, len(sampled_pixels) - 1, 2):
        y0, x0 = sampled_pixels[i]
        y1, x1 = sampled_pixels[i + 1]
        line = bresenham_line_algorithm(x0, y0, x1, y1)
        intensities = [
            roi_8bit[y, x]
            for x, y in line
            if 0 <= y < roi_8bit.shape[0] and 0 <= x < roi_8bit.shape[1]
        ]
        if len(intensities) > 1:
            ideal = np.interp(
                np.arange(len(intensities)),
                [0, len(intensities) - 1],
                [intensities[0], intensities[-1]]
            )
            diffs.append(np.mean(np.abs(np.array(intensities) - ideal)))

    return float(np.mean(diffs)) if diffs else np.nan


# ==============================================================================
# 5. MAIN EXECUTION PIPELINE
# ==============================================================================
print("\n--- Phase 1: Scanning Directory and Initiating Analysis ---")
organized_files = organize_filenames(DIRECTORY)
results = []

for subj, time_files in organized_files.items():
    group = get_base_group(subj)

    # Pre-calculate raw Zeta roughness values for the subject to avoid redundant computations
    zeta_values = {}
    for t in ['0', '1', '2']:
        if t in time_files:
            f_path = os.path.join(DIRECTORY, time_files[t])
            _, img8 = load_and_prepare_image(f_path)
            zeta_values[t] = compute_bresenham_zeta(img8)
        else:
            zeta_values[t] = np.nan

    # Iterate over defined timepoint pairs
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

        p_hist = build_histogram_pdf(matA_flat)
        q_hist = build_histogram_pdf(matB_flat)

        # --- Basic Error Metrics ---
        mse = float(np.mean((matA_flat - matB_flat) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(matA_flat - matB_flat)))

        # PSNR with Dynamic Data Range
        data_range = float(max(matA_flat.max(), matB_flat.max()) - min(matA_flat.min(), matB_flat.min()))
        psnr = float(20 * np.log10(data_range / np.sqrt(mse))) if (mse > 0 and data_range > 0) else float('inf')

        # SSIM with boundary protection
        min_dim = min(imgA_8bit.shape[0], imgA_8bit.shape[1])
        if min_dim >= 3:
            win_size = min(7, min_dim)
            if win_size % 2 == 0: win_size -= 1
            ssim_val = float(ssim(imgA_8bit, imgB_8bit, data_range=255, win_size=win_size))
        else:
            ssim_val = np.nan

        # --- Vector & Distance Metrics ---
        euc_dist = float(euclidean(matA_flat, matB_flat))
        bray_dist = float(braycurtis(matA_flat + 1e-10, matB_flat + 1e-10))
        cos_sim = float(1 - cosine(matA_flat + 1e-10, matB_flat + 1e-10)) if (
                    np.any(matA_flat) or np.any(matB_flat)) else np.nan

        # Perceptual Hashing
        hashA = imagehash.phash(Image.fromarray(imgA_8bit))
        hashB = imagehash.phash(Image.fromarray(imgB_8bit))
        phash_diff = int(hashA - hashB)

        # --- Information Theory Divergences ---
        kl_pq = float(entropy(p_hist, q_hist))
        kl_qp = float(entropy(q_hist, p_hist))
        js_div = float(jensenshannon(p_hist, q_hist) ** 2)
        wasser_dist = calc_wasserstein_histogram(matA_flat, matB_flat)
        mi_score = calc_mutual_information(imgA_8bit, imgB_8bit)
        nmi_score = calc_nmi(mi_score, imgA_8bit, imgB_8bit)

        # Spatial Overlap (Jaccard) based on shared dynamic threshold
        combined_threshold = float(np.mean(np.concatenate([matA_flat, matB_flat])))
        maskA = (matA_flat > combined_threshold).astype(int)
        maskB = (matB_flat > combined_threshold).astype(int)

        if np.sum(maskA) == 0 and np.sum(maskB) == 0:
            jaccard_idx = 1.0
        elif np.sum(maskA) == 0 or np.sum(maskB) == 0:
            jaccard_idx = 0.0
        else:
            jaccard_idx = float(1 - jaccard(maskA, maskB))

        # Discrete Cosine Transform Difference
        dctA = cv2.dct(np.float32(matA))
        dctB = cv2.dct(np.float32(matB))
        dct_diff = float(np.mean(np.abs(dctA - dctB)))

        # --- Advanced PIQ Metrics (FSIM, GMSD) ---
        fsim_score, gmsd_score = np.nan, np.nan
        if HAS_PIQ:
            try:
                tA = torch.tensor(imgA_8bit / 255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                tB = torch.tensor(imgB_8bit / 255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                fsim_score = float(fsim_calc(tA, tB, chromatic=False, data_range=1.0).item())
                gmsd_score = float(gmsd_calc(tA, tB, data_range=1.0).item())
            except Exception:
                pass

        # --- Textural Metrics (GLCM & Zeta) ---
        contA, dissA, homA, enerA, corrA = calc_glcm_features(imgA_8bit)
        contB, dissB, homB, enerB, corrB = calc_glcm_features(imgB_8bit)

        zetaA = zeta_values.get(t1, np.nan)
        zetaB = zeta_values.get(t2, np.nan)
        zeta_diff = abs(zetaA - zetaB) if pd.notna(zetaA) and pd.notna(zetaB) else np.nan

        # Aggregate Results
        res_dict = {
            'Group_Subject': subj,
            'Group': group,
            'Parameter': 'Pseudocolor_Thermal',
            'Timepoint Comparison': f"t{t1} vs t{t2}",
            'GMSD': gmsd_score,
            'Mutual Information': mi_score,
            'NMI': nmi_score,
            'Cosine Similarity': cos_sim,
            'Jensen–Shannon': js_div,
            'Wasserstein': wasser_dist,
            'KL(P||Q)': kl_pq,
            'KL(Q||P)': kl_qp,
            'Jaccard Index': jaccard_idx,
            'DCT Diff': dct_diff,
            'Bresenham Zeta Diff': zeta_diff,
            'FSIM': fsim_score,

            # Raw and Differential Textural Data
            'Zeta Raw (t0)': zeta_values.get('0', np.nan),
            'Zeta Raw (t1)': zeta_values.get('1', np.nan),
            'Zeta Raw (t2)': zeta_values.get('2', np.nan),
            'GLCM contrast Raw A': contA,
            'GLCM dissimilarity Raw A': dissA,
            'GLCM homogeneity Raw A': homA,
            'GLCM energy Raw A': enerA,
            'GLCM correlation Raw A': corrA,
            'GLCM contrast Raw B': contB,
            'GLCM dissimilarity Raw B': dissB,
            'GLCM homogeneity Raw B': homB,
            'GLCM energy Raw B': enerB,
            'GLCM correlation Raw B': corrB,
            'GLCM contrast Diff': abs(contA - contB),
            'GLCM dissimilarity Diff': abs(dissA - dissB),
            'GLCM homogeneity Diff': abs(homA - homB),
            'GLCM energy Diff': abs(enerA - enerB),
            'GLCM correlation Diff': abs(corrA - corrB),

            'RMSE': rmse,
            'MAE': mae,
            'SSIM': ssim_val,
            'PSNR': psnr,
            'Euclidean': euc_dist,
            'Bray-Curtis': bray_dist,
            'pHash Difference': phash_diff,
        }
        results.append(res_dict)

# ==============================================================================
# 6. EXPORTING TO EXCEL
# ==============================================================================
if results:
    print(f"\n--- Phase 2: Exporting {len(results)} evaluated pairs to Excel ---")
    df = pd.DataFrame(results)

    # Standardized output column order
    column_order = [
        'Group_Subject', 'Group', 'Parameter', 'Timepoint Comparison',
        'GMSD', 'Mutual Information', 'NMI', 'Cosine Similarity',
        'Jensen–Shannon', 'Wasserstein', 'KL(P||Q)', 'KL(Q||P)',
        'Jaccard Index', 'DCT Diff', 'Bresenham Zeta Diff', 'FSIM',
        'Zeta Raw (t0)', 'Zeta Raw (t1)', 'Zeta Raw (t2)',
        'GLCM contrast Raw A', 'GLCM dissimilarity Raw A', 'GLCM homogeneity Raw A',
        'GLCM energy Raw A', 'GLCM correlation Raw A',
        'GLCM contrast Raw B', 'GLCM dissimilarity Raw B', 'GLCM homogeneity Raw B',
        'GLCM energy Raw B', 'GLCM correlation Raw B',
        'GLCM contrast Diff', 'GLCM dissimilarity Diff', 'GLCM homogeneity Diff',
        'GLCM energy Diff', 'GLCM correlation Diff',
        'RMSE', 'MAE', 'SSIM', 'PSNR', 'Euclidean', 'Bray-Curtis', 'pHash Difference'
    ]

    # Filter columns to only those present in the dataframe
    column_order = [c for c in column_order if c in df.columns]
    df = df[column_order]

    df.to_excel(OUTPUT_EXCEL, index=False)
    print(f"\n[SUCCESS] Analysis complete. Results successfully saved to:\n   {OUTPUT_EXCEL}")
else:
    print("\n[WARN] No matching file pairs found. Please verify the directory path and naming conventions.")