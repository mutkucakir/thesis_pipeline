# -*- coding: utf-8 -*-
"""
===============================================================================
 NADH, FAD, OKSİ VE DEOKSİ GÖRÜNTÜLERİNİN ZAMAN NOKTALARI ARASINDA
 KARŞILAŞTIRILMASI (HAYVAN İÇİ, ROI DÜZEYİNDE)
===============================================================================

 AMAÇ
   Her hayvan, analit ve ROI için zaman noktası çiftlerinin (t0–t1, t0–t2,
   t1–t2) ham şiddet görüntüleri karşılaştırılır. Kalibre edilmiş derişim
   haritası değil, filtre/kanal şiddet görüntüleri kullanılır. ROI düzeyindeki
   sonuçların hayvan ortalaması alınır; bu ortalamalar fluoro_stat_analysis.py
   ile gruplar arasında test edilir.

 ÖN İŞLEM
   1. Kanal seçimi (3×3 medyan filtre sonrası):
        NADH          → mavi kanal
        FAD           → (yeşil + mavi) / 2
        oksi, deoksi  → gri ton (OpenCV: 0,299R + 0,587G + 0,114B)
      NOT: Fluoro_Intensity_Calibration.py Hb için yeşil kanalı kullanır;
      bu betik gri tonu kullanır.
   2. Kalite kontrol: Piksellerinin %99'undan fazlası 0 olan ROI dışlanır
      (çiftin iki görüntüsünden biri dışlanırsa karşılaştırma yapılmaz).
   3. Kalan 0 değerli pikseller ondalıklı haritada 1e-6'ya, 8-bit haritada
      1'e çevrilir. Bu yüzden sonraki adımlarda 0 seviyesi kalmaz:
      GLCM'de 0 seviyesinin çıkarılması ve Zeta'da "0'dan büyük piksel"
      seçimi pratikte hiçbir pikseli dışlamaz; tüm ROI kullanılır.
   4. NADH ve FAD için 2×2 binning (blok ortalaması) uygulanır;
      oksi/deoksi doğal çözünürlükte kalır.

 HESAPLANAN METRİKLER (her ROI çifti için)
   Piksel düzeyi (ondalıklı 0–255 değerler):
     RMSE, MAE, PSNR (veri aralığı 255), Öklid, Bray-Curtis, kosinüs
     benzerliği, NCC (Pearson korelasyonu), Jaccard indeksi (iki görüntü de
     A'nın ortalamasıyla ikili hale getirilir), Wasserstein uzaklığı
   Yapısal / algısal (8-bit görüntü):
     SSIM, pHash farkı, FSIM ve GMSD (piq kuruluysa), DCT farkı
   Bilgi kuramı (8-bit, 1–255 aralığı, 254 kutu):
     KL(P‖Q), KL(Q‖P), Jensen-Shannon ıraksaması, MI (doğal logaritma),
     NMI = 2·MI / (H(A) + H(B))
   Doku (her görüntü için ayrı hesaplanıp mutlak farkı alınır):
     GLCM kontrast, benzemezlik, homojenlik, enerji, korelasyon farkları
     (uzaklık 1, açı 0°, 256 seviye), Bresenham Zeta farkı

 GİRDİ
   Ana bölümdeki klasörde .png ROI dosyaları. Ad biçimi:
     <grup><n>_<analit>_t<0|1|2>_ROI<n>.png  ya da
     <grup><n>_t<0|1|2>_<analit>_ROI<n>.png
   (grup: ir, irp, p, kontrol; analit: nadh, fad, oksi, deoksi)

 ÇIKTI (aynı klasöre)
   fluoro_metrikler_ROI.xlsx      : ROI düzeyindeki tüm sonuçlar
   fluoro_metrikler_ortalama.xlsx : 'RAW_DATA' sayfası (ROI düzeyi) +
                                    her analit için hayvan ortalaması sayfası
   Değerler 6 ondalığa yuvarlanır.

 GEREKSİNİMLER
   numpy, pandas, opencv-python, scikit-image, scipy, imagehash, pillow,
   tqdm, openpyxl; isteğe bağlı: torch, piq (FSIM/GMSD için)
===============================================================================
"""

import os
import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim
from skimage.feature import graycomatrix, graycoprops
from scipy.spatial.distance import euclidean, braycurtis, cosine, jaccard, jensenshannon
from scipy.stats import entropy, wasserstein_distance
import imagehash
from PIL import Image
from collections import defaultdict
import re
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

# --- PIQ (FSIM ve GMSD) ---
# torch ve piq kurulu değilse FSIM ve GMSD NaN olarak yazılır.
try:
    import torch
    from piq import fsim as fsim_calc_piq
    from piq import gmsd as gmsd_calc_piq

    HAS_PIQ = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    def fsim_calculator(imgA, imgB):
        """FSIM: 8-bit görüntüler 0–1 aralığına bölünerek tek kanal hesaplanır."""
        try:
            imgA_t = torch.tensor(np.clip(imgA / 255.0, 0.0, 1.0), dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(
                device)
            imgB_t = torch.tensor(np.clip(imgB / 255.0, 0.0, 1.0), dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(
                device)
            return float(fsim_calc_piq(imgA_t, imgB_t, data_range=1.0, reduction='mean', chromatic=False).item())
        except:
            return np.nan


    def gmsd_calculator(imgA, imgB):
        """GMSD (gradyan büyüklüğü benzerlik sapması): 8-bit görüntüler 0–1 aralığına bölünür."""
        try:
            imgA_t = torch.tensor(np.clip(imgA / 255.0, 0.0, 1.0), dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(
                device)
            imgB_t = torch.tensor(np.clip(imgB / 255.0, 0.0, 1.0), dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(
                device)
            return float(gmsd_calc_piq(imgA_t, imgB_t, data_range=1.0, reduction='mean').item())
        except:
            return np.nan
except ImportError:
    HAS_PIQ = False


    def fsim_calculator(*args):
        return np.nan


    def gmsd_calculator(*args):
        return np.nan

# =============================================================================
# AYARLAR
# =============================================================================
VALID_PARAMS = ['nadh', 'fad', 'oksi', 'deoksi']
TIMEPOINT_PAIRS = [(0, 1), (0, 2), (1, 2)]
IMAGE_EXTENSION = '.png'
MAX_WORKERS = max(1, multiprocessing.cpu_count() - 2)  # paralel işlem sayısı
BIN_FACTOR = 2                 # NADH/FAD için 2×2 binning
ZERO_RATIO_THRESHOLD = 0.99    # piksellerin %99'undan fazlası 0 ise ROI dışlanır
EPSILON = 1e-6                 # ondalıklı haritada 0 yerine yazılan değer
HIST_BINS = 256


# =============================================================================
# METRİK FONKSİYONLARI
# =============================================================================

def build_histogram_pdf(flat_array, bins=HIST_BINS - 1, val_range=(1, 255)):
    """8-bit değerlerden [1, 255] aralığında 254 kutulu olasılık dağılımı
    üretir; sıfır kutulara 1e-10 eklenir."""
    valid_pixels = flat_array
    if len(valid_pixels) == 0:
        valid_pixels = np.array([1])
    hist, _ = np.histogram(valid_pixels, bins=bins, range=val_range)
    hist = hist.astype(float) + 1e-10
    hist /= hist.sum()
    return hist


def calc_kl_divergence(p_hist, q_hist):
    """Kullback-Leibler ıraksaması D_KL(P‖Q) (doğal logaritma; simetrik değildir)."""
    return float(entropy(p_hist, q_hist))


def calc_js_divergence(p_hist, q_hist):
    """Jensen-Shannon ıraksaması (scipy'nin verdiği JS uzaklığının karesi)."""
    return float(jensenshannon(p_hist, q_hist) ** 2)


def calc_mutual_information(valid_A_8bit, valid_B_8bit, bins=HIST_BINS - 1):
    """Ortak 2B histogramdan karşılıklı bilgi:
    MI = Σ p(a,b) · ln[ p(a,b) / (p(a)·p(b)) ]"""
    if len(valid_A_8bit) == 0: return 0.0
    hist_2d, _, _ = np.histogram2d(valid_A_8bit, valid_B_8bit, bins=bins, range=[[1, 255], [1, 255]])
    hist_2d = hist_2d.astype(float) + 1e-10
    pxy = hist_2d / hist_2d.sum()
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    mi = np.sum(pxy * np.log(pxy / (px * py)))
    return float(mi)


def calc_nmi(mi, valid_A_8bit, valid_B_8bit):
    """Normalize karşılıklı bilgi: NMI = 2·MI / (H(A) + H(B)), H(A) ve H(B)
    marjinal entropiler."""
    if len(valid_A_8bit) == 0: return 0.0
    p_hist_a = build_histogram_pdf(valid_A_8bit)
    p_hist_b = build_histogram_pdf(valid_B_8bit)
    hA = float(entropy(p_hist_a))
    hB = float(entropy(p_hist_b))
    denom = hA + hB
    return float(2.0 * mi / denom) if denom > 0 else 0.0


def calc_wasserstein_histogram(flat_a, flat_b, bins=HIST_BINS):
    """Wasserstein (Earth Mover's) uzaklığı: ortak [min, maks] aralığında
    256 kutulu histogramlar üzerinden, kutu merkezleri kullanılarak."""
    if len(flat_a) == 0 or len(flat_b) == 0: return 0.0
    val_min = min(flat_a.min(), flat_b.min())
    val_max = max(flat_a.max(), flat_b.max())
    if val_min == val_max: val_max = val_min + 1e-5

    hist_a, edges = np.histogram(flat_a, bins=bins, range=(val_min, val_max))
    hist_b, _ = np.histogram(flat_b, bins=bins, range=(val_min, val_max))
    hist_a = hist_a.astype(float) + 1e-10
    hist_b = hist_b.astype(float) + 1e-10
    hist_a /= hist_a.sum()
    hist_b /= hist_b.sum()
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    return float(wasserstein_distance(bin_centers, bin_centers, u_weights=hist_a, v_weights=hist_b))


def calc_glcm_features(image_8bit):
    """GLCM doku özellikleri (uzaklık 1, açı 0°, 256 seviye, simetrik):
    kontrast, benzemezlik, homojenlik, enerji, korelasyon.
    0 seviyesi çıkarılır; ancak check_and_fix_zero 0'ları 1'e çevirdiği için
    bu adım pratikte bir pikseli dışlamaz."""
    glcm = graycomatrix(image_8bit, distances=[1], angles=[0], levels=256, symmetric=True, normed=False)

    glcm[0, :, :, :] = 0
    glcm[:, 0, :, :] = 0

    glcm_sum = np.sum(glcm)
    if glcm_sum > 0:
        glcm = glcm / glcm_sum
    else:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    contrast = float(graycoprops(glcm, 'contrast')[0, 0])
    dissimilarity = float(graycoprops(glcm, 'dissimilarity')[0, 0])
    homogeneity = float(graycoprops(glcm, 'homogeneity')[0, 0])
    energy = float(graycoprops(glcm, 'energy')[0, 0])
    correlation = float(graycoprops(glcm, 'correlation')[0, 0])
    return contrast, dissimilarity, homogeneity, energy, correlation


def compute_dct_diff(imgA, imgB):
    """Frekans alanı farkı: iki 8-bit görüntünün 2B DCT katsayılarının
    ortalama mutlak farkı."""
    dct_A = cv2.dct(np.float32(imgA))
    dct_B = cv2.dct(np.float32(imgB))
    return float(np.mean(np.abs(dct_A - dct_B)))


def bresenham_line_algorithm(x0, y0, x1, y1):
    """İki piksel arasındaki doğru üzerindeki tamsayı koordinatları
    Bresenham algoritmasıyla üretir."""
    points = []
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    err = dx - dy
    while True:
        points.append((x0, y0))
        if x0 == x1 and y0 == y1: break
        e2 = 2 * err
        if e2 > -dy: err -= dy; x0 += sx
        if e2 < dx:  err += dx; y0 += sy
    return points


def compute_bresenham_zeta(roi_8bit, sample_fraction=0.05, seed=42):
    """Bresenham Zeta: uzamsal düzensizlik ölçüsü.
    Rastgele (sabit tohum = 42) seçilen nokta çiftleri arasındaki doğrular
    boyunca şiddet profili çıkarılır; profilin, uç noktaları birleştiren
    doğrusal enterpolasyondan ortalama mutlak sapması hesaplanır. Zeta bu
    sapmaların ortalamasıdır (varyans değil).
    Doğru sayısı: piksellerin %5'i kadar, en az 100 (üst sınır yok)."""
    np.random.seed(seed)
    non_zero_pixels = np.argwhere(roi_8bit > 0)
    total_valid = len(non_zero_pixels)
    if total_valid < 10: return 0.0

    num_samples = max(100, int(total_valid * sample_fraction))
    n_needed = num_samples * 2
    replace = n_needed > total_valid
    sampled_indices = np.random.choice(total_valid, n_needed, replace=replace)
    sampled_pixels = non_zero_pixels[sampled_indices]

    diffs = []
    for i in range(0, len(sampled_pixels) - 1, 2):
        y0, x0 = sampled_pixels[i]
        y1, x1 = sampled_pixels[i + 1]
        if x0 == x1 and y0 == y1: continue

        line = bresenham_line_algorithm(x0, y0, x1, y1)
        intensities = [roi_8bit[y, x] for x, y in line if 0 <= y < roi_8bit.shape[0] and 0 <= x < roi_8bit.shape[1]]
        if len(intensities) > 1:
            ideal = np.interp(np.arange(len(intensities)), [0, len(intensities) - 1], [intensities[0], intensities[-1]])
            diffs.append(np.mean(np.abs(np.array(intensities) - ideal)))
    return float(np.mean(diffs)) if diffs else 0.0


# =============================================================================
# GÖRÜNTÜ İŞLEME
# =============================================================================

def apply_binning(img_8bit, bin_size=BIN_FACTOR):
    """Blok ortalamasıyla binning (2×2); sonuç 8-bit'e yuvarlanmadan kesilir."""
    h, w = img_8bit.shape
    new_h, new_w = h // bin_size, w // bin_size
    binned = img_8bit[:new_h * bin_size, :new_w * bin_size].reshape(new_h, bin_size, new_w, bin_size).mean(axis=(1, 3))
    return np.clip(binned, 0, 255).astype(np.uint8)


def extract_analyte_map(img_bgr, param_name):
    """Analite göre kanal seçimi (3×3 medyan filtre sonrası):
    oksi/deoksi → gri ton, NADH → mavi, FAD → (yeşil + mavi) / 2."""
    if param_name in ['oksi', 'deoksi']:
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blurred_gray = cv2.medianBlur(img_gray, 3)
        return blurred_gray.astype(np.float32)

    blurred_bgr = cv2.medianBlur(img_bgr, 3)
    B, G, R = cv2.split(blurred_bgr)
    B, G = B.astype(np.float32), G.astype(np.float32)

    if param_name == 'nadh':
        return B
    if param_name == 'fad':
        return (G + B) / 2.0
    return B


def check_and_fix_zero(channel_map, label=""):
    """Kalite kontrol ve sıfır düzeltmesi.
    - 0 piksel oranı %99'u aşarsa ROI dışlanır (None döner).
    - Aksi halde 0 pikseller ondalıklı haritada EPSILON'a (1e-6), 8-bit
      haritada 1'e çevrilir (bölme ve log işlemleri tanımsız kalmasın diye).
    Döndürür: (ondalıklı harita, 8-bit harita, sıfır oranı)."""
    zero_ratio = (channel_map == 0).sum() / channel_map.size
    if zero_ratio > ZERO_RATIO_THRESHOLD:
        if label:
            print(f"  ⚠️  BLACKLIST: {label} — sıfır oranı: {zero_ratio:.1%} > eşik {ZERO_RATIO_THRESHOLD:.0%}")
        return None, None, zero_ratio

    fixed_float = np.where(channel_map == 0, EPSILON, channel_map).astype(np.float32)
    fixed_uint8 = np.where(channel_map == 0, 1, channel_map).clip(0, 255).astype(np.uint8)
    return fixed_float, fixed_uint8, zero_ratio


# =============================================================================
# KARŞILAŞTIRMA
# =============================================================================

def compare_analyte_maps(mapA_float, mapA_u8, mapB_float, mapB_u8, param_name):
    """İki zaman noktasının aynı ROI görüntüsünü karşılaştırır ve tüm
    metrikleri sözlük olarak döndürür. NADH/FAD için önce 2×2 binning
    uygulanır. Maskeleme yoktur: ROI'nin tüm pikselleri kullanılır."""
    mapA_processed = mapA_u8
    mapB_processed = mapB_u8

    if param_name in ['nadh', 'fad']:
        # 8-bit ve ondalıklı haritalara aynı 2×2 binning
        mapA_binned = apply_binning(mapA_processed)
        mapB_binned = apply_binning(mapB_processed)

        h, w = mapA_float.shape
        new_h, new_w = h // BIN_FACTOR, w // BIN_FACTOR
        mapA_float_rs = mapA_float[:new_h * BIN_FACTOR, :new_w * BIN_FACTOR].reshape(new_h, BIN_FACTOR, new_w,
                                                                                     BIN_FACTOR).mean(axis=(1, 3))
        mapB_float_rs = mapB_float[:new_h * BIN_FACTOR, :new_w * BIN_FACTOR].reshape(new_h, BIN_FACTOR, new_w,
                                                                                     BIN_FACTOR).mean(axis=(1, 3))
    else:
        mapA_binned = mapA_processed
        mapB_binned = mapB_processed
        mapA_float_rs = mapA_float
        mapB_float_rs = mapB_float

    # Piksel düzeyi metrikler için ondalıklı, histogram/MI için 8-bit düz diziler
    valid_A = mapA_float_rs.flatten().astype(np.float64)
    valid_B = mapB_float_rs.flatten().astype(np.float64)
    valid_A_8bit = mapA_binned.flatten()
    valid_B_8bit = mapB_binned.flatten()

    if len(valid_A) < 2:
        return None

    p_hist = build_histogram_pdf(valid_A_8bit)
    q_hist = build_histogram_pdf(valid_B_8bit)

    # Piksel düzeyi metrikler
    mse = float(np.mean((valid_A - valid_B) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(valid_A - valid_B)))
    psnr = float(20 * np.log10(255.0 / np.sqrt(mse))) if mse > 0 else float('inf')

    ssim_val = float(ssim(mapA_binned, mapB_binned, data_range=255))
    euc_dist = float(euclidean(valid_A, valid_B))
    bray_dist = float(braycurtis(valid_A + 1e-10, valid_B + 1e-10))
    # NCC: sabit görüntüde (SS = 0) korelasyon tanımsız olduğu için 0 yazılır
    ncc_score = float(np.corrcoef(valid_A, valid_B)[0, 1]) if np.std(valid_A) > 0 and np.std(valid_B) > 0 else 0.0

    # Algısal özet (perceptual hash) farkı: Hamming uzaklığı
    hashA = imagehash.phash(Image.fromarray(mapA_binned))
    hashB = imagehash.phash(Image.fromarray(mapB_binned))
    phash_diff = int(hashA - hashB)

    # Bilgi kuramı ve dağılım metrikleri
    kl_pq = calc_kl_divergence(p_hist, q_hist)
    kl_qp = calc_kl_divergence(q_hist, p_hist)
    js_div = calc_js_divergence(p_hist, q_hist)
    wasser_dist = calc_wasserstein_histogram(valid_A, valid_B)
    mi_score = calc_mutual_information(valid_A_8bit, valid_B_8bit)
    nmi_score = calc_nmi(mi_score, valid_A_8bit, valid_B_8bit)
    cos_sim = float(1 - cosine(valid_A + 1e-10, valid_B + 1e-10))

    # Jaccard: iki görüntü de A'nın ortalamasına göre ikili hale getirilir
    threshold = float(np.mean(valid_A))
    jaccard_idx = float(1 - jaccard((valid_A > threshold).astype(int), (valid_B > threshold).astype(int)))

    # Frekans alanı ve algısal metrikler
    dct_diff = compute_dct_diff(mapA_binned, mapB_binned)
    fsim_val = fsim_calculator(mapA_binned, mapB_binned)
    gmsd_val = gmsd_calculator(mapA_binned, mapB_binned)

    # Doku metrikleri: her görüntü ayrı, mutlak fark yazılır
    contA, dissA, homA, enerA, corrA = calc_glcm_features(mapA_binned)
    contB, dissB, homB, enerB, corrB = calc_glcm_features(mapB_binned)

    zetaA = compute_bresenham_zeta(mapA_binned)
    zetaB = compute_bresenham_zeta(mapB_binned)

    return {
        "GLCM homogeneity Diff": abs(homA - homB),
        "Bresenham Zeta Diff": abs(zetaA - zetaB),
        "Cosine Similarity": cos_sim,
        "SSIM": ssim_val,
        "RMSE": rmse,
        "GMSD": gmsd_val,
        "Mutual Information": mi_score,
        "NMI": nmi_score,
        "NCC (Correlation)": ncc_score,
        "Jensen–Shannon": js_div,
        "Wasserstein": wasser_dist,
        "KL(P||Q)": kl_pq,
        "KL(Q||P)": kl_qp,
        "Jaccard Index": jaccard_idx,
        "DCT Diff": dct_diff,
        "FSIM": fsim_val,
        "GLCM contrast Diff": abs(contA - contB),
        "GLCM dissimilarity Diff": abs(dissA - dissB),
        "GLCM energy Diff": abs(enerA - enerB),
        "GLCM correlation Diff": abs(corrA - corrB),
        "MAE": mae,
        "PSNR": psnr,
        "Euclidean": euc_dist,
        "Bray-Curtis": bray_dist,
        "pHash Difference": phash_diff,
    }


# =============================================================================
# DOSYA DÜZENLEME VE PARALEL İŞLEM
# =============================================================================

def organize_filenames(directory):
    """Klasördeki .png dosyalarını ad desenine göre iç içe sözlüğe yerleştirir:
    organized_files[hayvan][analit][zaman][roi] = dosya_adı.
    Desene uymayan dosyalar sessizce atlanır."""
    organized_files = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    pattern = re.compile(
        r'^(?P<group>irp\d*|ir\d*|p\d*|kontrol\d*)_(?:(?P<param1>nadh|fad|oksi|deoksi)_t(?P<time1>[012])|t(?P<time2>[012])_(?P<param2>nadh|fad|oksi|deoksi))_ROI(?P<roi>\d+)\.png$',
        re.IGNORECASE
    )
    for filename in os.listdir(directory):
        if filename.lower().endswith(IMAGE_EXTENSION):
            match = pattern.search(filename)
            if match:
                g = match.group('group')
                p = (match.group('param1') or match.group('param2')).lower()
                t = int(match.group('time1') or match.group('time2'))
                r = int(match.group('roi'))
                organized_files[g][p].setdefault(t, {})[r] = filename
    return organized_files


def worker_process_comparison(task_args):
    """Tek bir karşılaştırma görevi (hayvan × analit × zaman çifti × ROI).
    Görüntüleri okur, kanalı seçer, kalite kontrol uygular ve metrikleri
    hesaplar. Dışlanan ya da okunamayan durumlarda None döner."""
    (directory, group_subject, param, t1, t2, roi, timepoints_data) = task_args
    fname_A = timepoints_data[t1][roi]
    fname_B = timepoints_data[t2][roi]

    imgA_bgr = cv2.imread(os.path.join(directory, fname_A), cv2.IMREAD_COLOR)
    imgB_bgr = cv2.imread(os.path.join(directory, fname_B), cv2.IMREAD_COLOR)
    if imgA_bgr is None or imgB_bgr is None: return None

    mapA = extract_analyte_map(imgA_bgr, param)
    mapB = extract_analyte_map(imgB_bgr, param)

    label_A = f"{group_subject} | {param} | t{t1} | ROI{roi}"
    label_B = f"{group_subject} | {param} | t{t2} | ROI{roi}"

    mapA_float, mapA_u8, zero_A = check_and_fix_zero(mapA, label=label_A)
    mapB_float, mapB_u8, zero_B = check_and_fix_zero(mapB, label=label_B)

    if mapA_float is None or mapB_float is None:
        return None

    metrics = compare_analyte_maps(mapA_float, mapA_u8, mapB_float, mapB_u8, param)

    if metrics:
        # Grup adı: hayvan kimliğinin baştaki harfleri ('irp3' → 'irp')
        group_match = re.match(r"([a-zA-Z]+)", group_subject)
        group_name = group_match.group(1).lower() if group_match else group_subject

        return {
            "Group": group_name,
            "Subject": group_subject,
            "Parameter": param,
            "Timepoint Comparison": f"t{t1} vs t{t2}",
            # ROI numarası ve sıfır oranları çıktıya yazılmaz
            **metrics
        }
    return None


def analyze_within_subject_change(organized_files, directory):
    """Her hayvan × analit × zaman çifti için iki zaman noktasında da bulunan
    ROI'ler eşleştirilir (aynı ROI numarası) ve görevler paralel çalıştırılır."""
    all_tasks = []
    for g_sub, params in organized_files.items():
        for param, times in params.items():
            for t1, t2 in TIMEPOINT_PAIRS:
                if t1 in times and t2 in times:
                    for roi in set(times[t1].keys()) & set(times[t2].keys()):
                        all_tasks.append((directory, g_sub, param, t1, t2, roi, times))

    results = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for res in tqdm(executor.map(worker_process_comparison, all_tasks), total=len(all_tasks), desc="Processing"):
            if res:
                results.append(res)
    return results


def data_aggregation(df_raw, directory, output_file_path):
    """ROI düzeyindeki sonuçların her hayvan × zaman çifti için ortalamasını
    alır ve her analiti ayrı sayfaya yazar. İlk sayfa ('RAW_DATA') ROI
    düzeyindeki tüm sonuçlardır; istatistik betiği bu sayfayı atlar."""
    print("\n--- Veri Ortalamaları Alınıyor ---")
    avg_sheets = {}
    group_order = ['ir', 'irp', 'kontrol', 'p']

    for param in df_raw['Parameter'].unique():
        df = df_raw[df_raw['Parameter'] == param].copy()

        # Hayvan ortalaması: aynı hayvan ve zaman çiftindeki ROI'lerin ortalaması
        avg_df = df.groupby(['Group', 'Subject', 'Timepoint Comparison'], as_index=False).mean(numeric_only=True)

        # Sıralama: zaman çifti → grup → hayvan numarası
        avg_df['Timepoint Comparison'] = pd.Categorical(
            avg_df['Timepoint Comparison'],
            categories=['t0 vs t1', 't0 vs t2', 't1 vs t2'], ordered=True
        )
        avg_df['Group'] = pd.Categorical(
            avg_df['Group'],
            categories=group_order, ordered=True
        )

        # Hayvan numarasının sayısal sıralanması için (ir2, ir10'dan önce gelsin)
        avg_df['SubjNum'] = avg_df['Subject'].apply(
            lambda x: int(re.findall(r'\d+', x)[0]) if re.findall(r'\d+', x) else 0)

        avg_df = avg_df.sort_values(['Timepoint Comparison', 'Group', 'SubjNum'])
        avg_df = avg_df.drop(columns=['SubjNum'])

        # Ortalamalar 6 ondalığa yuvarlanır
        avg_df = avg_df.round(6)

        avg_sheets[param] = avg_df

    out_path = os.path.join(directory, output_file_path)
    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        df_raw.to_excel(writer, sheet_name='RAW_DATA', index=False)
        for s_name, avg_df in avg_sheets.items():
            avg_df.to_excel(writer, sheet_name=s_name, index=False)
    print(f"✅ Sonuçlar kaydedildi: '{out_path}'")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    directory = r"VERI_KLASORU"   # ROI .png dosyalarının bulunduğu klasör

    organized_files = organize_filenames(directory)

    results = analyze_within_subject_change(organized_files, directory)
    results_df = pd.DataFrame(results)

    # ROI düzeyindeki tüm değerler 6 ondalığa yuvarlanır
    results_df = results_df.round(6)

    # Dışlanan (kalite kontrolden geçemeyen) karşılaştırma sayısı
    total_tasks_approx = sum(
        len(set(times[t1].keys()) & set(times[t2].keys()))
        for params in organized_files.values()
        for times in params.values()
        for t1, t2 in TIMEPOINT_PAIRS
        if t1 in times and t2 in times
    )
    blacklisted = total_tasks_approx - len(results_df)
    print(
        f"\n📊 Toplam karşılaştırma: {total_tasks_approx}  |  Blacklist nedeniyle atlanan: {blacklisted}  |  İşlenen: {len(results_df)}")

    # ROI düzeyindeki sonuçlar
    raw_path = os.path.join(directory, 'fluoro_metrikler_ROI.xlsx')
    results_df.to_excel(raw_path, index=False)

    # Hayvan ortalamaları (istatistik betiğinin girdisi)
    data_aggregation(results_df, directory, 'fluoro_metrikler_ortalama.xlsx')
    print("\n--- Pipeline Başarıyla Tamamlandı ---")
