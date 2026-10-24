# -*- coding: utf-8 -*-
"""
===============================================================================
 TERMAL SICAKLIK MATRİSLERİNİN ZAMAN NOKTALARI ARASINDA KARŞILAŞTIRILMASI
===============================================================================

 AMAÇ
   Thermal_RGB_to_Temperature.py ile elde edilen ROI sıcaklık matrisleri
   (.npy, °C) her hayvan için zaman noktası çiftleri arasında (t0–t1,
   t0–t2, t1–t2) karşılaştırılır. Sonuçlar thermal_stat_analysis.py ile
   gruplar arasında test edilir.

 ÖN İŞLEM
   1. .npy matrislerdeki NaN (arka plan) 0'a çevrilir. Sıcaklıklar 0 °C'nin
      üzerinde olduğu için 0 değeri arka plan anlamına gelir. (.png/.jpg
      girdi verilirse gri ton okunur.)
   2. Hayvan bazında 8-bit ölçekleme: aynı hayvanın tüm zaman noktalarındaki
      0'dan büyük piksellerin ortak en küçük ve en büyük değeri bulunur;
      her zaman noktası bu ortak aralıkla 0–255'e ölçeklenir. Böylece
      zaman noktaları arasındaki mutlak sıcaklık farkı 8-bit görüntüde
      korunur. Arka plan 0 kalır. (Ortak en küçük değerdeki pikseller de 0'a
      düşer.)
   3. İki matris farklı boyuttaysa ikincisi birincinin boyutuna yeniden
      örneklenir (doğrusal enterpolasyon). Görüntü hizalama yapılmaz.
   4. Piksel düzeyi metrikler için ortak maske: iki zaman noktasında da
      0'dan büyük pikseller. Bu betikte arka plan gerçekten dışlanır.

 HESAPLANAN METRİKLER (her çift için)
   Sıcaklık değerleri (°C, ortak maske) üzerinden:
     RMSE, MAE, PSNR (veri aralığı = çiftin ortak sıcaklık aralığı),
     Öklid, Bray-Curtis, kosinüs benzerliği,
     Jaccard indeksi (iki matris de iki zaman noktasının birleşik
     ortalamasıyla ikili hale getirilir),
     Wasserstein uzaklığı (256 kutulu histogram),
     KL(P‖Q), KL(Q‖P), Jensen-Shannon ıraksaması (her matrisin kendi
     min–maks aralığında 256 kutulu histogramı)
   8-bit görüntü üzerinden:
     SSIM (pencere ≤ 7, tek sayı), pHash farkı, FSIM ve GMSD (piq kuruluysa),
     karşılıklı bilgi (MI; ortak maskedeki 8-bit değerler, 256×256 kutu)
   NMI = 2·MI / (H(A) + H(B)); MI 8-bit değerlerden, H(A) ve H(B) ise
     sıcaklık değerlerinin histogramlarından hesaplanır.
   DCT farkı: tüm sıcaklık matrisinin (arka plan 0 dahil) 2B DCT
     katsayılarının ortalama mutlak farkı.
   Doku: GLCM (uzaklık 1, açı 0°, 256 seviye; 0 seviyesi = arka plan
     çıkarılır) kontrast, benzemezlik, homojenlik, enerji, korelasyon —
     her iki zaman noktasının ham değerleri ve mutlak farkları.
   Bresenham Zeta: her zaman noktası için ayrı hesaplanır (ham değerler
     ve mutlak fark yazılır). Rastgele (tohum 42) nokta çiftleri arasındaki
     doğrular boyunca şiddetin doğrusal enterpolasyondan ortalama mutlak
     sapması; doğru sayısı piksellerin %5'i kadar, en az 100, en fazla 2000.

 GİRDİ
   Ayarlar bölümündeki klasörde her hayvan ve zaman noktası için bir dosya.
   Ad biçimi: [IMG_<n>_]<grup><n>..._T<0|1|2>....npy
   ('iskemi' ile başlayan adlar IR grubuna atanır.)

 ÇIKTI
   Tek Excel dosyası; her satır hayvan × zaman çifti. Zaman çiftine göre
   sıralanır.

 GEREKSİNİMLER
   numpy, pandas, opencv-python, scikit-image, scipy, imagehash, pillow,
   openpyxl; isteğe bağlı: torch, piq (FSIM/GMSD için)
===============================================================================
"""

import os
import cv2
import numpy as np
import pandas as pd
import re
from skimage.metrics import structural_similarity as ssim
from scipy.spatial.distance import euclidean, braycurtis, cosine, jaccard
from scipy.stats import entropy, wasserstein_distance
from scipy.spatial.distance import jensenshannon
from skimage.feature import graycomatrix, graycoprops
import imagehash
from PIL import Image
from collections import defaultdict

# --- GPU / PIQ KÜTÜPHANELERİ ---
# torch ve piq kurulu değilse FSIM ve GMSD NaN olarak yazılır.
try:
    import torch
    from piq import fsim as fsim_calc
    from piq import gmsd as gmsd_calc

    HAS_PIQ = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch aktif. Hesaplamalar şununla yapılacak: {device}")
except ImportError:
    HAS_PIQ = False
    print("UYARI: 'piq' veya 'torch' kütüphaneleri bulunamadı. FSIM ve GMSD atlanacak.")

# =============================================================================
# AYARLAR
# =============================================================================
directory = r"VERI_KLASORU"   # sıcaklık matrislerinin (.npy) bulunduğu klasör
output_excel = os.path.join(directory, 'termal_karsilastirma_sonuclari.xlsx')

BASE_GROUPS = ['irp', 'ir', 'kontrol', 'p']  # sıra önemli: 'irp', 'ir'den önce denenir
TIMEPOINT_PAIRS = [('0', '1'), ('0', '2'), ('1', '2')]
HIST_BINS = 256

# =============================================================================
# YARDIMCI FONKSİYONLAR
# =============================================================================

def get_base_group(group_subject):
    """Hayvan kimliğinden grubu belirler ('irp3' → 'irp', 'iskemi2' → 'ir').
    Tanınmazsa 'unknown' döner."""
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


def load_and_prepare_image(filepath):
    """.npy sıcaklık matrisini okur ve NaN'ları 0 yapar (arka plan).
    Görüntü dosyası verilirse gri ton okunur."""
    if filepath.lower().endswith('.npy'):
        mat = np.load(filepath)
        mat = np.nan_to_num(mat, nan=0.0)
        return mat
    else:
        img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Dosya okunamadı: {filepath}")
        return img.astype(float)


def subject_scale_to_8bit(raw_matrices):
    """Hayvan bazında 8-bit ölçekleme. Aynı hayvanın tüm zaman noktalarındaki
    0'dan büyük piksellerin ortak min–maks değeriyle her matris 0–255'e
    ölçeklenir; arka plan (0) 0 kalır. Tüm pikseller aynı değerdeyse doku
    128'e atanır. Döndürür: {zaman: 8-bit görüntü}."""
    valid_pixels = [m[m > 0] for m in raw_matrices.values() if np.any(m > 0)]

    if not valid_pixels:  # tüm görüntüler boşsa
        return {t: np.zeros_like(m, dtype=np.uint8) for t, m in raw_matrices.items()}

    subject_min = min(v.min() for v in valid_pixels)
    subject_max = max(v.max() for v in valid_pixels)

    img8_dict = {}
    for t, mat in raw_matrices.items():
        if subject_max == subject_min:
            img8_dict[t] = np.where(mat > 0, 128, 0).astype(np.uint8)
        else:
            scaled = np.zeros_like(mat, dtype=np.float32)
            mask = mat > 0
            scaled[mask] = ((mat[mask] - subject_min) / (subject_max - subject_min)) * 255.0
            img8_dict[t] = np.clip(scaled, 0, 255).astype(np.uint8)
    return img8_dict


def build_histogram_pdf(flat_array, bins=HIST_BINS):
    """Dizinin kendi min–maks aralığında 256 kutulu olasılık dağılımı;
    sıfır kutulara 1e-10 eklenir."""
    if len(flat_array) == 0: return np.zeros(bins) + 1e-10
    hist, _ = np.histogram(flat_array, bins=bins, range=(flat_array.min(), flat_array.max()))
    hist = hist.astype(float) + 1e-10
    hist /= hist.sum()
    return hist


def calc_mutual_information(valid_A, valid_B, bins=HIST_BINS):
    """Ortak 2B histogramdan (256×256 kutu, verinin kendi aralığında)
    karşılıklı bilgi: MI = Σ p(a,b) · ln[ p(a,b) / (p(a)·p(b)) ]"""
    hist_2d, _, _ = np.histogram2d(valid_A, valid_B, bins=bins)
    hist_2d = hist_2d.astype(float) + 1e-10
    pxy = hist_2d / hist_2d.sum()
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    mi = np.sum(pxy * np.log(pxy / (px * py)))
    return float(mi)


def calc_nmi(mi, valid_A, valid_B):
    """NMI = 2·MI / (H(A) + H(B)). Bu betikte H(A) ve H(B), MI'nin aksine
    8-bit değerlerden değil sıcaklık değerlerinden hesaplanır."""
    p_hist_a = build_histogram_pdf(valid_A)
    p_hist_b = build_histogram_pdf(valid_B)
    hA = float(entropy(p_hist_a))
    hB = float(entropy(p_hist_b))
    denom = hA + hB
    return float(2.0 * mi / denom) if denom > 0 else 0.0


def calc_wasserstein_histogram(valid_A, valid_B, bins=HIST_BINS):
    """Wasserstein (Earth Mover's) uzaklığı: ortak [min, maks] aralığında
    256 kutulu histogramlar üzerinden (birim: °C)."""
    if len(valid_A) == 0 or len(valid_B) == 0: return np.nan
    val_min = min(valid_A.min(), valid_B.min())
    val_max = max(valid_A.max(), valid_B.max())
    hist_a, edges = np.histogram(valid_A, bins=bins, range=(val_min, val_max))
    hist_b, _ = np.histogram(valid_B, bins=bins, range=(val_min, val_max))
    hist_a = hist_a.astype(float) + 1e-10
    hist_b = hist_b.astype(float) + 1e-10
    hist_a /= hist_a.sum()
    hist_b /= hist_b.sum()
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    return float(wasserstein_distance(bin_centers, bin_centers, u_weights=hist_a, v_weights=hist_b))


def calc_glcm_features(image_8bit):
    """GLCM doku özellikleri (uzaklık 1, açı 0°, 256 seviye, simetrik).
    0 seviyesi (arka plan) çıkarılır. Hesaplanamazsa NaN döner."""
    glcm = graycomatrix(image_8bit, distances=[1], angles=[0], levels=256, symmetric=True, normed=False)

    glcm[0, :, :, :] = 0
    glcm[:, 0, :, :] = 0

    glcm_sum = np.sum(glcm)
    if glcm_sum > 0:
        glcm = glcm / glcm_sum
    else:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    contrast = float(graycoprops(glcm, 'contrast')[0, 0])
    dissimilarity = float(graycoprops(glcm, 'dissimilarity')[0, 0])
    homogeneity = float(graycoprops(glcm, 'homogeneity')[0, 0])
    energy = float(graycoprops(glcm, 'energy')[0, 0])
    correlation = float(graycoprops(glcm, 'correlation')[0, 0])
    return contrast, dissimilarity, homogeneity, energy, correlation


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


def compute_bresenham_zeta_adaptive(roi_8bit, sample_fraction=0.05, seed=42):
    """Bresenham Zeta: 0'dan büyük piksellerden rastgele (tohum 42) seçilen
    nokta çiftleri arasındaki doğrular boyunca şiddetin, uç noktaları
    birleştiren doğrusal enterpolasyondan ortalama mutlak sapması; bu
    sapmaların ortalaması döner. Doğru sayısı: piksellerin %5'i, en az 100,
    en fazla 2000. 10'dan az geçerli piksel varsa NaN."""
    np.random.seed(seed)
    non_zero_pixels = np.argwhere(roi_8bit > 0)
    total_valid = len(non_zero_pixels)

    if total_valid < 10:
        return np.nan

    num_samples = min(2000, max(100, int(total_valid * sample_fraction)))
    n_needed = num_samples * 2
    replace = n_needed > total_valid

    sampled_indices = np.random.choice(total_valid, n_needed, replace=replace)
    sampled_pixels = non_zero_pixels[sampled_indices]

    diffs = []
    for i in range(0, len(sampled_pixels) - 1, 2):
        y0, x0 = int(sampled_pixels[i][0]), int(sampled_pixels[i][1])
        y1, x1 = int(sampled_pixels[i + 1][0]), int(sampled_pixels[i + 1][1])

        if x0 == x1 and y0 == y1: continue

        line = bresenham_line_algorithm(x0, y0, x1, y1)

        # Doğru boyunca şiddetler (doğru, arka plan piksellerinden de geçebilir)
        intensities = [roi_8bit[y, x] for x, y in line]

        if len(intensities) > 1:
            ideal = np.interp(np.arange(len(intensities)), [0, len(intensities) - 1], [intensities[0], intensities[-1]])
            diffs.append(np.mean(np.abs(np.array(intensities) - ideal)))

    return float(np.mean(diffs)) if diffs else np.nan


def organize_filenames(folder):
    """Dosyaları hayvan ve zaman noktasına göre gruplar:
    organized[hayvan][zaman] = dosya_adı. Aynı hayvan/zaman için birden
    fazla dosya varsa sonuncusu kullanılır."""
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


# =============================================================================
# ANA DÖNGÜ
# =============================================================================
print("Adım 1: Klasör taranıyor ve Zırhlı Termal analiz başlıyor...")
organized_files = organize_filenames(directory)
results = []

for subj, time_files in organized_files.items():
    group = get_base_group(subj)

    # Hayvanın tüm zaman noktalarının sıcaklık matrisleri
    raw_matrices = {}
    for t in ['0', '1', '2']:
        if t in time_files:
            f_path = os.path.join(directory, time_files[t])
            try:
                raw_matrices[t] = load_and_prepare_image(f_path)
            except FileNotFoundError as e:
                pass

    if not raw_matrices:
        continue

    # Hayvan bazında ortak aralıkla 8-bit ölçekleme
    img8_dict = subject_scale_to_8bit(raw_matrices)

    # Zeta her zaman noktası için bir kez hesaplanır
    zeta_values = {}
    for t in ['0', '1', '2']:
        zeta_values[t] = compute_bresenham_zeta_adaptive(img8_dict[t]) if t in img8_dict else np.nan

    for t1, t2 in TIMEPOINT_PAIRS:
        if t1 not in raw_matrices or t2 not in raw_matrices:
            continue

        matA = raw_matrices[t1]
        matB = raw_matrices[t2]
        imgA_8bit = img8_dict[t1]
        imgB_8bit = img8_dict[t2]

        # Boyutlar farklıysa B, A'nın boyutuna yeniden örneklenir
        if matA.shape != matB.shape:
            matB = cv2.resize(matB, (matA.shape[1], matA.shape[0]), interpolation=cv2.INTER_LINEAR)
            imgB_8bit = cv2.resize(imgB_8bit, (imgA_8bit.shape[1], imgA_8bit.shape[0]), interpolation=cv2.INTER_LINEAR)

        matA_flat = matA.flatten().astype(float)
        matB_flat = matB.flatten().astype(float)

        # Ortak maske: iki zaman noktasında da arka plan olmayan pikseller
        common_mask = (matA_flat > 0) & (matB_flat > 0)
        valid_A = matA_flat[common_mask]
        valid_B = matB_flat[common_mask]

        if len(valid_A) < 2:
            continue

        # Sıcaklık değerlerinin olasılık dağılımları (KL ve JS için)
        p_hist = build_histogram_pdf(valid_A)
        q_hist = build_histogram_pdf(valid_B)

        # Piksel düzeyi metrikler (°C)
        mse = float(np.mean((valid_A - valid_B) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(valid_A - valid_B)))

        # PSNR: veri aralığı = çiftteki en yüksek − en düşük sıcaklık
        data_range = float(max(valid_A.max(), valid_B.max()) - min(valid_A.min(), valid_B.min()))
        psnr = float(20 * np.log10(data_range / np.sqrt(mse))) if mse > 0 and data_range > 0 else float('inf')

        # SSIM: pencere boyutu küçük ROI'ye uyarlanır (≤ 7, tek sayı)
        min_dim = min(imgA_8bit.shape[0], imgA_8bit.shape[1])
        if min_dim >= 3:
            win_size = min(7, min_dim)
            if win_size % 2 == 0: win_size -= 1
            ssim_val = float(ssim(imgA_8bit, imgB_8bit, data_range=255, win_size=win_size))
        else:
            ssim_val = np.nan

        euc_dist = float(euclidean(valid_A, valid_B))
        bray_dist = float(braycurtis(valid_A + 1e-10, valid_B + 1e-10))

        # Algısal özet (perceptual hash) farkı: Hamming uzaklığı
        hashA = imagehash.phash(Image.fromarray(imgA_8bit))
        hashB = imagehash.phash(Image.fromarray(imgB_8bit))
        phash_diff = int(hashA - hashB)

        # Dağılım metrikleri
        kl_pq = float(entropy(p_hist, q_hist))
        kl_qp = float(entropy(q_hist, p_hist))
        js_div = float(jensenshannon(p_hist, q_hist) ** 2)  # JS uzaklığının karesi
        wasser_dist = calc_wasserstein_histogram(valid_A, valid_B)

        # MI ortak maskedeki 8-bit değerlerden
        valid_A_8bit = imgA_8bit.flatten()[common_mask]
        valid_B_8bit = imgB_8bit.flatten()[common_mask]

        mi_score = calc_mutual_information(valid_A_8bit, valid_B_8bit)
        nmi_score = calc_nmi(mi_score, valid_A, valid_B)

        cos_sim = float(1 - cosine(valid_A + 1e-10, valid_B + 1e-10))

        # Jaccard: eşik, iki zaman noktasının birleşik ortalaması
        combined_threshold = float(np.mean(np.concatenate([valid_A, valid_B])))
        maskA = (valid_A >= combined_threshold).astype(int)
        maskB = (valid_B >= combined_threshold).astype(int)
        if np.sum(maskA) == 0 and np.sum(maskB) == 0:
            jaccard_idx = 1.0
        elif np.sum(maskA) == 0 or np.sum(maskB) == 0:
            jaccard_idx = 0.0
        else:
            jaccard_idx = float(1 - jaccard(maskA, maskB))

        # DCT farkı: tüm matris (arka plan 0 dahil)
        dctA = cv2.dct(np.float32(matA))
        dctB = cv2.dct(np.float32(matB))
        dct_diff = float(np.mean(np.abs(dctA - dctB)))

        # FSIM ve GMSD (8-bit görüntü, 0–1 aralığına bölünerek)
        fsim_score, gmsd_score = np.nan, np.nan
        if HAS_PIQ:
            try:
                tA = torch.tensor(imgA_8bit / 255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                tB = torch.tensor(imgB_8bit / 255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                fsim_score = float(fsim_calc(tA, tB, chromatic=False, data_range=1.0).item())
                gmsd_score = float(gmsd_calc(tA, tB, data_range=1.0).item())
            except Exception:
                pass

        # Doku metrikleri
        contA, dissA, homA, enerA, corrA = calc_glcm_features(imgA_8bit)
        contB, dissB, homB, enerB, corrB = calc_glcm_features(imgB_8bit)

        zetaA = zeta_values.get(t1, np.nan)
        zetaB = zeta_values.get(t2, np.nan)
        zeta_diff = abs(zetaA - zetaB) if pd.notna(zetaA) and pd.notna(zetaB) else np.nan

        res_dict = {
            'Group_Subject': subj,
            'Group': group,
            'Timepoint Comparison': f"t{t1} vs t{t2}",
            'SSIM': ssim_val,
            'RMSE': rmse,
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
            'GLCM contrast Diff': abs(contA - contB) if pd.notna(contA) and pd.notna(contB) else np.nan,
            'GLCM dissimilarity Diff': abs(dissA - dissB) if pd.notna(dissA) and pd.notna(dissB) else np.nan,
            'GLCM homogeneity Diff': abs(homA - homB) if pd.notna(homA) and pd.notna(homB) else np.nan,
            'GLCM energy Diff': abs(enerA - enerB) if pd.notna(enerA) and pd.notna(enerB) else np.nan,
            'GLCM correlation Diff': abs(corrA - corrB) if pd.notna(corrA) and pd.notna(corrB) else np.nan,
            'MAE': mae,
            'PSNR': psnr,
            'Euclidean': euc_dist,
            'Bray-Curtis': bray_dist,
            'pHash Difference': phash_diff,
        }
        results.append(res_dict)

# =============================================================================
# EXCEL'E KAYDETME
# =============================================================================
if results:
    print(f"\nAdım 2: {len(results)} satır sonuç Excel'e yazılıyor...")
    df = pd.DataFrame(results)

    # Zaman çiftine göre sıralama
    df = df.sort_values(by='Timepoint Comparison')

    # Sütun sırası
    column_order = [
        'Group_Subject', 'Group', 'Timepoint Comparison',
        'SSIM', 'RMSE',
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
        'MAE', 'PSNR', 'Euclidean', 'Bray-Curtis', 'pHash Difference'
    ]

    column_order = [c for c in column_order if c in df.columns]
    df = df[column_order]
    df.to_excel(output_excel, index=False)
    print(f"\n✅ MASTER TERMAL ANALİZ TAMAMLANDI! Sonuçlar kaydedildi:\n   {output_excel}")
else:
    print("\nUYARI: Eşleşen hiçbir dosya çifti bulunamadı. Klasör yolunu ve dosya isimlerini kontrol et.")
