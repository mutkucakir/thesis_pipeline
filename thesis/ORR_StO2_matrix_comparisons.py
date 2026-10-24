# -*- coding: utf-8 -*-
"""
===============================================================================
 ORR VE StO2 HARİTALARININ ZAMAN NOKTALARI ARASINDA KARŞILAŞTIRILMASI
===============================================================================

 AMAÇ
   ORR_StO2_Matrix_Maker.py'nin ürettiği .npy haritaları her hayvan için
   zaman noktası çiftleri arasında (t0–t1, t0–t2, t1–t2) karşılaştırılır.
   Her çift için piksel, yapı, bilgi kuramı, frekans ve doku temelli
   benzerlik/fark metrikleri hesaplanır. Sonuçlar matrix_stat_analysis.py
   ile gruplar arasında test edilir.

 ÖN İŞLEM
   1. Haritalar [0, 1] aralığına kırpılır (StO2 ve ORR zaten bu aralıktadır).
   2. Geçerli piksel maskesi NaN olmayan piksellerin kesişimidir.
   3. 8-bit dönüşüm: geçerli pikseller round(x·254) + 1 ile [1, 255]
      aralığına taşınır; NaN pikseller 0 kalır.

   ÖNEMLİ NOT: Matrix_Maker geçersiz pikselleri NaN değil 0 olarak yazar.
   Bu nedenle pratikte bütün pikseller "geçerli" sayılır:
     - Aşağıdaki doku oranı kontrolü (%5) hiçbir zaman uyarı vermez.
     - Maske dışı (0 değerli) pikseller 8-bit'te 1 seviyesine taşınır ve
       GLCM, Zeta, histogram tabanlı metriklerde doku pikseli olarak yer alır.
     - GLCM'de 0 seviyesinin çıkarılması bu veride bir pikseli dışlamaz.
   Tez sonuçları bu davranışla elde edilmiştir.

 HESAPLANAN METRİKLER (her çift için)
   Piksel düzeyi (ondalıklı [0,1] değerler üzerinden):
     RMSE, MAE, PSNR (veri aralığı 1,0), Öklid uzaklığı, Bray-Curtis,
     kosinüs benzerliği, NCC (Pearson korelasyonu),
     Jaccard indeksi (iki harita da A'nın ortalamasıyla ikili hale getirilir)
   Yapısal / algısal (8-bit görüntü üzerinden):
     SSIM, pHash farkı, FSIM ve GMSD (piq kuruluysa; ondalıklı harita ile)
   Bilgi kuramı (8-bit, 1–255 aralığı, 254 kutu):
     KL(P‖Q), KL(Q‖P), Jensen-Shannon ıraksaması (JS uzaklığının karesi),
     karşılıklı bilgi (MI, doğal logaritma),
     NMI = 2·MI / (H(A) + H(B))  — iki marjinal entropinin toplamıyla
     normalize edilir.
   Dağılım:
     Wasserstein uzaklığı (ondalıklı değerlerin 256 kutulu histogramından)
   Frekans:
     DCT farkı = |DCT(A) − DCT(B)| ortalaması
   Doku (her harita için ayrı hesaplanıp mutlak farkı alınır):
     GLCM kontrast, benzemezlik, homojenlik, enerji, korelasyon farkları
     (uzaklık 1 piksel, açı 0°, 256 seviye)
     Bresenham Zeta farkı (ayrıntı: compute_bresenham_zeta_adaptive)

 GİRDİ
   Ayarlar bölümündeki klasörde: <hayvan>_<tN>_<StO2|ORR>_map.npy

 ÇIKTI
   Tek Excel dosyası; her satır hayvan × parametre × zaman çifti.
   Grup sırası: ir, irp, kontrol, p. Değerler 6 ondalığa yuvarlanır.

 GEREKSİNİMLER
   numpy, pandas, opencv-python, scikit-image, scipy, imagehash, pillow,
   openpyxl; isteğe bağlı: torch, piq (FSIM/GMSD için)
===============================================================================
"""

import os
import re
import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim
from scipy.spatial.distance import euclidean, braycurtis, cosine, jaccard
from scipy.stats import entropy, wasserstein_distance
from scipy.spatial.distance import jensenshannon
from skimage.feature import graycomatrix, graycoprops
import imagehash
from PIL import Image

# --- PIQ KÜTÜPHANELERİ (SADECE CPU) ---
# torch ve piq kurulu değilse FSIM ve GMSD NaN olarak yazılır.
try:
    import torch
    from piq import fsim as fsim_calc
    from piq import gmsd as gmsd_calc

    HAS_PIQ = True
    device = torch.device("cpu")
    print("PyTorch aktif. FSIM ve GMSD hesaplamaları CPU üzerinden yapılacak.")
except ImportError:
    HAS_PIQ = False
    print("UYARI: 'piq' veya 'torch' kütüphaneleri bulunamadı. FSIM ve GMSD atlanacak.")

# =============================================================================
# AYARLAR
# =============================================================================
directory = r"VERI_KLASORU"   # .npy haritalarının bulunduğu klasör
output_excel = os.path.join(directory, 'ORR_StO2_karsilastirma_sonuclari.xlsx')

PARAMS = ['StO2', 'ORR']
TIMEPOINT_PAIRS = [('t0', 't1'), ('t0', 't2'), ('t1', 't2')]
HIST_BINS = 256

# =============================================================================
# YARDIMCI FONKSİYONLAR
# =============================================================================

def load_matrix(filepath):
    """.npy haritasını yükler."""
    return np.load(filepath)


def smart_normalize(mat, param_name):
    """Haritayı [0, 1] aralığına kırpar. StO2 ve ORR zaten bu aralıkta
    üretildiği için bu adım yalnız güvenlik amaçlıdır (ölçekleme yapılmaz)."""
    return np.clip(mat, 0.0, 1.0)


def parse_group(subj):
    """Hayvan kimliğindeki rakamları atarak grup adını döndürür ('irp3' → 'irp')."""
    return ''.join([i for i in subj if not i.isdigit()])


def build_histogram_pdf(flat_array, bins=HIST_BINS - 1, val_range=(1, 255)):
    """8-bit değerlerden [1, 255] aralığında 254 kutulu olasılık dağılımı
    üretir. Sıfır olasılıklı kutulara 1e-10 eklenir (log(0) olmasın diye)."""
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
    """Jensen-Shannon ıraksaması. scipy JS uzaklığını (karekök) verdiği için
    karesi alınır."""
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
    """Normalize karşılıklı bilgi: NMI = 2·MI / (H(A) + H(B)).
    H(A) ve H(B) iki görüntünün marjinal entropileridir; değer 0–1 arasındadır."""
    if len(valid_A_8bit) == 0: return 0.0
    p_hist_a = build_histogram_pdf(valid_A_8bit)
    p_hist_b = build_histogram_pdf(valid_B_8bit)
    hA = float(entropy(p_hist_a))
    hB = float(entropy(p_hist_b))
    denom = hA + hB
    return float(2.0 * mi / denom) if denom > 0 else 0.0


def calc_wasserstein_histogram(flat_a, flat_b, bins=HIST_BINS):
    """İki haritanın değer dağılımları arasındaki Wasserstein (Earth Mover's)
    uzaklığı. Değerler ortak [min, maks] aralığında 256 kutulu histograma
    dönüştürülür; uzaklık kutu merkezleri üzerinden hesaplanır."""
    if len(flat_a) == 0 or len(flat_b) == 0: return 0.0
    val_min = min(flat_a.min(), flat_b.min())
    val_max = max(flat_a.max(), flat_b.max())

    if val_min == val_max:
        val_max = val_min + 1e-5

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
    0 seviyesini içeren satır/sütunlar sıfırlanır; amaç NaN arka planı
    dışlamaktır. Bu veride 0 seviyesi oluşmadığından (bkz. modül notu)
    pratikte bir şey dışlanmaz."""
    glcm = graycomatrix(image_8bit, distances=[1], angles=[0], levels=256, symmetric=True, normed=False)

    # 0 seviyesi (NaN arka plan) çıkarılır; 1 ve üzeri seviyeler dahil edilir.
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


def bresenham_line_algorithm(x0, y0, x1, y1, max_points=500):
    """İki piksel arasındaki doğru üzerindeki tamsayı koordinatları Bresenham
    algoritmasıyla üretir (en fazla max_points nokta)."""
    points = []
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    err = dx - dy

    while True:
        points.append((x0, y0))
        if x0 == x1 and y0 == y1: break
        if len(points) >= max_points: break

        e2 = 2 * err
        if e2 > -dy: err -= dy; x0 += sx
        if e2 < dx:  err += dx; y0 += sy
    return points


def compute_bresenham_zeta_adaptive(roi_8bit, sample_fraction=0.05, max_lines=500, seed=42):
    """Bresenham Zeta: uzamsal düzensizlik ölçüsü.
    0'dan büyük piksellerden rastgele (sabit tohum = 42) nokta çiftleri
    seçilir; her çift arasındaki doğru boyunca şiddet profili çıkarılır.
    Profilin, iki uç noktayı birleştiren doğrusal enterpolasyondan ortalama
    mutlak sapması hesaplanır; Zeta bu sapmaların ortalamasıdır.
    Örnek sayısı: geçerli piksellerin %5'i (en az 100, en fazla 1000 nokta,
    yani en fazla 500 doğru). Varyans değil, ortalama mutlak sapmadır."""
    np.random.seed(seed)

    # Yalnız 0'dan büyük pikseller örneklenir (bu veride tüm pikseller ≥ 1)
    non_zero_pixels = np.argwhere(roi_8bit > 0)
    total_valid = len(non_zero_pixels)
    if total_valid < 10: return 0.0

    num_samples = max(100, int(total_valid * sample_fraction))
    num_samples = min(num_samples, max_lines * 2)

    n_needed = num_samples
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
# ANA DÖNGÜ
# =============================================================================
print("Adım 1: Klasör taranıyor ve Master Analiz başlıyor...")
all_files = os.listdir(directory)
results = []
# Hayvan kimliği: dosya adında '_t<rakam>_' öncesi kısım
subjects = sorted(list(set([
    re.split(r'_t\d_', f)[0] for f in all_files if f.endswith('.npy') and '_t' in f
])))

for subj in subjects:
    group_name = parse_group(subj).lower()

    for param in PARAMS:
        files = {
            't0': os.path.join(directory, f"{subj}_t0_{param}_map.npy"),
            't1': os.path.join(directory, f"{subj}_t1_{param}_map.npy"),
            't2': os.path.join(directory, f"{subj}_t2_{param}_map.npy"),
        }

        for tp1, tp2 in TIMEPOINT_PAIRS:
            # Çiftin iki haritası da yoksa karşılaştırma atlanır
            if not (os.path.exists(files[tp1]) and os.path.exists(files[tp2])):
                continue

            rawA = load_matrix(files[tp1])
            rawB = load_matrix(files[tp2])

            # --- KALİTE KONTROL ---
            # NaN olmayan piksel oranı %5'in altındaysa uyarı verilir (yalnız
            # uyarı; karşılaştırma yine yapılır). Haritalarda NaN olmadığı için
            # bu kontrol pratikte devreye girmez.
            valid_frac_A = (~np.isnan(rawA)).mean()
            valid_frac_B = (~np.isnan(rawB)).mean()

            if valid_frac_A < 0.05:
                print(f"🛑 UYARI (ARTEFAKT?): {subj} {tp1} {param} dokusu çok az (%{valid_frac_A * 100:.1f} dolu).")
            if valid_frac_B < 0.05:
                print(f"🛑 UYARI (ARTEFAKT?): {subj} {tp2} {param} dokusu çok az (%{valid_frac_B * 100:.1f} dolu).")
            # ------------------------------------

            matA = smart_normalize(rawA, param)
            matB = smart_normalize(rawB, param)

            # İki haritada da NaN olmayan piksellerin kesişimi
            valid_mask = ~np.isnan(matA) & ~np.isnan(matB)

            # 8-bit dönüşüm: geçerli pikseller [1, 255]'e, NaN pikseller 0'da kalır.
            # 0,0 değerli (Maker'da maskelenmiş) pikseller 1 seviyesine düşer.
            imgA_8bit = np.zeros_like(matA, dtype=np.uint8)
            imgB_8bit = np.zeros_like(matB, dtype=np.uint8)

            imgA_8bit[valid_mask] = np.clip(np.round(matA[valid_mask] * 254) + 1, 1, 255).astype(np.uint8)
            imgB_8bit[valid_mask] = np.clip(np.round(matB[valid_mask] * 254) + 1, 1, 255).astype(np.uint8)

            # Piksel düzeyi metrikler için ondalıklı değerler
            valid_A = matA[valid_mask]
            valid_B = matB[valid_mask]

            # Histogram/MI/NMI için 8-bit değerler (1 boyutlu)
            valid_A_8bit = imgA_8bit[valid_mask]
            valid_B_8bit = imgB_8bit[valid_mask]

            if len(valid_A) < 2:
                print(f"⚠️ {subj} {param} {tp1} vs {tp2} için yeterli geçerli doku bulunamadı, atlanıyor.")
                continue

            p_hist = build_histogram_pdf(valid_A_8bit)
            q_hist = build_histogram_pdf(valid_B_8bit)

            # Piksel düzeyi metrikler (ondalıklı, [0, 1])
            mse = float(np.mean((valid_A - valid_B) ** 2))
            rmse = float(np.sqrt(mse))
            mae = float(np.mean(np.abs(valid_A - valid_B)))
            psnr = float(20 * np.log10(1.0 / np.sqrt(mse))) if mse > 0 else float('inf')
            ssim_val = float(ssim(imgA_8bit, imgB_8bit, data_range=255))  # 8-bit görüntünün tamamı
            euc_dist = float(euclidean(valid_A, valid_B))
            bray_dist = float(braycurtis(valid_A + 1e-10, valid_B + 1e-10))
            ncc_score = float(np.corrcoef(valid_A, valid_B)[0, 1])

            # Algısal özet (perceptual hash) farkı: iki 64-bit hash arasındaki Hamming uzaklığı
            hashA = imagehash.phash(Image.fromarray(imgA_8bit))
            hashB = imagehash.phash(Image.fromarray(imgB_8bit))
            phash_diff = int(hashA - hashB)

            # Bilgi kuramı ve dağılım metrikleri
            kl_pq = calc_kl_divergence(p_hist, q_hist)
            kl_qp = calc_kl_divergence(q_hist, p_hist)
            js_div = calc_js_divergence(p_hist, q_hist)
            wasser_dist = calc_wasserstein_histogram(valid_A, valid_B)
            mi_score = calc_mutual_information(valid_A_8bit, valid_B_8bit)
            nmi_score = calc_nmi(mi_score, valid_A_8bit, valid_B_8bit)
            cos_sim = float(1 - cosine(valid_A + 1e-10, valid_B + 1e-10))

            # Jaccard: iki harita da A'nın ortalamasına göre ikili hale getirilir
            threshold = float(np.mean(valid_A))
            jaccard_idx = float(1 - jaccard((valid_A > threshold).astype(int), (valid_B > threshold).astype(int)))

            # Frekans alanı: 2B DCT katsayılarının ortalama mutlak farkı
            dctA = cv2.dct(np.float32(np.nan_to_num(matA, nan=0.0)))
            dctB = cv2.dct(np.float32(np.nan_to_num(matB, nan=0.0)))
            dct_diff = float(np.mean(np.abs(dctA - dctB)))

            # FSIM ve GMSD (piq): yalnız haritada NaN yoksa hesaplanır
            fsim_score, gmsd_score = np.nan, np.nan
            if HAS_PIQ:
                if not (np.isnan(matA).any() or np.isnan(matB).any()):
                    try:
                        tA = torch.tensor(np.nan_to_num(matA, nan=0.0), dtype=torch.float32).unsqueeze(0).unsqueeze(
                            0).to(device)
                        tB = torch.tensor(np.nan_to_num(matB, nan=0.0), dtype=torch.float32).unsqueeze(0).unsqueeze(
                            0).to(device)
                        fsim_score = float(fsim_calc(tA, tB, chromatic=False, data_range=1.0).item())
                        gmsd_score = float(gmsd_calc(tA, tB, data_range=1.0).item())
                    except Exception:
                        pass

            # Doku metrikleri: her harita için ayrı hesaplanır, mutlak farkı yazılır
            zetaA_pair = compute_bresenham_zeta_adaptive(imgA_8bit)
            zetaB_pair = compute_bresenham_zeta_adaptive(imgB_8bit)

            contA, dissA, homA, enerA, corrA = calc_glcm_features(imgA_8bit)
            contB, dissB, homB, enerB, corrB = calc_glcm_features(imgB_8bit)

            res_dict = {
                'Group': group_name,
                'Subject': subj,
                'Parameter': param,
                'Timepoint Comparison': f"{tp1} vs {tp2}",
                'GLCM homogeneity Diff': abs(homA - homB),
                'Bresenham Zeta Diff': abs(zetaA_pair - zetaB_pair),
                'Cosine Similarity': cos_sim,
                'SSIM': ssim_val,
                'RMSE': rmse,
                'GMSD': gmsd_score,
                'Mutual Information': mi_score,
                'NMI': nmi_score,
                'NCC (Correlation)': ncc_score,
                'Jensen–Shannon': js_div,
                'Wasserstein': wasser_dist,
                'KL(P||Q)': kl_pq,
                'KL(Q||P)': kl_qp,
                'Jaccard Index': jaccard_idx,
                'DCT Diff': dct_diff,
                'FSIM': fsim_score,
                'GLCM contrast Diff': abs(contA - contB),
                'GLCM dissimilarity Diff': abs(dissA - dissB),
                'GLCM energy Diff': abs(enerA - enerB),
                'GLCM correlation Diff': abs(corrA - corrB),
                'MAE': mae,
                'PSNR': psnr,
                'Euclidean': euc_dist,
                'Bray-Curtis': bray_dist,
                'pHash Difference': phash_diff,
            }
            results.append(res_dict)

# =============================================================================
# EXCEL'E KAYDETME VE SIRALAMA
# =============================================================================
print(f"\nAdım 2: {len(results)} satır sonuç Excel'e yazılıyor...")
df = pd.DataFrame(results)

# Sık kullanılan metrikler öne alınır, diğerleri arkadan gelir
base_cols = [
    'Group', 'Subject', 'Parameter', 'Timepoint Comparison',
    'GLCM homogeneity Diff', 'Bresenham Zeta Diff', 'Cosine Similarity', 'SSIM', 'RMSE'
]
other_cols = [c for c in df.columns if c not in base_cols]
df = df[base_cols + other_cols]

group_order = ['ir', 'irp', 'kontrol', 'p']
df['Group'] = pd.Categorical(df['Group'], categories=group_order, ordered=True)

df = df.sort_values(by=['Parameter', 'Timepoint Comparison', 'Group', 'Subject'])

# Tüm sayısal değerler 6 ondalığa yuvarlanır
df = df.round(6)

df.to_excel(output_excel, index=False)
print(f"\n✅ MASTER ANALİZ TAMAMLANDI! Sonuçlar kaydedildi:\n   {output_excel}")
print(f"   Toplam satır: {len(df)} | Toplam sütun: {len(df.columns)}")
