# -*- coding: utf-8 -*-
"""
===============================================================================
 ORR VE StO2 HARİTALARININ ÜRETİLMESİ (GOGS ROI GÖRÜNTÜLERİNDEN)
===============================================================================

 AMAÇ
   Her hayvan ve zaman noktası (t0, t1, t2) için ROI görüntülerinden piksel
   düzeyinde iki harita üretilir. Bu haritalar ORR_StO2_matrix_comparisons.py
   ile zaman noktaları arasında karşılaştırılır.

   1. StO2 haritası  = I_oksi / (I_oksi + I_deoksi)
      I_oksi ve I_deoksi, oksi ve deoksi filtreli görüntülerin gri tonlu
      ham yansıma şiddetleridir. Kalibre edilmiş HbO₂/dHb derişimi
      KULLANILMAZ; harita şiddet tabanlı bir oksijenlenme indeksidir.
      Doğal çözünürlükte hesaplanır (binning yok).

   2. ORR haritası   = FAD / (FAD + NADH + ε)
      NADH = mavi kanal, FAD = (yeşil + mavi) / 2. Ham floresans şiddetleri
      kullanılır (kalibrasyon ve zemin çıkarma yok). Sinyal/gürültü oranını
      artırmak için 2×2 piksel binning uygulanır.

 ÖN İŞLEM
   - Her görüntüye 3×3 medyan filtre uygulanır.
   - Aynı hayvan/zaman/analit için birden fazla ROI dosyası varsa piksel
     piksel ortalaması alınır (ROI'lerin aynı boyutta olması gerekir).

 GEÇERLİ PİKSEL MASKESİ
   StO2 : I_oksi ve I_deoksi > 3,0 ve ikisi de < 250 (doygunluk sınırı)
   ORR  : (FAD > 0,1 ya da NADH > 0,1) ve ikisi de < 250
   Maske dışındaki pikseller haritaya 0 olarak yazılır (NaN DEĞİL).
   Karşılaştırma betiği geçersiz pikselleri NaN ile tanıdığı için bu 0
   değerli pikseller sonraki adımda doku pikseli gibi işlenir.

 GİRDİ
   Ayarlar bölümündeki klasör. Dosya adı biçimi:
     <hayvan>_<tN>_<analit>_ROI<n>.<uzantı>   (analit: nadh, fad, oksi, deoksi)

 ÇIKTI (çıktı klasörüne, her hayvan × zaman noktası için)
   <hayvan>_<tN>_StO2_map.npy / _visual.png
   <hayvan>_<tN>_ORR_map.npy  / _visual.png
   <hayvan>_<tN>_NADH_map.npy / _visual.png   (maskelenmiş, binning'li)
   <hayvan>_<tN>_FAD_map.npy  / _visual.png   (maskelenmiş, binning'li)
   .npy: ondalıklı ham matris; _visual.png: yalnız görsel kontrol için
   min–maks ölçeklenmiş 8-bit önizleme.

 GEREKSİNİMLER
   opencv-python, numpy
===============================================================================
"""

import cv2
import numpy as np
import os

# --- 1. AYARLAR ---
ham_goruntu_yolu = r"VERI_KLASORU"   # ROI görüntülerinin bulunduğu klasör
cikti_yolu = r"CIKTI_KLASORU"        # haritaların yazılacağı klasör
BIN_FACTOR = 2                       # NADH/FAD için binning katsayısı (2 → 2×2)

if not os.path.exists(cikti_yolu):
    os.makedirs(cikti_yolu)


def matrix_saver(matrix, name):
    """Matrisi .npy olarak (tam hassasiyet) ve min–maks ölçeklenmiş 8-bit
    .png önizleme olarak kaydeder. Analizde .npy dosyaları kullanılır."""
    np.save(os.path.join(cikti_yolu, f"{name}.npy"), matrix)
    norm_img = cv2.normalize(matrix, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(os.path.join(cikti_yolu, f"{name}_visual.png"), norm_img)


def apply_binning(matrix, bin_size=BIN_FACTOR):
    """Blok ortalamasıyla binning: bin_size × bin_size komşu piksellerin
    ortalaması alınır, çözünürlük bin_size kat düşer. Kenarda bin_size'a
    bölünmeyen satır/sütunlar atılır."""
    h, w = matrix.shape
    new_h = h // bin_size
    new_w = w // bin_size
    binned_matrix = matrix[:new_h * bin_size, :new_w * bin_size].reshape(new_h, bin_size, new_w, bin_size).mean(
        axis=(1, 3))
    return binned_matrix


# --- 2. FONKSİYONLAR ---
# NADH ve FAD fonksiyonlarında binning varsayılan olarak açıktır.
def get_average_matrix_nadh(path, prefix, all_files, binning=True):
    """NADH matrisi: 3×3 medyan filtre sonrası mavi kanal (BGR'de indeks 0).
    Aynı önekli tüm ROI dosyalarının piksel ortalaması döner; dosya yoksa None."""
    target_files = [f for f in all_files if f.startswith(f"{prefix}_nadh_ROI")]
    if not target_files: return None
    matrices = []
    for f in target_files:
        img = cv2.imread(os.path.join(path, f), cv2.IMREAD_COLOR)
        if img is not None:
            blurred = cv2.medianBlur(img, 3)
            nadh_ch = blurred[:, :, 0].astype(float)
            # Koşullu binning
            if binning:
                nadh_ch = apply_binning(nadh_ch)
            matrices.append(nadh_ch)
    return np.mean(matrices, axis=0) if matrices else None


def get_average_matrix_fad(path, prefix, all_files, binning=True):
    """FAD matrisi: 3×3 medyan filtre sonrası (yeşil + mavi) / 2.
    Aynı önekli tüm ROI dosyalarının piksel ortalaması döner; dosya yoksa None."""
    target_files = [f for f in all_files if f.startswith(f"{prefix}_fad_ROI")]
    if not target_files: return None
    matrices = []
    for f in target_files:
        img = cv2.imread(os.path.join(path, f), cv2.IMREAD_COLOR)
        if img is not None:
            blurred = cv2.medianBlur(img, 3)
            fad_ch = (blurred[:, :, 1].astype(float) + blurred[:, :, 0].astype(float)) / 2.0
            # Koşullu binning
            if binning:
                fad_ch = apply_binning(fad_ch)
            matrices.append(fad_ch)
    return np.mean(matrices, axis=0) if matrices else None


# Oksi/deoksi fonksiyonunda binning varsayılan olarak kapalıdır (StO2 doğal çözünürlükte).
def get_average_matrix_grayscale(path, prefix, keyword, all_files, binning=False):
    """Oksi ve deoksi görüntüleri gri tonlu okunur (OpenCV: 0,299R + 0,587G +
    0,114B), 3×3 medyan filtre uygulanır. Aynı önekli ROI'lerin piksel
    ortalaması döner; dosya yoksa None."""
    target_files = [f for f in all_files if f.startswith(f"{prefix}_{keyword}_ROI")]
    if not target_files: return None
    matrices = []

    for f in target_files:
        img = cv2.imread(os.path.join(path, f), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            blurred = cv2.medianBlur(img, 3)
            ch_float = blurred.astype(float)

            # Koşullu binning
            if binning:
                ch_float = apply_binning(ch_float)

            matrices.append(ch_float)

    return np.mean(matrices, axis=0) if matrices else None


# --- 3. ANA DÖNGÜ ---
all_files = os.listdir(ham_goruntu_yolu)
# Hayvan kimliği: dosya adında ilk '_t'den önceki kısım (ör. 'irp3_t1_...' → 'irp3')
subjects = sorted(list(set([f.split('_t')[0] for f in all_files if '_t' in f])))

THRESHOLD_ORR = 0.1      # floresans kanalları için alt şiddet eşiği
THRESHOLD_STO2 = 3.0     # yansıma kanalları için alt şiddet eşiği
UPPER_THRESHOLD = 250.0  # doygun (aşırı pozlanmış) pikselleri dışlayan üst eşik

for subj in subjects:
    for tp in ['t0', 't1', 't2']:
        prefix = f"{subj}_{tp}"

        # =================================================================
        # --- StO2 HESABI (binning yok, doğal çözünürlük) ---
        # =================================================================
        hbo2_avg = get_average_matrix_grayscale(ham_goruntu_yolu, prefix, "oksi", all_files, binning=False)
        dhb_avg = get_average_matrix_grayscale(ham_goruntu_yolu, prefix, "deoksi", all_files, binning=False)

        if hbo2_avg is not None and dhb_avg is not None:
            # Geçerli piksel: iki görüntü de alt eşiğin üstünde ve doygun değil
            valid_mask_sto2 = (
                    (hbo2_avg > THRESHOLD_STO2) &
                    (dhb_avg > THRESHOLD_STO2) &
                    (hbo2_avg < UPPER_THRESHOLD) &
                    (dhb_avg < UPPER_THRESHOLD)
            )
            # StO2 = I_oksi / (I_oksi + I_deoksi); maske dışı pikseller 0 kalır
            denom_sto2 = hbo2_avg + dhb_avg
            sto2 = np.zeros_like(hbo2_avg)
            np.divide(hbo2_avg, denom_sto2, out=sto2, where=valid_mask_sto2)
            matrix_saver(sto2, f"{prefix}_StO2_map")

        # =================================================================
        # --- ORR HESABI (2×2 binning) ---
        # =================================================================
        fad_avg = get_average_matrix_fad(ham_goruntu_yolu, prefix, all_files, binning=True)
        nadh_avg = get_average_matrix_nadh(ham_goruntu_yolu, prefix, all_files, binning=True)

        if fad_avg is not None and nadh_avg is not None:
            # Geçerli piksel: FAD ya da NADH alt eşiğin üstünde, ikisi de doygun değil
            valid_mask_orr = (
                    ((fad_avg > THRESHOLD_ORR) | (nadh_avg > THRESHOLD_ORR)) &
                    (fad_avg < UPPER_THRESHOLD) &
                    (nadh_avg < UPPER_THRESHOLD)
            )

            # Maske dışı pikseller 0'a çekilir
            nadh_safe = np.zeros_like(nadh_avg)
            fad_safe = np.zeros_like(fad_avg)

            nadh_safe[valid_mask_orr] = nadh_avg[valid_mask_orr]
            fad_safe[valid_mask_orr] = fad_avg[valid_mask_orr]

            # ORR = FAD / (FAD + NADH + ε); ε sıfıra bölmeyi önler
            epsilon = 1e-8
            denom_orr = fad_safe + nadh_safe + epsilon

            orr = np.zeros_like(fad_safe)
            np.divide(fad_safe, denom_orr, out=orr, where=valid_mask_orr)

            matrix_saver(orr, f"{prefix}_ORR_map")
            matrix_saver(nadh_safe, f"{prefix}_NADH_map")
            matrix_saver(fad_safe, f"{prefix}_FAD_map")

print("✅ Analiz Tamamlandı: StO2 orijinal boyutta, ORR haritaları ise 2x2 Binning ile kaydedildi.")
