# -*- coding: utf-8 -*-
"""
===============================================================================
 ROI ŞİDDET ÖLÇÜMÜ VE KALİBRASYONLA DERİŞİM HESABI (GOGS)
===============================================================================

 AMAÇ
   GOGS ile alınmış ROI görüntülerinden (NADH, FAD, oksi, deoksi filtreleri)
   ortalama şiddet çıkarılır ve kalibrasyon eğrileriyle derişime (µM)
   dönüştürülür.

 YÖNTEM
   1. Ön işlem     : 5×5 Gauss bulanıklaştırma (kalibrasyon ROI'lerine de
                     aynı işlem uygulandığı için açık tutulmalıdır).
   2. Maske        : Yeşil kanalı 0 olan pikseller (ROI dışı siyah alan)
                     dışlanır; tüm analitler için aynı maske kullanılır.
   3. Kanal seçimi : NADH → mavi kanal
                     FAD  → (yeşil + mavi) / 2
                     HbO₂ ve dHb → yeşil kanal (yansıma)
   4. Derişim hesabı (üs yasası, y = a·C^b  ⇒  C = (y/a)^(1/b)):
      ┌──────────────┬──────────────────────────┬─────────┬─────────┬────────┐
      │ Analit       │ y                        │ a       │ b       │ R²     │
      ├──────────────┼──────────────────────────┼─────────┼─────────┼────────┤
      │ HbO₂         │ A = −log₁₀(I / I₀)       │ 0,1156  │ 0,3379  │ 0,9981 │
      │ dHb (SDT)    │ A = −log₁₀(I / I₀)       │ 0,0531  │ 0,5270  │ 0,9886 │
      │ dHb (N₂)     │ A = −log₁₀(I / I₀)       │ 0,1567  │ 0,2830  │ 0,9429 │
      │ FAD          │ I − I_zemin              │ 1,3126  │ 0,9683  │ 0,9869 │
      │ NADH         │ I − I_zemin              │ 0,9251  │ 1,0933  │ 0,9962 │
      └──────────────┴──────────────────────────┴─────────┴─────────┴────────┘
      Hb türleri için y soğurbanlıktır (A_HbO₂, A_dHb); I ROI'nin ortalama
      yeşil kanal şiddeti, I₀ boş (kör) ortamın şiddetidir. Floroforlar için
      y, zemin (kör) şiddeti çıkarılmış net floresans şiddetidir.
      Katsayılar Calibration_Validation.py ile elde edilen eğrilerdir.
   5. Her deoksi ROI'si iki kez hesaplanır: N₂ ve SDT kalibrasyonuyla
      ('deoksi_n2' ve 'deoksi_sodyumdithionite' satırları).
   6. Soğurbanlık ≤ 0 ya da net şiddet ≤ 0 ise derişim 0 olarak yazılır.

 GİRDİ
   ROI görüntülerinin bulunduğu klasör (pencereyle seçilir). Dosya adından
   grup/hayvan, zaman noktası, analit ve ROI numarası okunur; örnek:
     irp3_t1_nadh_roi2.png   ya da   irp3_nadh_t1_roi2.png

 ÇIKTI
   Tek bir Excel dosyası (kayıt yeri pencereyle seçilir). Her satır bir ROI:
   ortalama ve SS ham şiddet, soğurbanlık (yalnız Hb), kalibre derişim (µM)
   ve kullanılan kör şiddeti.

 GEREKSİNİMLER
   opencv-python, numpy, pandas, natsort, tkinter, openpyxl
===============================================================================
"""

import os
import cv2
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog
from natsort import natsorted
import re

# =========================================================================
# --- 1. AYARLAR VE KALİBRASYON PARAMETRELERİ ---
# =========================================================================

# Şiddet çıkarılmadan önce 2B Gauss filtresi uygulanır (piksel gürültüsünü
# azaltır). Kalibrasyon eğrileri Gauss uygulanmış ROI'lerden elde edildiği
# için True kalmalıdır.
APPLY_GAUSSIAN_BLUR = True
BLUR_KERNEL = (5, 5)  # kalibrasyon protokolüyle aynı çekirdek boyutu

# Kör (boş ortam) şiddetleri.
#   Hb türleri : soğurbanlık hesabındaki I₀ değeri
#   NADH / FAD : ROI şiddetinden çıkarılan zemin şiddeti
BLANK_INTENSITIES = {
    'oksi': 239.423,
    'oksi2': 239.423,
    'deoksi_n2': 164.306,
    'deoksi_sodyumdithionite': 250.669,
    'nadh': 5.4889,
    'nadh2': 5.4889,
    'fad': 9.0809,
    'fad2': 9.0809
}

# Eski dosya adlarında geçen analit etiketlerinin standart karşılıkları
TYPE_MAPPING = {
    '577': 'oksi',
    '550': 'deoksi_sodyumdithionite',
    'ndh': 'nadh',
    'nasdh': 'nadh'
}


# =========================================================================
# --- 2. KALİBRASYON MODELLERİ ---
# =========================================================================

def calibrate_value(fluor_type, intensity, absorbance=None):
    """
    Ölçülen değeri üs yasası kalibrasyonuyla derişime (C, µM) çevirir:
        y = a · C^b   ⇒   C = (y / a)^(1 / b)

    Parametreler:
        fluor_type (str): 'oksi', 'deoksi_n2', 'deoksi_sodyumdithionite',
                          'nadh' ya da 'fad'.
        intensity (float): Floroforlar için zemini çıkarılmış net şiddet.
        absorbance (float, isteğe bağlı): Hb türleri için soğurbanlık
                          A = −log₁₀(I / I₀). Verilirse Hb modelleri kullanılır.

    Döndürür:
        float: Derişim (µM). y ≤ 0 ise 0; tanımsız analitte NaN.
    """
    intensity = float(intensity)

    # ---------------------------------------------------------------------
    # A. Hemoglobin türleri (soğurbanlık tabanlı kalibrasyon, üs yasası)
    # ---------------------------------------------------------------------
    if absorbance is not None:
        y_val = absorbance

        # 1. HbO₂: A_HbO₂ = 0,1156 · C^0,3379  ⇒  C = (A / 0,1156)^(1 / 0,3379)
        if fluor_type.lower().startswith('oksi'):
            a = 0.1156
            b = 0.3379

            if y_val <= 0:
                return 0.0

            try:
                x_val = (y_val / a) ** (1.0 / b)
                return max(x_val, 0.0)
            except (ZeroDivisionError, OverflowError, ValueError):
                return 0.0

        # 2. dHb, N₂ ile deoksijenize standart:
        #    A_dHb = 0,1567 · C^0,2830  ⇒  C = (A / 0,1567)^(1 / 0,2830)
        elif fluor_type == 'deoksi_n2':
            a = 0.1567
            b = 0.2830

            if y_val <= 0:
                return 0.0

            try:
                x_val = (y_val / a) ** (1.0 / b)
                return max(x_val, 0.0)
            except (ZeroDivisionError, OverflowError, ValueError):
                return 0.0

        # 3. dHb, sodyum ditiyonit (SDT) ile indirgenmiş standart:
        #    A_dHb = 0,0531 · C^0,5270  ⇒  C = (A / 0,0531)^(1 / 0,5270)
        elif fluor_type == 'deoksi_sodyumdithionite':
            a = 0.0531
            b = 0.5270

            if y_val <= 0:
                return 0.0

            try:
                x_val = (y_val / a) ** (1.0 / b)
                return max(x_val, 0.0)
            except (ZeroDivisionError, OverflowError, ValueError):
                return 0.0

    # ---------------------------------------------------------------------
    # B. Floroforlar: NADH ve FAD (net floresans şiddeti tabanlı, üs yasası)
    # ---------------------------------------------------------------------
    else:
        # FAD: I_net = 1,3126 · C^0,9683
        if fluor_type.lower().startswith('fad'):
            a = 1.3126
            b = 0.9683
            y = intensity
            if y <= 0 or a <= 0 or b == 0:
                return 0.0
            x_val = (y / a) ** (1.0 / b)
            return max(x_val, 0.0)

        # NADH: I_net = 0,9251 · C^1,0933
        elif fluor_type.lower().startswith('nadh'):
            a = 0.9251
            b = 1.0933
            y = intensity
            if y <= 0 or a <= 0 or b == 0:
                return 0.0
            x_val = (y / a) ** (1.0 / b)
            return max(x_val, 0.0)

    return np.nan


# =========================================================================
# --- 3. DOSYA ADINDAN BİLGİ ÇIKARMA ---
# =========================================================================

def parse_filename(filename):
    """
    ROI dosya adından grup/hayvan kimliği, zaman noktası, analit ve ROI
    numarasını düzenli ifadelerle çıkarır. Desenler sırayla denenir:
      1. <grup>_t<zaman>_<analit>_roi<n>
      2. <grup>_<analit>_t<zaman>_roi<n>
      3. <grup>_<analit>_roi<n>            (zaman yoksa T0 kabul edilir)
      4. <grup>_t<zaman>_nadh_roi<n>
      5. nadh_ir<n>_t<zaman>_roi<n>        (eski adlandırma)
    Tüm deoksi türevleri 'deoksi' olarak birleştirilir; N₂/SDT ayrımı
    hesap aşamasında yapılır. Hiçbir desen uymazsa None döner.
    """
    norm_filename = filename.lower().replace('-', '_').replace(',', '_')

    patterns = [
        r'(.+)_t(\d+)_((?:nadh|fad|oksi|deoksi)\d*)_roi(\d+)',
        r'(.+)_((?:nadh|fad|oksi|deoksi)\d*)_t(\d+)_roi(\d+)',
        r'(.+)_((?:nadh|fad|oksi|deoksi)\d*)_roi(\d+)',
        r'(.+)_t(\d+)_nadh_roi(\d+)',
        r'nadh_ir(\d+)_t(\d+)_roi(\d+)'
    ]

    for pattern in patterns:
        match = re.search(pattern, norm_filename)
        if match:
            groups = match.groups()

            if len(groups) == 4:
                if pattern == patterns[0]:
                    group_name, time_point, fluor_type_raw, roi_number = groups
                elif pattern == patterns[1]:
                    group_name, fluor_type_raw, time_point, roi_number = groups
            elif len(groups) == 3:
                if pattern == patterns[2]:
                    group_name, fluor_type_raw, roi_number = groups
                    time_point = '0'
                elif pattern == patterns[3]:
                    group_name, time_point, roi_number = groups
                    fluor_type_raw = 'nadh'
                elif pattern == patterns[4]:
                    group_number, time_point, roi_number = groups
                    group_name = f'ir{group_number}'
                    fluor_type_raw = 'nadh'
            else:
                continue

            time_point_std = f"T{time_point}"
            fluor_type_std = TYPE_MAPPING.get(fluor_type_raw, fluor_type_raw).lower()

            if 'deoksi' in fluor_type_std:
                fluor_type_std = 'deoksi'

            return {
                "group_name": group_name,
                "time_point": time_point_std,
                "fluor_type": fluor_type_std,
                "roi_number": roi_number
            }
    return None


# =========================================================================
# --- 4. KLASÖR VE ÇIKTI DOSYASI SEÇİMİ ---
# =========================================================================

root = tk.Tk()
root.withdraw()  # boş Tkinter ana penceresi gizlenir

# ROI görüntülerinin bulunduğu klasör
roi_folder = filedialog.askdirectory(title="Select Directory Containing ROI Images")
if not roi_folder:
    print("[INFO] No input directory selected. Exiting execution.")
    exit()

# Sonuç Excel dosyasının kaydedileceği yer
output_excel = filedialog.asksaveasfilename(
    title="Save Consolidated Results As Excel",
    defaultextension=".xlsx",
    filetypes=[("Excel Files", "*.xlsx"), ("All Files", "*.*")]
)
if not output_excel:
    print("[INFO] No output file selected. Exiting execution.")
    exit()

results = []
print("\n--- Starting Batch Processing Pipeline ---\n")

# =========================================================================
# --- 5. TOPLU İŞLEM DÖNGÜSÜ (her ROI dosyası için) ---
# =========================================================================

for roi_file in natsorted(os.listdir(roi_folder)):
    if not roi_file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
        continue

    parsed_data = parse_filename(roi_file)

    if not parsed_data:
        print(f"[WARNING] Filename structure not recognized: {roi_file}")
        continue

    group_name = parsed_data['group_name']
    time_point = parsed_data['time_point']
    fluor_type_standard = parsed_data['fluor_type']
    roi_number = parsed_data['roi_number']

    img_path = os.path.join(roi_folder, roi_file)
    img = cv2.imread(img_path)
    if img is None:
        continue

    # Ön işlem: 5×5 Gauss bulanıklaştırma
    if APPLY_GAUSSIAN_BLUR:
        img = cv2.GaussianBlur(img, BLUR_KERNEL, 0)

    # OpenCV görüntüyü BGR sırasıyla okur
    b_channel, g_channel, r_channel = cv2.split(img)

    # Maske: yeşil kanalı 0 olan pikseller (ROI dışı siyah alan) dışlanır.
    # Aynı maske tüm analitlerde kullanılır.
    mask = g_channel > 0
    if np.sum(mask) == 0:
        continue

    # Analite göre kanal seçimi ve ortalama şiddet
    calculated_intensity = 0.0
    mean_val = 0.0
    std_val = 0.0

    if fluor_type_standard.lower() in ['nadh', 'fad']:
        g_pixels = g_channel[mask]
        b_pixels = b_channel[mask]

        if fluor_type_standard.lower() == 'nadh':
            # NADH: mavi kanal
            pixels = b_pixels
        else:
            # FAD: yeşil ve mavi kanalın ortalaması
            pixels = (g_pixels.astype(float) + b_pixels.astype(float)) / 2.0

        mean_val = np.mean(pixels)
        std_val = np.std(pixels)  # popülasyon SS'si (ddof=0)
        calculated_intensity = mean_val

    else:
        # HbO₂ ve dHb: yeşil kanal yansıma şiddeti
        roi_pixels = g_channel[mask]
        mean_val = np.mean(roi_pixels)
        std_val = np.std(roi_pixels)
        calculated_intensity = mean_val

    # ---------------------------------------------------------------------
    # Soğurbanlık ve derişim hesabı
    # ---------------------------------------------------------------------
    absorbance_val = np.nan
    calibrated_val = np.nan

    # Durum A: dHb — aynı ROI hem N₂ hem SDT kalibrasyonuyla hesaplanır
    if fluor_type_standard == 'deoksi':

        # 1. N₂ kalibrasyonu: A = −log₁₀(I / I₀,N₂)
        blank_val_n2 = BLANK_INTENSITIES.get('deoksi_n2', np.nan)
        if blank_val_n2 > 0:
            absorbance_val_n2 = -np.log10(mean_val / blank_val_n2)
            calibrated_val_n2 = calibrate_value('deoksi_n2', mean_val, absorbance_val_n2)
        else:
            absorbance_val_n2 = np.nan
            calibrated_val_n2 = np.nan

        results.append({
            "Group Identifier / Subject ID": group_name,
            "Time Point": time_point,
            "Analyte / Parameter": 'deoksi_n2',
            "ROI Name": f"ROI{roi_number}",
            "Mean Raw Intensity": mean_val,
            "Raw Intensity SD": std_val,
            "Optical Density / Absorbance": absorbance_val_n2,
            "Calibrated Concentration (uM)": calibrated_val_n2,
            "Blank Intensity": blank_val_n2
        })

        # 2. SDT kalibrasyonu: A = −log₁₀(I / I₀,SDT)
        blank_val_sod = BLANK_INTENSITIES.get('deoksi_sodyumdithionite', np.nan)
        if blank_val_sod > 0:
            absorbance_val_sod = -np.log10(mean_val / blank_val_sod)
            calibrated_val_sod = calibrate_value('deoksi_sodyumdithionite', mean_val, absorbance_val_sod)
        else:
            absorbance_val_sod = np.nan
            calibrated_val_sod = np.nan

        results.append({
            "Group Identifier / Subject ID": group_name,
            "Time Point": time_point,
            "Analyte / Parameter": 'deoksi_sodyumdithionite',
            "ROI Name": f"ROI{roi_number}",
            "Mean Raw Intensity": mean_val,
            "Raw Intensity SD": std_val,
            "Optical Density / Absorbance": absorbance_val_sod,
            "Calibrated Concentration (uM)": calibrated_val_sod,
            "Blank Intensity": blank_val_sod
        })

    # Durum B: HbO₂ — A_HbO₂ = −log₁₀(I / I₀) üzerinden derişim
    elif fluor_type_standard.lower().startswith('oksi'):
        blank_val = BLANK_INTENSITIES.get(fluor_type_standard, np.nan)
        if blank_val > 0:
            absorbance_val = -np.log10(mean_val / blank_val)
            calibrated_val = calibrate_value(fluor_type_standard, mean_val, absorbance_val)
        else:
            absorbance_val = np.nan
            calibrated_val = np.nan

        results.append({
            "Group Identifier / Subject ID": group_name,
            "Time Point": time_point,
            "Analyte / Parameter": fluor_type_standard,
            "ROI Name": f"ROI{roi_number}",
            "Mean Raw Intensity": mean_val,
            "Raw Intensity SD": std_val,
            "Optical Density / Absorbance": absorbance_val,
            "Calibrated Concentration (uM)": calibrated_val,
            "Blank Intensity": blank_val
        })

    # Durum C: NADH / FAD — zemini çıkarılmış net şiddet üzerinden derişim
    # (net şiddet negatifse 0'a kırpılır)
    else:
        blank_val = BLANK_INTENSITIES.get(fluor_type_standard, 0)
        normalized_intensity = max(calculated_intensity - blank_val, 0)
        calibrated_val = calibrate_value(fluor_type_standard, normalized_intensity)

        results.append({
            "Group Identifier / Subject ID": group_name,
            "Time Point": time_point,
            "Analyte / Parameter": fluor_type_standard,
            "ROI Name": f"ROI{roi_number}",
            "Mean Raw Intensity": mean_val,
            "Raw Intensity SD": std_val,
            "Optical Density / Absorbance": np.nan,
            "Calibrated Concentration (uM)": calibrated_val,
            "Blank Intensity": blank_val
        })

# =========================================================================
# --- 6. SIRALAMA VE EXCEL'E YAZMA ---
# =========================================================================

if not results:
    print("[WARNING] No valid ROI data were processed.")
else:
    df = pd.DataFrame(results)

    # Sıralama: hayvan → zaman noktası → analit → ROI
    # (ROI adı metin olarak sıralanır: ROI10, ROI2'den önce gelir)
    output_df = df.sort_values(
        by=['Group Identifier / Subject ID', 'Time Point', 'Analyte / Parameter', 'ROI Name']
    )

    output_df.to_excel(output_excel, index=False)
    print(f"\n Process Completed Successfully. Consolidated dataset saved to:\n{output_excel}")
