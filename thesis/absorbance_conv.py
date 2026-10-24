# -*- coding: utf-8 -*-
"""
===============================================================================
 KALİBRASYON GÖRÜNTÜLERİNDEN SOĞURBANLIK HESABI (Hb STANDARTLARI)
===============================================================================

 AMAÇ
   Farklı derişimlerdeki Hb standart çözeltilerinin GOGS görüntülerinden,
   kör (tampon) görüntüsüne göre soğurbanlık hesaplanır. Çıkan derişim–
   soğurbanlık tablosu Calibration_Validation.py'deki eğriler için kullanılır.

 YÖNTEM
   1. Kör görüntü örnek görüntüyle aynı boyutta değilse yeniden örneklenir.
   2. Örnek ve kör görüntüye 5×5 Gauss filtresi uygulanır.
   3. Piksel bazında soğurbanlık (Beer-Lambert):
        A(x, y) = −log₁₀[ (I_örnek(x, y) + ε) / (I_kör(x, y) + ε) ],  ε = 1e-6
      iki şekilde hesaplanır: yeşil kanal (577 nm filtre görüntüsü için
      kullanılan kanal) ve gri ton.
   4. Görüntünün TÜM pikselleri üzerinden ortalama soğurbanlık alınır
      (ROI ya da maske yoktur).
   NOT: Bu betikte önce piksel soğurbanlıkları hesaplanıp ortalaması
   alınır. Fluoro_Intensity_Calibration.py ise dokuda önce ROI ortalama
   şiddetini alıp sonra −log₁₀(I/I₀) uygular ve I₀ olarak sabit kör
   değerlerini kullanır. Görüntü homojen olduğunda iki yol birbirine çok
   yakın sonuç verir.

 GİRDİ
   - Örnek görüntülerin klasörü (pencereyle seçilir). Dosya adı yalnızca
     derişim değeri olmalıdır (ör. '37.5.png'); sayıya çevrilemeyen adlar
     NaN derişimle yazılır.
   - Kör (tampon) görüntüsü (pencereyle seçilir; aynı klasördeyse analizden
     çıkarılır).

 ÇIKTI (örnek klasörüne)
   abs_conversion.xlsx : derişime göre azalan sırada; her görüntü için yeşil
                         kanal ve gri ton ortalama soğurbanlığı ile örnek ve
                         kör ortalama şiddetleri
   log_absorbance/     : görsel kontrol için soğurbanlık haritaları (.jpg;
                         her harita kendi en büyük değerine göre 0–255'e
                         ölçeklenir, negatif değerler 0'a kırpılır)

 GEREKSİNİMLER
   opencv-python, numpy, pandas, tkinter, openpyxl
===============================================================================
"""

import os
import cv2
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog

# Boş Tkinter ana penceresi gizlenir
root = tk.Tk()
root.withdraw()

# =========================================================================
# --- 1. KLASÖR VE KÖR GÖRÜNTÜ SEÇİMİ ---
# =========================================================================

# Farklı derişimlerdeki örnek görüntülerinin klasörü
directory = filedialog.askdirectory(title="Select Sample Image Directory")
if not directory:
    print("[INFO] No directory selected. Exiting execution.")
    exit()

# Kör (tampon) görüntüsü: I₀
blank_buffer_path = filedialog.askopenfilename(
    title="Select Reference Blank (Buffer) Image",
    filetypes=[("Image Files", "*.jpg;*.png;*.tif;*.jpeg;*.bmp;*.tiff")]
)
if not blank_buffer_path:
    print("[INFO] No reference blank image selected. Exiting execution.")
    exit()

# =========================================================================
# --- 2. AYARLAR ---
# =========================================================================

# Gauss filtresi çekirdeği (tek sayı olmalı); piksel gürültüsünü azaltır
BLUR_KERNEL = (5, 5)

# Sıfıra bölme ve log(0) için küçük sabit
EPSILON = 1e-6

# Kör görüntünün okunması
blank_buffer = cv2.imread(blank_buffer_path)
if blank_buffer is None:
    raise FileNotFoundError(f"Failed to load reference blank image from: {blank_buffer_path}")

# Örnek görüntüler (kör dosyası aynı klasördeyse hariç tutulur)
image_files = [
    os.path.join(directory, f) for f in os.listdir(directory)
    if f.lower().endswith(('.jpg', '.png', '.tif', '.jpeg', '.bmp', '.tiff'))
    and os.path.abspath(os.path.join(directory, f)) != os.path.abspath(blank_buffer_path)
]

# Soğurbanlık haritalarının kaydedileceği alt klasör
output_dir = os.path.join(directory, "log_absorbance")
os.makedirs(output_dir, exist_ok=True)

results = []
print("\n--- Starting Absorbance Extraction & Processing Loop ---\n")

# =========================================================================
# --- 3. TOPLU SOĞURBANLIK HESABI ---
# =========================================================================

for file in image_files:
    image = cv2.imread(file)
    if image is None:
        continue

    # Boyut farklıysa kör görüntü örneğin boyutuna yeniden örneklenir (hizalama değildir)
    if blank_buffer.shape[:2] != image.shape[:2]:
        blank = cv2.resize(blank_buffer, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
    else:
        blank = blank_buffer.copy()

    # ---------------------------------------------------------------------
    # A. Ön işlem: 5×5 Gauss filtresi
    # ---------------------------------------------------------------------
    # Örnek ve kör görüntüye aynı filtre uygulanır
    image = cv2.GaussianBlur(image, BLUR_KERNEL, 0)
    blank = cv2.GaussianBlur(blank, BLUR_KERNEL, 0)

    # ---------------------------------------------------------------------
    # B. Yeşil kanal soğurbanlığı
    # ---------------------------------------------------------------------
    # OpenCV BGR sırasıyla okur; indeks 1 = yeşil kanal
    blank_green = blank[:, :, 1].astype(np.float32)
    sample_green = image[:, :, 1].astype(np.float32)

    # Piksel bazında A = −log₁₀[(I + ε)/(I₀ + ε)], sonra tüm görüntünün ortalaması
    ratio_green = (sample_green + EPSILON) / (blank_green + EPSILON)
    log_absorbance_green = -np.log10(ratio_green)
    mean_log_absorbance_green = np.mean(log_absorbance_green)

    # ---------------------------------------------------------------------
    # C. Gri ton soğurbanlığı (aynı hesap, gri ton görüntüde)
    # ---------------------------------------------------------------------
    blank_gray = cv2.cvtColor(blank, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sample_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)

    ratio_gray = (sample_gray + EPSILON) / (blank_gray + EPSILON)
    log_absorbance_gray = -np.log10(ratio_gray)
    mean_log_absorbance_gray = np.mean(log_absorbance_gray)

    # ---------------------------------------------------------------------
    # D. Derişimin dosya adından okunması ve sonuçların kaydı
    # ---------------------------------------------------------------------
    base_name = os.path.splitext(os.path.basename(file))[0]

    # Dosya adı doğrudan sayı olmalı (ör. '37.5'); değilse NaN
    try:
        concentration = float(base_name)
    except ValueError:
        concentration = np.nan

    results.append({
        "Concentration (uM)": concentration,
        "Mean Absorbance (Green Channel - 577nm)": mean_log_absorbance_green,
        "Mean Absorbance (Grayscale)": mean_log_absorbance_gray,
        "Sample Intensity (Green Channel)": np.mean(sample_green),
        "Blank Intensity (Green Channel)": np.mean(blank_green),
        "Sample Intensity (Grayscale)": np.mean(sample_gray),
        "Blank Intensity (Grayscale)": np.mean(blank_gray)
    })

    # ---------------------------------------------------------------------
    # E. Görsel kontrol için soğurbanlık haritaları
    # ---------------------------------------------------------------------
    # Harita kendi en büyük değerine göre 0–255'e ölçeklenir (yalnız görsel amaçlı)
    absorbance_green_img = np.clip(
        log_absorbance_green * 255.0 / (log_absorbance_green.max() + EPSILON), 0, 255
    ).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, f"{base_name}_green_log_absorbance.jpg"), absorbance_green_img)

    absorbance_gray_img = np.clip(
        log_absorbance_gray * 255.0 / (log_absorbance_gray.max() + EPSILON), 0, 255
    ).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, f"{base_name}_gray_log_absorbance.jpg"), absorbance_gray_img)

# =========================================================================
# --- 4. SIRALAMA VE EXCEL'E YAZMA ---
# =========================================================================

if not results:
    print("[WARNING] No valid sample images were processed.")
else:
    # Derişime göre azalan sırada
    df = pd.DataFrame(results).sort_values("Concentration (uM)", ascending=False)

    output_excel = os.path.join(directory, "abs_conversion.xlsx")
    df.to_excel(output_excel, index=False)
    print(f"\n Processing Completed Successfully. Consolidated calibration data saved to:\n{output_excel}")