# -*- coding: utf-8 -*-
"""
===============================================================================
 TERMAL ROI'LERİN RENKTEN SICAKLIĞA (°C) DÖNÜŞTÜRÜLMESİ
===============================================================================

 AMAÇ
   Termal kameranın sözde renkli görüntülerinden kesilen ROI'lerde her
   piksel, görüntünün kendi renk skalası (colorbar) kullanılarak sıcaklık
   değerine (°C) çevrilir. Sonuç sıcaklık matrisleri therm_comp.py ile
   karşılaştırılır.

 YÖNTEM
   1. Renk skalasının kesilmesi: Tam görüntüden sabit koordinatlarda
      (satır 58–252, sütun 225–234; 240×320 görüntü için) renk skalası
      kesilir.
   2. Palet: Skala 256 satıra yeniden örneklenir (doğrusal enterpolasyon)
      ve her satıra doğrusal bir sıcaklık atanır: en üst satır T_maks,
      en alt satır T_min. T_min ve T_maks her görüntü için Excel
      tablosundan okunur (kamera ekranında görünen skala sınırları).
   3. Eşleştirme: ROI'deki her piksel (BGR toplamı > 0 olanlar), BGR
      uzayında Öklid uzaklığı en küçük olan palet rengine atanır ve o
      rengin sıcaklığını alır. Siyah (0,0,0) pikseller NaN bırakılır.
   4. ROI özet istatistikleri piksel sıcaklıklarından hesaplanır:
      ortalama, en küçük, en büyük, SS (popülasyon, ddof=0).
   Sıcaklık çözünürlüğü (T_maks − T_min) / 255'tir.

 GİRDİ (ayarlar bölümündeki ana klasörde)
   thermal_t_min_t_max_list_template.xlsx : 'roiname', 'Imagename',
                                            'T_min', 'T_max' sütunları
                                            (ROI dosyası → tam görüntü ve
                                            skala sınırları eşlemesi)
   thermal_img/  : tam termal görüntüler (renk skalası buradan alınır)
   roioutput/    : Thermal_ROI_Select.py ile kesilmiş ROI'ler

 ÇIKTI (thermal_outputs_iii/ klasörüne, her ROI için)
   <roi>.npy            : piksel sıcaklık matrisi (°C, arka plan NaN)
   <roi>.txt            : aynı matris, metin (2 ondalık)
   <roi>_heatmap.png    : görsel kontrol için ısı haritası
   <görüntü>_colorbar_crop.png : kesilen renk skalası (kontrol için)
   ver_summary.xlsx     : ROI başına T_mean, T_min, T_max, T_std

 GEREKSİNİMLER
   opencv-python, numpy, pandas, matplotlib, openpyxl
===============================================================================
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==== KLASÖRLER ====
base_dir = r"VERI_KLASORU"   # termal analiz ana klasörü
excel_path = os.path.join(base_dir, "thermal_t_min_t_max_list_template.xlsx")
thermal_img_dir = os.path.join(base_dir, "thermal_img")
roi_dir = os.path.join(base_dir, "roioutput")
output_dir = os.path.join(base_dir, "thermal_outputs_iii")
os.makedirs(output_dir, exist_ok=True)

# ==== RENK SKALASI KOORDİNATLARI (240×320 görüntü için sabit) ====
# (y1, y2, x1, x2): satır 58–252, sütun 225–234
colorbar_coords = (58, 252, 225, 234)

def extract_colorbar(img, full_img_path):
    """Tam görüntüden renk skalasını keser ve kontrol için kaydeder.
    Koordinatlar görüntü sınırını aşarsa sınıra kırpılır."""
    y1, y2, x1, x2 = colorbar_coords
    h, w, _ = img.shape
    y1 = max(0, y1)
    y2 = min(h, y2)
    x1 = max(0, x1)
    x2 = min(w, x2)

    cropped_colorbar = img[y1:y2, x1:x2]

    print(f"Cropped colorbar dimensions: {cropped_colorbar.shape}")
    if cropped_colorbar.size == 0:
        print("[ERROR] Cropped colorbar is empty. Coordinates might be wrong.")

    base_name = os.path.splitext(os.path.basename(full_img_path))[0]
    output_path = os.path.join(output_dir, f"{base_name}_colorbar_crop.png")
    cv2.imwrite(output_path, cropped_colorbar)
    print(f"Saved colorbar crop to: {output_path}")

    return cropped_colorbar


def build_colormap(colorbar_img, t_min, t_max):
    """Renk skalasını 256 satırlık palete dönüştürür ve her satıra
    doğrusal sıcaklık atar (üst = T_maks, alt = T_min).
    Döndürür: (256×3 BGR renkler, 256 sıcaklık değeri)."""
    if colorbar_img.size == 0:
        return None, None
    # Skala 1 sütun × 256 satıra yeniden örneklenir
    bar = cv2.resize(colorbar_img, (1, 256), interpolation=cv2.INTER_LINEAR)
    colors = bar[:, 0, :]

    # Sıcaklık ekseni ters: skalanın üstü en sıcak
    temps = np.linspace(t_max, t_min, 256)

    print(f"Palette T_max color (BGR): {colors[0].astype(int)}")
    print(f"Palette T_min color (BGR): {colors[-1].astype(int)}")

    return colors, temps


def match_temp(roi_img, colors, temps):
    """Her ROI pikselini en yakın palet rengine (BGR Öklid uzaklığı) eşler.
    Siyah (BGR toplamı 0) pikseller dışlanır ve NaN kalır.
    Döndürür: (sıcaklık matrisi, geçerli piksel maskesi)."""
    if colors is None or temps is None:
        return None, None

    valid_pixels_mask = np.sum(roi_img, axis=2) > 0
    valid_pixels = roi_img[valid_pixels_mask]

    if valid_pixels.size == 0:
        return np.array([]), valid_pixels_mask

    # Yalnız kontrol çıktısı için: ROI ortalama renginin karşılığı.
    # Bu değer sonuçlara yazılmaz; sonuçlar piksel bazlı eşleştirmeden gelir.
    avg_roi_color = np.mean(valid_pixels, axis=0).astype(float)

    dists = np.linalg.norm(avg_roi_color - colors, axis=1)
    nearest_idx = np.argmin(dists)
    matched_temp = temps[nearest_idx]

    print(f"Average ROI BGR color: {avg_roi_color.astype(int)}")
    print(f"Closest palette color (BGR): {colors[nearest_idx].astype(int)}")
    print(f"Matched Temperature: {matched_temp:.2f}°C")

    # Piksel bazlı eşleştirme: (N piksel × 1 × 3) − (1 × 256 × 3) uzaklıkları
    valid_pixels_reshaped = valid_pixels.reshape(-1, 3).astype(float)
    colors = colors.astype(float)
    dists_full = np.linalg.norm(valid_pixels_reshaped[:, None, :] - colors[None, :, :], axis=2)
    nearest_idx_full = np.argmin(dists_full, axis=1)
    temp_vals = temps[nearest_idx_full]

    temp_map = np.full(roi_img.shape[:2], np.nan)
    temp_map[valid_pixels_mask] = temp_vals

    return temp_map, valid_pixels_mask


# ==== SKALA SINIRLARI TABLOSU ====
# ROI dosya adı (küçük harf) → (tam görüntü adı, T_min, T_maks)
temp_df = pd.read_excel(excel_path)
temp_dict = {
    str(row["roiname"]).lower(): (str(row["Imagename"]), row["T_min"], row["T_max"])
    for _, row in temp_df.iterrows()
}

summary_rows = []

# ==== ANA DÖNGÜ (her ROI dosyası için) ====
for roi_file in os.listdir(roi_dir):
    if not roi_file.lower().endswith((".bmp", ".png", ".jpg")):
        continue

    # Tabloda karşılığı olmayan ROI atlanır
    roi_file_key = roi_file.lower()
    if roi_file_key not in temp_dict:
        print(f"[WARN] No T_min/T_max entry for ROI {roi_file}, skipping...")
        continue

    base_name, t_min, t_max = temp_dict[roi_file_key]

    full_img_path = os.path.join(thermal_img_dir, base_name)
    full_img = cv2.imread(full_img_path)
    if full_img is None:
        print(f"[ERROR] Could not load {full_img_path}")
        continue

    # Renk skalası tam görüntüden alınır ve palete çevrilir
    colorbar_img = extract_colorbar(full_img, full_img_path)
    colors, temps = build_colormap(colorbar_img, t_min, t_max)

    if colors is None:
        print(f"[ERROR] Could not extract valid colorbar from {full_img_path}")
        continue

    roi_path = os.path.join(roi_dir, roi_file)
    roi_img = cv2.imread(roi_path)
    if roi_img is None:
        print(f"[ERROR] Could not load ROI {roi_path}")
        continue

    temp_map, valid_pixels_mask = match_temp(roi_img, colors, temps)

    if temp_map is None:
        print(f"[ERROR] Could not generate temperature map for {roi_file}")
        continue

    valid_temps = temp_map[valid_pixels_mask]

    # Geçerli piksel yoksa özet satırı NaN yazılır
    if valid_temps.size == 0:
        print(f"[WARN] No valid (non-black) pixels found in {roi_file}, skipping stats.")
        summary_rows.append({
            "ROI": os.path.splitext(roi_file)[0],
            "T_mean": np.nan,
            "T_min": np.nan,
            "T_max": np.nan,
            "T_std": np.nan
        })
        continue

    # ROI özet istatistikleri (piksel sıcaklıklarından)
    t_mean = float(np.mean(valid_temps))
    t_min = float(np.min(valid_temps))
    t_max = float(np.max(valid_temps))
    t_std = float(np.std(valid_temps))

    # Sıcaklık matrisinin kaydı (.npy analiz için, .txt okunabilir kopya)
    base_out = os.path.splitext(roi_file)[0]
    npy_path = os.path.join(output_dir, base_out + ".npy")
    txt_path = os.path.join(output_dir, base_out + ".txt")
    np.save(npy_path, temp_map)
    np.savetxt(txt_path, temp_map, fmt="%.2f")

    # Görsel kontrol için ısı haritası
    plt.figure(figsize=(6, 4))
    plt.imshow(temp_map, cmap="jet")
    plt.colorbar(label="Temperature (°C)")
    plt.title(base_out)
    plt.axis("off")
    heatmap_path = os.path.join(output_dir, base_out + "_heatmap.png")
    plt.savefig(heatmap_path, bbox_inches="tight", dpi=150)
    plt.close()

    summary_rows.append({
        "ROI": base_out,
        "T_mean": t_mean,
        "T_min": t_min,
        "T_max": t_max,
        "T_std": t_std
    })

    print(f"[OK] Processed {roi_file} → saved .npy, .txt & heatmap.png")
    print(f"Calculated T_mean: {t_mean:.2f}°C")

# Özet tablo
summary_df = pd.DataFrame(summary_rows)
summary_df.to_excel(os.path.join(output_dir, "ver_summary.xlsx"), index=False)

print("=== DONE === Summary saved to summary.xlsx ===")
