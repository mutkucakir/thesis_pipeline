# -*- coding: utf-8 -*-
"""
===============================================================================
 ROI SONUÇLARININ GENİŞ TABLOYA (PİVOT) DÖNÜŞTÜRÜLMESİ
===============================================================================

 AMAÇ
   Uzun biçimli ROI sonuç tablosu (her satır bir hayvan × zaman × analit ×
   ROI) Prism/SPSS'e aktarılabilecek geniş biçime çevrilir: her ROI ayrı bir
   sayfa, her satır bir hayvan, sütunlar analit × zaman noktası.

 İŞLEM
   1. Türkçe sütun başlıkları standart adlara çevrilir; analit küçük harfe,
      zaman noktası büyük harfe dönüştürülür.
   2. Yalnız NADH, FAD, oksi ve deoksi satırları alınır (adında bu ifadeler
      geçen tüm analitler; ör. deoksi_n2 ve deoksi_sodyumdithionite).
   3. Her ROI için pivot: satır = hayvan, sütun = analit × zaman; değerler
      kalibre derişim (µM) ve ham ortalama şiddet. Aynı hücreye birden fazla
      satır düşerse ortalaması alınır (pivot_table varsayılanı).
   4. Hayvan kimliği son '_' işaretinden bölünerek 'Group Identifier' ve
      'Subject No' sütunlarına ayrılır (ör. 'IRP_3' → 'IRP', '3').
   5. Sütun sırası: önce kalibre derişimler, sonra ham şiddetler.

 GİRDİ
   'Sheet1' sayfasında şu Türkçe başlıkları taşıyan Excel dosyası:
     'Grup Adı, Hayvan No', 'Zaman Noktası', 'Parametre', 'ROI Adı',
     'Ham Yoğunluk (ortalama)', 'Kalibre Edilmiş Değer (μM)', ...
   ÖNEMLİ: Fluoro_Intensity_Calibration.py'nin şu anki çıktısı İngilizce
   başlıklar kullanır ('Group Identifier / Subject ID', 'Time Point', ...).
   Bu betik o çıktıyı doğrudan okumaz; sütun adları eşleştirilmeden
   çalıştırılırsa hata verir.

 ÇIKTI
   Structured_Optical_Biomarker_Dataset.xlsx : her ROI için bir sayfa

 GEREKSİNİMLER
   numpy, pandas, xlsxwriter
===============================================================================
"""

import os
import re
import numpy as np
import pandas as pd

# =========================================================================
# --- AYARLAR ---
# =========================================================================

# Uzun biçimli ROI sonuç dosyasının yolu
file_path = r"path/to/your/calibration_data.xlsx"
output_file_path = "Structured_Optical_Biomarker_Dataset.xlsx"

try:
    # Dosyanın okunması ve sütun adlarının standartlaştırılması
    df_raw = pd.read_excel(file_path, sheet_name='Sheet1')
    
    df_raw.rename(columns={
        'Grup Adı, Hayvan No': 'Group_Subject_ID',
        'Zaman Noktası': 'Timepoint',
        'Parametre': 'Analyte_Type',
        'ROI Adı': 'ROI_Name',
        'Ham Yoğunluk (ortalama)': 'Raw_Intensity_Mean',
        'Kalibre Edilmiş Değer (μM)': 'Calibrated_Concentration_uM',
        'Ham Yoğunluk (std)': 'Raw_Intensity_SD',
        'Log Absorbans': 'Log_Absorbance',
        'Blank Yoğunluğu': 'Blank_Intensity'
    }, inplace=True)

    # Analit küçük harf, zaman noktası büyük harf
    df_raw['Analyte_Type'] = df_raw['Analyte_Type'].str.lower()
    df_raw['Timepoint'] = df_raw['Timepoint'].str.upper()

    # Yalnız NADH, FAD, oksi ve deoksi satırları
    valid_params = df_raw['Analyte_Type'].str.contains('nadh|fad|oksi|deoksi', regex=True, na=False)
    df_filtered = df_raw[valid_params].copy()

    # Hayvan, ROI ve zaman noktası listeleri
    unique_animals = df_filtered['Group_Subject_ID'].unique()
    unique_rois = df_filtered['ROI_Name'].unique()
    unique_time_points = df_filtered['Timepoint'].unique()

    # Çok sayfalı Excel yazıcı
    with pd.ExcelWriter(output_file_path, engine='xlsxwriter') as writer:
        
        # Her ROI ayrı sayfaya
        for roi in unique_rois:
            df_roi_specific = df_filtered[df_filtered['ROI_Name'] == roi].copy()

            # Uzun → geniş biçim (satır: hayvan; sütun: analit × zaman)
            df_wide = df_roi_specific.pivot_table(
                index=['Group_Subject_ID'],
                columns=['Analyte_Type', 'Timepoint'],
                values=['Raw_Intensity_Mean', 'Calibrated_Concentration_uM'],
                dropna=False
            )

            # Çok düzeyli sütun başlıkları 'değer - analit - zaman' biçiminde tek metne çevrilir
            df_wide.columns = [' - '.join(col).strip() for col in df_wide.columns]
            df_wide.reset_index(inplace=True)

            # Tüm hayvanlar listelenir (o ROI'de verisi olmayanlar boş kalır)
            output_df = pd.merge(
                pd.DataFrame(unique_animals, columns=['Group_Subject_ID']), 
                df_wide,
                on='Group_Subject_ID', 
                how='left'
            )

            # Hayvan kimliği son '_' işaretinden grup ve hayvan numarasına bölünür
            output_df[['Group Identifier', 'Subject No']] = output_df['Group_Subject_ID'].str.rsplit('_', n=1, expand=True)
            output_df.drop(columns=['Group_Subject_ID'], inplace=True)

            # Sütun adları okunur biçime çevrilir (ör. 'Calibrated NADH (uM) - T1')
            renamed_cols = {}
            for col in output_df.columns:
                if ' - ' in col:
                    parts = col.split(' - ')
                    param_type = parts[0]
                    param_key = parts[1]
                    time_point = parts[2]
                    
                    if 'Calibrated_Concentration_uM' in param_type:
                        new_name = f'Calibrated {param_key.upper()} (uM) - {time_point}'
                    else:
                        new_name = f'Raw Intensity {param_key.upper()} - {time_point}'
                    renamed_cols[col] = new_name
            
            output_df.rename(columns=renamed_cols, inplace=True)

            # Sütun sırası: hayvan no, grup, kalibre derişimler, ham şiddetler
            final_cols_order = ['Subject No', 'Group Identifier']
            unique_roi_params = df_roi_specific['Analyte_Type'].unique()

            # Her değer türü için analit × zaman sırasıyla
            for val_type_prefix in ['Calibrated', 'Raw Intensity']:
                for param in unique_roi_params:
                    for time in unique_time_points:
                        if val_type_prefix == 'Calibrated':
                            col_name = f'{val_type_prefix} {param.upper()} (uM) - {time}'
                        else:
                            col_name = f'{val_type_prefix} {param.upper()} - {time}'
                            
                        if col_name in output_df.columns:
                            final_cols_order.append(col_name)

            # ROI tablosu kendi sayfasına yazılır
            output_df[final_cols_order].to_excel(writer, sheet_name=str(roi), index=False)
            print(f"[SUCCESS] Wide-table for '{roi}' compiled into worksheet tab '{roi}'.")

    print(f"\n Restructuring Complete. Consolidated dataset saved to: '{output_file_path}'")

except FileNotFoundError:
    print(f"[ERROR] Target file path not found: '{file_path}'. Verify local directory structure.")
except Exception as e:
    print(f"[ERROR] An unexpected execution error occurred: {e}")