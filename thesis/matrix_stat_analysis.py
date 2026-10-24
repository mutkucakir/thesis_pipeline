# -*- coding: utf-8 -*-
"""
===============================================================================
 ORR / tStO2 MATRİS KARŞILAŞTIRMA METRİKLERİ İÇİN GRUPLAR ARASI İSTATİSTİK
 (Tek sayfalı Excel, 'Parameter' sütununa göre ayrı analiz)
===============================================================================

 AMAÇ
   ORR_StO2_matrix_comparsions.py'nin ürettiği (ve hayvan ortalaması alınmış)
   görüntü benzerlik metrikleri (SSIM, MI, NMI, KL, JS, Wasserstein, GLCM,
   Bresenham ζ vb.) deney grupları arasında karşılaştırılır. 'Parameter'
   sütunundaki her harita türü (ör. ORR, tStO2) ayrı ele alınır; her metrik ve
   her zaman noktası çifti (t0–t1, t0–t2, t1–t2) için tek yönlü bir test
   uygulanır.

 GİRDİ
   Tek bir .xlsx dosyası (dosya seçme penceresiyle seçilir), ilk sayfa okunur.
   Beklenen sütunlar:
     Parameter             : Harita türü (ORR, tStO2 ...)
     Group                 : Deney grubu (yoksa Group_Subject ya da Subject'ten türetilir)
     Timepoint Comparison  : Zaman noktası çifti etiketi
     Diğer sayısal sütunlar: Metrikler (metin sütunları ve meta veri dışlanır)

 İSTATİSTİKSEL KARAR AĞACI (her parametre × metrik × zaman çifti için)
   1. Normallik       : Her grup için ayrı Shapiro-Wilk testi (α = 0,05).
                        n < 3 olan grup varsa veri normal kabul edilmez.
   2. Varyans eşitliği: Gruplar arası Bartlett testi (α = 0,05); p değeri
                        çıktıya ayrıca yazılır.
   3. Test seçimi:
      ┌────────────────────────────┬──────────────────┬────────────────────────┐
      │ Durum                      │ Ana test         │ Post-hoc (p < 0,05 ise)│
      ├────────────────────────────┼──────────────────┼────────────────────────┤
      │ Normal + varyans eşit      │ Tek yönlü ANOVA  │ t testi (Bonferroni)   │
      │ Normal + varyans eşit değil│ Welch ANOVA      │ Tamhane T2             │
      │ Normal değil               │ Kruskal-Wallis   │ Dunn (Bonferroni)      │
      └────────────────────────────┴──────────────────┴────────────────────────┘
   4. Etki büyüklüğü: ANOVA ve Welch ANOVA için η², Kruskal-Wallis için ε².
   5. Tanımlayıcı istatistik: ANOVA yollarında ortalama ± SS,
                              Kruskal-Wallis yolunda medyan [Ç1 – Ç3].

 ÇIKTI
   Her parametre için girdi dosyasıyla aynı klasöre bir Excel dosyası:
     <parametre>_ISTATISTIK_SONUCLARI.xlsx
       'Ana_Testler_(Hepsi)'          : Tüm ana test sonuçları
       'PostHoc_(Sadece_Anlamlilar)'  : Ana testi anlamlı çıkan karşılaştırmaların
                                        ikili sonuçları. NOT: Sayfa adına karşın
                                        bu betikte ikili sonuçlar p_adj'e göre
                                        süzülmez; anlamlı olmayan çiftler de yazılır.

 ANLAMLILIK GÖSTERİMİ
   *** p < 0,001   ** p < 0,01   * p < 0,05   ns p ≥ 0,05

 GEREKSİNİMLER
   numpy, pandas, scipy, scikit-posthocs, openpyxl, tkinter
===============================================================================
"""

import os
import numpy as np
import pandas as pd
import scipy.stats as stats
import scikit_posthocs as sp  # pip install scikit-posthocs

# Dosya seçme penceresi için tkinter gerekir; yoksa betik sonlandırılır.
try:
    import tkinter as tk
    from tkinter import filedialog
except ImportError:
    print("HATA: tkinter bulunamadı.")
    exit()


# =============================================================================
# 1. YARDIMCI FONKSİYONLAR
# =============================================================================

def get_significance_stars(p_value):
    """p değerini anlamlılık simgesine çevirir.

    *** : p < 0,001
    **  : p < 0,01
    *   : p < 0,05
    ns  : anlamlı değil (p ≥ 0,05)
    """
    if pd.isna(p_value):
        return 'NA'

    if isinstance(p_value, str) and p_value == '<0.0001':
        return '***'

    try:
        p = float(p_value)
    except ValueError:
        return 'ns'

    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    else:
        return 'ns'


def format_p_value(p):
    """p değerini dört ondalık basamağa yuvarlar; 0,0001'den küçükse
    '<0.0001' döndürür."""
    if pd.isna(p):
        return 'NA'
    try:
        p_float = float(p)
    except ValueError:
        return p

    if p_float < 0.0001:
        return '<0.0001'
    return f"{p_float:.4f}"


def calc_eta_squared(group_data_lists):
    """Tek yönlü ANOVA için η² etki büyüklüğü: η² = KT_gruplar arası / KT_toplam.
    Welch ANOVA yolunda da aynı formül kullanılır."""
    all_data = np.concatenate(group_data_lists)
    grand_mean = np.mean(all_data)
    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in group_data_lists)
    ss_total = sum((x - grand_mean) ** 2 for x in all_data)
    return float(ss_between / ss_total) if ss_total > 0 else 0.0


def calc_epsilon_squared(kruskal_stat, n_total):
    """Kruskal-Wallis için ε² etki büyüklüğü: ε² = H / ((N² − 1)/(N + 1)) = H / (N − 1)."""
    return float(kruskal_stat / ((n_total ** 2 - 1) / (n_total + 1))) if n_total > 1 else 0.0



def welch_anova(group_data_lists):
    """Welch düzeltmeli tek yönlü ANOVA (varyans eşitliği varsaymaz).

    Gruplar ağırlıklandırılır: w_i = n_i / s_i²
    Ağırlıklı genel ortalama: m_w = Σ(w_i · m_i) / Σw_i
    F = [Σ w_i (m_i − m_w)² / (k − 1)] / [1 + 2(k − 2)/(k² − 1) · λ]
    λ = Σ [(1 − w_i/Σw)² / (n_i − 1)]
    sd1 = k − 1,   sd2 = (k² − 1) / (3λ)

    Döndürür: (F, p, sd1, sd2). Herhangi bir grupta n < 2 ya da varyans 0 ise
    hesaplanamaz ve hepsi NaN döner; bu durumda karşılaştırma atlanır.
    """
    k = len(group_data_lists)
    if k < 2:
        return np.nan, np.nan, np.nan, np.nan
    n = np.array([len(g) for g in group_data_lists], dtype=float)
    m = np.array([np.mean(g) for g in group_data_lists], dtype=float)
    v = np.array([np.var(g, ddof=1) if len(g) > 1 else 0.0 for g in group_data_lists], dtype=float)
    if np.any(n < 2) or np.any(v <= 0):
        return np.nan, np.nan, np.nan, np.nan
    w = n / v                                              # grup ağırlıkları
    sw = w.sum()
    mw = (w * m).sum() / sw                                # ağırlıklı genel ortalama
    lam = (((1.0 - w / sw) ** 2) / (n - 1)).sum()          # λ düzeltme terimi
    A = (w * (m - mw) ** 2).sum() / (k - 1)                # ağırlıklı gruplar arası varyans
    F = A / (1.0 + (2.0 * (k - 2) / (k ** 2 - 1)) * lam)   # Welch F istatistiği
    df1 = k - 1
    df2 = 1.0 / ((3.0 / (k ** 2 - 1)) * lam)
    return float(F), float(stats.f.sf(F, df1, df2)), float(df1), float(df2)


def check_normality(group_data_lists, alpha=0.05):
    """Her grup için Shapiro-Wilk testi. Bir grup bile normal değilse
    (p < α) ya da n < 3 ise False döner."""
    for data in group_data_lists:
        if len(data) < 3:
            return False
        _, p = stats.shapiro(data)
        if p < alpha:
            return False
    return True


# =============================================================================
# 2. DOSYA SEÇİMİ
# =============================================================================
print("Lütfen analiz dosyanızı seçin...")
root = tk.Tk()
root.withdraw()
excel_file_name = filedialog.askopenfilename(
    title="Master Analiz dosyanızı seçin",
    filetypes=[("Excel dosyaları", "*.xlsx"), ("Tüm dosyalar", "*.*")]
)
if not excel_file_name:
    print("Dosya seçilmedi. İşlem iptal edildi.")
    exit()

print(f"Seçilen dosya: {excel_file_name}")
# Sonuç dosyaları girdi dosyasıyla aynı klasöre yazılır.
output_directory = os.path.dirname(excel_file_name)

# =============================================================================
# 3. VERİ YÜKLEME VE HAZIRLIK
# =============================================================================
df = pd.read_excel(excel_file_name)

# 'Group' sütunu yoksa (eski biçimli dosyalar) Group_Subject ya da Subject
# sütunundaki baştaki harflerden türetilir (ör. "IRP3" → "IRP").
if 'Group' not in df.columns:
    import re
    if 'Group_Subject' in df.columns:
        df['Group'] = df['Group_Subject'].apply(
            lambda x: re.match(r'^([a-zA-Z]+)', str(x)).group(1) if re.match(r'^([a-zA-Z]+)', str(x)) else None
        )
    elif 'Subject' in df.columns:
        df['Group'] = df['Subject'].apply(
            lambda x: re.match(r'^([a-zA-Z]+)', str(x)).group(1) if re.match(r'^([a-zA-Z]+)', str(x)) else None
        )

# Meta veri sütunları (eski ve yeni adlandırma birlikte)
metadata_cols = [
    'Group_Subject', 'Subject', 'Group', 'Parameter',
    'Timepoint Comparison', 'Time_Comparison', 'Timepoint'
]

# Metrik olarak yalnız meta veri olmayan VE sayısal türdeki sütunlar alınır.
metric_columns = [
    col for col in df.columns
    if col not in metadata_cols and pd.api.types.is_numeric_dtype(df[col])
]

unique_params = df['Parameter'].dropna().unique()

print(f"Toplam metrik sayısı: {len(metric_columns)}")
print(f"Parametreler: {list(unique_params)}")

# =============================================================================
# 4. ANALİZ DÖNGÜSÜ: HER PARAMETRE (HARİTA TÜRÜ) AYRI ANALİZ EDİLİR
# =============================================================================
for param_name in unique_params:
    print(f"\n{'=' * 50}")
    print(f"Parametre İşleniyor: '{param_name}'")
    print(f"{'=' * 50}")

    df_param = df[df['Parameter'] == param_name]
    unique_groups = sorted(df_param['Group'].dropna().unique())
    unique_time_comparisons = df_param['Timepoint Comparison'].dropna().unique()

    if len(unique_groups) < 2:
        print(f"UYARI: '{param_name}' için yeterli grup yok. Atlanıyor.")
        continue

    all_anova_results = []    # ana test sonuçları
    all_posthoc_results = []  # ikili karşılaştırma sonuçları

    for metric in metric_columns:
        for time_comp in unique_time_comparisons:
            # --- 4.1 Veri hazırlığı: aynı zaman çiftinde her grubun değerleri ---
            group_data_lists = []
            group_labels = []

            for group in unique_groups:
                values = df_param[
                    (df_param['Group'] == group) &
                    (df_param['Timepoint Comparison'] == time_comp)
                    ][metric].dropna().values

                if len(values) > 0:
                    group_data_lists.append(values)
                    group_labels.append(group)

            if len(group_data_lists) < 2:
                continue

            n_total = sum(len(g) for g in group_data_lists)

            # --- 4.2 Normallik (Shapiro-Wilk) ---
            is_normal = check_normality(group_data_lists)

            # --- 4.3 Varyans eşitliği (Bartlett) ---
            # Bartlett hesaplanamazsa (ör. sıfır varyanslı grup) varyanslar
            # eşit kabul edilmez ve p değeri 'NA' yazılır.
            if len(group_data_lists) >= 2:
                try:
                    _, bartlett_p = stats.bartlett(*group_data_lists)
                    is_homogeneous = bartlett_p >= 0.05
                except ValueError:
                    bartlett_p = "NA"
                    is_homogeneous = False
            else:
                bartlett_p = "NA"
                is_homogeneous = True

            # --- 4.4 Ana test seçimi ve uygulanması ---
            p_val = 1.0
            stat = 0.0

            welch_df1 = welch_df2 = None  # yalnız Welch yolunda doldurulur
            if is_normal and is_homogeneous:
                # Parametrik yol: klasik tek yönlü ANOVA
                test_used = 'One-Way ANOVA'
                try:
                    stat, p_val = stats.f_oneway(*group_data_lists)
                    effect_size = calc_eta_squared(group_data_lists)
                    effect_size_name = 'eta_squared'
                except ValueError:
                    continue
            elif is_normal and not is_homogeneous:
                # Normal dağılım var, varyanslar eşit değil: Welch ANOVA
                test_used = 'Welch ANOVA'
                stat, p_val, welch_df1, welch_df2 = welch_anova(group_data_lists)
                if pd.isna(p_val):
                    continue
                effect_size = calc_eta_squared(group_data_lists)
                effect_size_name = 'eta_squared'
            else:
                # Normal dağılım yok: Kruskal-Wallis H testi
                test_used = 'Kruskal-Wallis'
                try:
                    stat, p_val = stats.kruskal(*group_data_lists)
                    effect_size = calc_epsilon_squared(stat, n_total)
                    effect_size_name = 'epsilon_squared'
                except ValueError:
                    continue

            if pd.isna(p_val):
                continue

            # --- 4.5 Tanımlayıcı istatistikler ---
            # ANOVA yollarında ortalama ± SS (ddof=1), Kruskal-Wallis yolunda
            # medyan [Ç1 – Ç3].
            desc_dict = {}
            for g_label, g_data in zip(group_labels, group_data_lists):
                if 'ANOVA' in test_used:
                    mean_val = np.mean(g_data)
                    sd_val = np.std(g_data, ddof=1) if len(g_data) > 1 else 0
                    desc_dict[f"{g_label}_Mean_SD"] = f"{mean_val:.4f} ± {sd_val:.4f}"
                else:
                    median_val = np.median(g_data)
                    q1 = np.percentile(g_data, 25)
                    q3 = np.percentile(g_data, 75)
                    desc_dict[f"{g_label}_Median_IQR"] = f"{median_val:.4f} [{q1:.4f} - {q3:.4f}]"

            # --- 4.6 Ana test sonucunun kaydı ---
            res_dict = {
                'Map_Parameter': param_name,
                'Metric': metric,
                'Time_Comparison': time_comp,
                'Test': test_used,
                'Statistic': stat,
                'Welch_df1': welch_df1,
                'Welch_df2': welch_df2,
                'p_value': format_p_value(p_val),
                'Significance': get_significance_stars(p_val),
                effect_size_name: effect_size,
                'Normal_Dist_Shapiro': is_normal,
                'Bartlett_p_value': format_p_value(bartlett_p) if bartlett_p != "NA" else "NA",
                'Bartlett_Homogeneous': is_homogeneous,
                'n_total': n_total,
            }
            res_dict.update(desc_dict)
            all_anova_results.append(res_dict)

            # --- 4.7 Post-hoc ikili karşılaştırmalar (yalnız ana test p < 0,05 ise) ---
            if p_val < 0.05:
                # scikit-posthocs için uzun biçimli tablo: her satır bir gözlem
                long_data = pd.DataFrame({
                    'value': np.concatenate(group_data_lists),
                    'group': np.concatenate([[g] * len(d) for g, d in zip(group_labels, group_data_lists)])
                })

                if 'Kruskal' in test_used:
                    # Parametrik olmayan yol: Dunn testi, Bonferroni düzeltmeli
                    try:
                        dunn_result = sp.posthoc_dunn(long_data, val_col='value', group_col='group',
                                                      p_adjust='bonferroni')
                        groups = dunn_result.columns.tolist()
                        # Simetrik p matrisinin üst üçgeni gezilir (her çift bir kez)
                        for gi in range(len(groups)):
                            for gj in range(gi + 1, len(groups)):
                                g1, g2 = groups[gi], groups[gj]
                                p_adj = dunn_result.loc[g1, g2]

                                median_g1 = long_data[long_data['group'] == g1]['value'].median()
                                median_g2 = long_data[long_data['group'] == g2]['value'].median()

                                g1_desc = desc_dict.get(f"{g1}_Median_IQR", "NA")
                                g2_desc = desc_dict.get(f"{g2}_Median_IQR", "NA")

                                all_posthoc_results.append({
                                    'Map_Parameter': param_name,
                                    'Metric': metric,
                                    'Time_Comparison': time_comp,
                                    'PostHoc_Test': 'Dunn (Bonferroni)',
                                    'group1': g1,
                                    'group2': g2,
                                    'Group1_Descriptive': g1_desc,
                                    'Group2_Descriptive': g2_desc,
                                    'Overall_p_value': format_p_value(p_val),
                                    'p_adj': format_p_value(p_adj),
                                    'Significance': get_significance_stars(p_adj),
                                    'mediandiff': median_g1 - median_g2,  # grup1 − grup2 medyan farkı
                                })
                    except Exception as e:
                        pass
                elif test_used == 'Welch ANOVA':
                    # Eşit olmayan varyanslar: Tamhane T2 (kendi içinde çoklu
                    # karşılaştırma düzeltmesi içerir, ayrıca Bonferroni uygulanmaz)
                    try:
                        tam_result = sp.posthoc_tamhane(long_data, val_col='value', group_col='group')
                        groups = tam_result.columns.tolist()
                        for gi in range(len(groups)):
                            for gj in range(gi + 1, len(groups)):
                                g1, g2 = groups[gi], groups[gj]
                                p_adj = tam_result.loc[g1, g2]
                                mean_g1 = long_data[long_data['group'] == g1]['value'].mean()
                                mean_g2 = long_data[long_data['group'] == g2]['value'].mean()
                                all_posthoc_results.append({
                                    'Map_Parameter': param_name,
                                    'Metric': metric,
                                    'Time_Comparison': time_comp,
                                    'PostHoc_Test': 'Tamhane T2',
                                    'group1': g1,
                                    'group2': g2,
                                    'Group1_Descriptive': desc_dict.get(f"{g1}_Mean_SD", "NA"),
                                    'Group2_Descriptive': desc_dict.get(f"{g2}_Mean_SD", "NA"),
                                    'Overall_p_value': format_p_value(p_val),
                                    'p_adj': format_p_value(p_adj),
                                    'Significance': get_significance_stars(p_adj),
                                    'meandiff': mean_g1 - mean_g2,  # grup1 − grup2 ortalama farkı
                                })
                    except Exception:
                        pass
                else:
                    # Parametrik yol: ikili t testleri, Bonferroni düzeltmeli
                    try:
                        ttest_result = sp.posthoc_ttest(long_data, val_col='value', group_col='group',
                                                        p_adjust='bonferroni')
                        groups = ttest_result.columns.tolist()
                        for gi in range(len(groups)):
                            for gj in range(gi + 1, len(groups)):
                                g1, g2 = groups[gi], groups[gj]
                                p_adj = ttest_result.loc[g1, g2]

                                mean_g1 = long_data[long_data['group'] == g1]['value'].mean()
                                mean_g2 = long_data[long_data['group'] == g2]['value'].mean()

                                g1_desc = desc_dict.get(f"{g1}_Mean_SD", "NA")
                                g2_desc = desc_dict.get(f"{g2}_Mean_SD", "NA")

                                all_posthoc_results.append({
                                    'Map_Parameter': param_name,
                                    'Metric': metric,
                                    'Time_Comparison': time_comp,
                                    'PostHoc_Test': 'T-test (Bonferroni)',
                                    'group1': g1,
                                    'group2': g2,
                                    'Group1_Descriptive': g1_desc,
                                    'Group2_Descriptive': g2_desc,
                                    'Overall_p_value': format_p_value(p_val),
                                    'p_adj': format_p_value(p_adj),
                                    'Significance': get_significance_stars(p_adj),
                                    'meandiff': mean_g1 - mean_g2,
                                })
                    except Exception as e:
                        pass

    # =========================================================================
    # 5. SONUÇLARIN EXCEL'E YAZILMASI (her parametre için ayrı dosya)
    # =========================================================================
    output_file = os.path.join(output_directory, f"{param_name}_ISTATISTIK_SONUCLARI.xlsx")

    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        pd.DataFrame(all_anova_results).to_excel(writer, sheet_name='Ana_Testler_(Hepsi)', index=False)

        if all_posthoc_results:
            pd.DataFrame(all_posthoc_results).to_excel(writer, sheet_name='PostHoc_(Sadece_Anlamlilar)', index=False)
        else:
            pd.DataFrame({'Bilgi': ['Hiçbir metrikte p < 0.05 bulunamadı, Post-Hoc yapılmadı.']}).to_excel(
                writer, sheet_name='PostHoc_(Sadece_Anlamlilar)', index=False
            )

    print(f"✅ Kaydedildi: {output_file}")

print("\n✅ Tüm istatistiksel analizler tamamlandı.")
