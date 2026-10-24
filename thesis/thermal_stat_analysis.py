# -*- coding: utf-8 -*-
"""
===============================================================================
 TERMAL MATRİS KARŞILAŞTIRMA METRİKLERİ İÇİN GRUPLAR ARASI İSTATİSTİK
 (Hayvan ortalaması alınmış termal sonuç dosyası, 'Sheet1')
===============================================================================

 AMAÇ
   therm_comp.py'nin ürettiği ve hayvan düzeyinde ortalaması alınmış termal
   görüntü benzerlik metrikleri (SSIM, MI, NMI, Wasserstein, GLCM,
   Bresenham ζ vb.) deney grupları arasında karşılaştırılır. Her metrik ve
   her zaman noktası çifti (t0–t1, t0–t2, t1–t2) için tek yönlü bir test
   uygulanır.

 GİRDİ
   Tek bir .xlsx dosyası (dosya seçme penceresiyle seçilir). Yalnız 'Sheet1'
   adlı sayfa okunur. Beklenen sütunlar:
     Group                 : Deney grubu (zorunlu; yoksa betik durur)
     Timepoint Comparison  : Zaman noktası çifti etiketi
     Diğer sayısal sütunlar: Metrikler (metin sütunları ve meta veri dışlanır)

 İSTATİSTİKSEL KARAR AĞACI (her metrik × zaman çifti için)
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
   Girdi dosyasıyla aynı klasöre:
     <girdi_dosya_adı>_TERMAL_ISTATISTIK.xlsx
       'Ana_Testler_(Hepsi)'          : Tüm ana test sonuçları
       'PostHoc_(Sadece_Anlamlilar)'  : Yalnız düzeltilmiş p < 0,05 olan ikili
                                        karşılaştırmalar (bu betikte süzme
                                        gerçekten uygulanır)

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
    print("HATA: tkinter kütüphanesi bulunamadı.")
    exit()

# =============================================================================
# 1. YARDIMCI FONKSİYONLAR
# =============================================================================

def get_significance_stars(p_value):
    """p değerini anlamlılık simgesine çevirir (*** / ** / * / ns)."""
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
# 2. DOSYA SEÇİMİ VE VERİ OKUMA
# =============================================================================
print("Lütfen THERMAL AVERAGED (Ortalamaları alınmış) Excel dosyanızı seçin...")
root = tk.Tk()
root.withdraw()

excel_file_name = filedialog.askopenfilename(
    title="THERMAL AVERAGED Excel dosyasını seçin",
    filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
)

if not excel_file_name:
    print("Dosya seçilmedi. Çıkılıyor.")
    exit()

print(f"Seçilen dosya: {excel_file_name}")
# Sonuç dosyası girdi dosyasıyla aynı klasöre, girdi adıyla başlayarak yazılır.
output_directory = os.path.dirname(excel_file_name)
input_basename = os.path.splitext(os.path.basename(excel_file_name))[0]

target_sheet_name = "Sheet1"  # yalnız bu sayfa okunur

try:
    df = pd.read_excel(excel_file_name, sheet_name=target_sheet_name)

    # Bu betikte 'Group' sütunu zorunludur (Group_Subject'ten türetme yapılmaz).
    if 'Group' not in df.columns or df['Group'].isnull().all():
        print("HATA: Excel dosyasında geçerli bir 'Group' sütunu bulunamadı.")
        exit()

    unique_groups = sorted(df['Group'].dropna().unique())
    if not unique_groups:
        print(f"UYARI: '{target_sheet_name}' sayfasında geçerli grup bulunamadı.")
        exit()
    print(f"Bulunan gruplar: {unique_groups}")

    # Metrik sütunlarının belirlenmesi:
    # 1. Meta veri (metin) sütunları dışlanır (eski ve yeni adlandırma birlikte).
    exclude_cols = [
        'Group_Subject', 'Subject', 'Group', 'Timepoint Comparison',
        'Time_Comparison', 'Timepoint', 'Parameter', 'ROI'
    ]

    # 2. Kalan sütunlardan yalnız sayısal türde olanlar metrik kabul edilir.
    metric_columns = [
        col for col in df.columns
        if col not in exclude_cols and pd.api.types.is_numeric_dtype(df[col])
    ]

    if not metric_columns:
        print("HATA: Analiz edilecek sayısal metrik sütunu bulunamadı.")
        exit()

    unique_time_comparisons = df['Timepoint Comparison'].dropna().unique()

    all_anova_results = []    # ana test sonuçları
    all_posthoc_results = []  # ikili karşılaştırma sonuçları

    # =========================================================================
    # 3. İSTATİSTİKSEL KARAR AĞACI DÖNGÜSÜ
    # =========================================================================
    for metric in metric_columns:
        for time_comp in unique_time_comparisons:
            # --- 3.1 Veri hazırlığı: aynı zaman çiftinde her grubun değerleri ---
            group_data_lists = []
            group_labels = []

            for group in unique_groups:
                values = df[
                    (df['Group'] == group) &
                    (df['Timepoint Comparison'] == time_comp)
                    ][metric].dropna().values

                if len(values) > 0:
                    group_data_lists.append(values)
                    group_labels.append(group)

            if len(group_data_lists) < 2:
                continue

            n_total = sum(len(g) for g in group_data_lists)

            # --- 3.2 Normallik (Shapiro-Wilk) ---
            is_normal = check_normality(group_data_lists)

            # --- 3.3 Varyans eşitliği (Bartlett) ---
            # Bartlett hesaplanamazsa varyanslar eşit kabul edilmez, p 'NA' yazılır.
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

            p_val = 1.0
            stat = 0.0

            # --- 3.4 Ana test seçimi ve uygulanması ---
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

            # --- 3.5 Tanımlayıcı istatistikler ---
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

            # --- 3.6 Ana test sonucunun kaydı ---
            res_dict = {
                'Map_Parameter': 'Thermal',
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

            # --- 3.7 Post-hoc ikili karşılaştırmalar (yalnız ana test p < 0,05 ise) ---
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
                                    'Map_Parameter': 'Thermal',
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
                    except Exception:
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
                                    'Map_Parameter': 'Thermal',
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
                                    'Map_Parameter': 'Thermal',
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
                    except Exception:
                        pass

    # =========================================================================
    # 4. SONUÇLARIN EXCEL'E YAZILMASI
    # =========================================================================
    output_excel_file = os.path.join(output_directory, f"{input_basename}_TERMAL_ISTATISTIK.xlsx")

    with pd.ExcelWriter(output_excel_file, engine='openpyxl') as writer:
        if all_anova_results:
            pd.DataFrame(all_anova_results).to_excel(writer, sheet_name='Ana_Testler_(Hepsi)', index=False)
        else:
            pd.DataFrame({'Bilgi': ['Hiçbir sonuç bulunamadı.']}).to_excel(writer, sheet_name='Ana_Testler_(Hepsi)',
                                                                         index=False)

        if all_posthoc_results:
            # Yalnız anlamlı (düzeltilmiş p < 0,05) ikili karşılaştırmalar yazılır.
            # p_adj metin olarak saklandığından geçici sayısal sütun kullanılır;
            # '<0.0001' metni sayıya çevrilemediği için ayrıca koşula eklenir.
            df_posthoc = pd.DataFrame(all_posthoc_results)
            df_posthoc['p_adj_float'] = pd.to_numeric(df_posthoc['p_adj'], errors='coerce')
            df_posthoc_sig = df_posthoc[(df_posthoc['p_adj_float'] < 0.05) | (df_posthoc['p_adj'] == '<0.0001')].drop(
                columns=['p_adj_float'])

            df_posthoc_sig.to_excel(writer, sheet_name='PostHoc_(Sadece_Anlamlilar)', index=False)
        else:
            pd.DataFrame(
                {'Bilgi': ['Hiçbir metrikte ANOVA/Kruskal p < 0.05 bulunamadı, Post-Hoc yapılmadı.']}).to_excel(
                writer, sheet_name='PostHoc_(Sadece_Anlamlilar)', index=False
            )

    print(f"\nBAŞARILI: Analiz tamamlandı ve kaydedildi -> '{output_excel_file}'")

except ValueError as e:
    print(f"HATA: Beklenmeyen bir değer hatası. Excel sayfa ismi doğru mu? {e}")
except Exception as e:
    print(f"HATA: Beklenmeyen bir hata oluştu: {e}")
