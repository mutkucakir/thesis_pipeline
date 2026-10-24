# -*- coding: utf-8 -*-
"""
===============================================================================
 GOGS FLORESANS / Hb ÖLÇÜMLERİ İÇİN GRUPLAR ARASI İSTATİSTİK ANALİZİ
 (Çok sekmeli Excel çalışma kitabı, sekme başına bir analit)
===============================================================================

 AMAÇ
   Görüntü işleme kodunun ürettiği Excel çalışma kitabındaki her sekme
   (NADH, FAD, ORR, HbO2, dHb, tStO2 vb.) ayrı bir analit olarak ele alınır.
   Her analit, her metrik ve her zaman noktası karşılaştırması için deney
   grupları (K, IR, PAR, IRP) tek yönlü bir testle karşılaştırılır. Test
   seçimi, varsayım testlerinin sonucuna göre otomatik olarak yapılır.

 GİRDİ
   Tek bir .xlsx dosyası (dosya seçme penceresiyle seçilir). Beklenen sütunlar:
     Group                 : Deney grubu (yoksa Group_Subject'ten türetilir)
     Timepoint Comparison  : Zaman noktası / karşılaştırma etiketi (T0, T1, T2 ...)
     Diğer tüm sütunlar    : Sayısal metrikler (meta veri sütunları dışlanır)
   'RAW_BINNED_BY_ROI' ve 'RAW_DATA' adlı ham veri sekmeleri analiz edilmez.

 İSTATİSTİKSEL KARAR AĞACI (her metrik × zaman noktası için)
   1. Normallik     : Her grup için ayrı Shapiro-Wilk testi (α = 0,05).
                      n < 3 olan grup varsa veri normal kabul edilmez.
   2. Varyans eşitliği: Gruplar arası Bartlett testi (α = 0,05).
   3. Test seçimi:
      ┌────────────────────────────┬──────────────────┬────────────────────────┐
      │ Durum                      │ Ana test         │ Post-hoc (p < 0,05 ise)│
      ├────────────────────────────┼──────────────────┼────────────────────────┤
      │ Normal + varyans eşit      │ Tek yönlü ANOVA  │ t testi (Bonferroni)   │
      │ Normal + varyans eşit değil│ Welch ANOVA      │ Tamhane T2             │
      │ Normal değil               │ Kruskal-Wallis   │ Dunn (Bonferroni)      │
      └────────────────────────────┴──────────────────┴────────────────────────┘
   4. Etki büyüklüğü: ANOVA ve Welch ANOVA için η² (eta kare),
                      Kruskal-Wallis için ε² (epsilon kare).
   5. Tanımlayıcı istatistik: ANOVA yollarında ortalama ± SS,
                              Kruskal-Wallis yolunda medyan [Ç1 – Ç3].

 ÇIKTI
   Her analit sekmesi için girdi dosyasıyla aynı klasöre bir Excel dosyası:
     <sekme_adı>_ANOVA_SONUCLARI.xlsx
       'Ana_Testler' : Tüm ana test sonuçları (test adı, istatistik, Welch
                       serbestlik dereceleri, p, anlamlılık, etki büyüklüğü,
                       varsayım testlerinin sonucu, n ve grup tanımlayıcıları)
       'PostHoc'     : Ana testi anlamlı çıkan karşılaştırmalar için tüm ikili
                       grup karşılaştırmaları (anlamlı olmayanlar da yazılır)

 ANLAMLILIK GÖSTERİMİ
   *** p < 0,001   ** p < 0,01   * p < 0,05   ns p ≥ 0,05

 GEREKSİNİMLER
   numpy, pandas, scipy, scikit-posthocs, openpyxl, tkinter
   (pip install numpy pandas scipy scikit-posthocs openpyxl)
===============================================================================
"""

import os
import re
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
    """p değerini anlamlılık simgesine çevirir.

    *** : p < 0,001
    **  : p < 0,01
    *   : p < 0,05
    ns  : anlamlı değil (p ≥ 0,05)
    '<0.0001' biçimindeki metin girdisi doğrudan '***' olarak döndürülür.
    """
    if pd.isna(p_value): return 'NA'
    if isinstance(p_value, str) and p_value == '<0.0001': return '***'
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
    """p değerini raporlama için dört ondalık basamağa yuvarlar.
    0,0001'den küçük değerler '<0.0001' olarak yazılır."""
    if pd.isna(p): return 'NA'
    try:
        p_float = float(p)
    except ValueError:
        return p
    if p_float < 0.0001: return '<0.0001'
    return f"{p_float:.4f}"


def calc_eta_squared(group_data_lists):
    """Tek yönlü ANOVA için η² etki büyüklüğü.

        η² = KT_gruplar arası / KT_toplam

    KT: kareler toplamı. Toplam varyansın gruplar arası farklarla açıklanan
    oranını verir. Welch ANOVA yolunda da aynı formül kullanılır.
    """
    all_data = np.concatenate(group_data_lists)
    grand_mean = np.mean(all_data)
    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in group_data_lists)
    ss_total = sum((x - grand_mean) ** 2 for x in all_data)
    return float(ss_between / ss_total) if ss_total > 0 else 0.0


def calc_epsilon_squared(kruskal_stat, n_total):
    """Kruskal-Wallis testi için ε² etki büyüklüğü.

        ε² = H / ((N² − 1) / (N + 1))  =  H / (N − 1)

    H: Kruskal-Wallis istatistiği, N: toplam gözlem sayısı.
    """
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
    """Her grup için Shapiro-Wilk normallik testi.

    Tek bir grup bile normal değilse (p < α) ya da n < 3 ise False döner;
    bu durumda parametrik olmayan yola (Kruskal-Wallis) geçilir.
    """
    for data in group_data_lists:
        if len(data) < 3: return False
        _, p = stats.shapiro(data)
        if p < alpha: return False
    return True


def check_variance_homogeneity(group_data_lists, alpha=0.05):
    """Bartlett testi ile gruplar arası varyans eşitliği.

    p ≥ α ise varyanslar eşit kabul edilir (True). Test hesaplanamazsa
    varyanslar eşit kabul edilmez (False).
    """
    if len(group_data_lists) < 2: return True
    try:
        _, p = stats.bartlett(*group_data_lists)
        return p >= alpha
    except Exception:
        return False


# NOT: Excel'de 'Group' sütunu hazır geldiği için grup adı ayrıştırma
# fonksiyonu kullanılmaz; yalnız eski biçimli dosyalar için aşağıda
# Group_Subject'ten türetme yapılır.

# =============================================================================
# 2. DOSYA SEÇİMİ
# =============================================================================
print("Lütfen analiz dosyanızı seçin (Görüntü kodundan çıkan Excel)...")
root = tk.Tk()
root.withdraw()

excel_file_name = filedialog.askopenfilename(
    title="Lütfen analiz dosyanızı seçin",
    filetypes=[("Excel dosyaları", "*.xlsx"), ("Tüm dosyalar", "*.*")]
)

if not excel_file_name:
    print("Dosya seçilmedi. İşlem iptal edildi.")
    exit()

print(f"Seçilen dosya: {excel_file_name}")
# Sonuç dosyaları girdi dosyasıyla aynı klasöre yazılır.
output_directory = os.path.dirname(excel_file_name)

# =============================================================================
# 3. ANA DÖNGÜ: HER SEKME (ANALİT) AYRI ANALİZ EDİLİR
# =============================================================================
xl = pd.ExcelFile(excel_file_name)
sheets_to_process = xl.sheet_names

print(f"Bulunan Sekmeler (Sheets): {sheets_to_process}")
print("\nToplu Gelişmiş İstatistik Analizi Başlıyor...\n")

for sheet_name in sheets_to_process:
    # Ham piksel/ROI verisi içeren sekmeler (eski ve yeni adlandırma) atlanır.
    if sheet_name in ['RAW_BINNED_BY_ROI', 'RAW_DATA']:
        print(f"BİLGİ: '{sheet_name}' ham veri sekmesi olduğu için atlanıyor...")
        continue

    print(f"\n{'=' * 50}")
    print(f"Sekme (Analit) İşleniyor: '{sheet_name}'")
    print(f"{'=' * 50}")

    try:
        df = pd.read_excel(excel_file_name, sheet_name=sheet_name)

        # Geriye dönük uyumluluk: Eski biçimde yalnız 'Group_Subject' (ör. "IRP3")
        # bulunur; baştaki harfler grup adı olarak alınır ("IRP").
        # Yeni biçimde 'Group' ve 'Subject' sütunları hazır gelir.
        if 'Group' not in df.columns and 'Group_Subject' in df.columns:
            df['Group'] = df['Group_Subject'].apply(
                lambda x: re.match(r'^([a-zA-Z]+)', str(x)).group(1) if re.match(r'^([a-zA-Z]+)', str(x)) else x)

        # Gruplar alfabetik sıralanır; en az iki grup yoksa karşılaştırma yapılamaz.
        unique_groups = sorted(df['Group'].dropna().unique())
        if len(unique_groups) < 2:
            print(f"UYARI: '{sheet_name}' sekmesinde karşılaştırılacak yeterli grup yok. Atlanıyor.")
            continue

        unique_time_comparisons = df['Timepoint Comparison'].dropna().unique()

        # Meta veri sütunları dışlanır; kalan tüm sütunlar metrik kabul edilir.
        metadata_cols = ['Group_Subject', 'Group', 'Subject', 'Timepoint Comparison', 'Parameter', 'Map_Parameter',
                         'ROI']
        metric_columns = [col for col in df.columns if col not in metadata_cols]

        all_anova_results = []    # ana test sonuçları
        all_posthoc_results = []  # ikili karşılaştırma sonuçları

        for metric in metric_columns:
            for time_comp in unique_time_comparisons:
                # --- 3.1 Veri hazırlığı: aynı zaman noktasında her grubun değerleri ---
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

                # Veri içeren en az iki grup yoksa bu karşılaştırma atlanır.
                if len(group_data_lists) < 2:
                    continue

                n_total = sum(len(g) for g in group_data_lists)

                # --- 3.2 Varsayım testleri ---
                is_normal = check_normality(group_data_lists)
                is_homogeneous = check_variance_homogeneity(group_data_lists)

                p_val, stat = 1.0, 0.0

                # --- 3.3 Ana test seçimi ve uygulanması ---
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
                    # Normal dağılım yok: parametrik olmayan Kruskal-Wallis H testi
                    test_used = 'Kruskal-Wallis'
                    try:
                        stat, p_val = stats.kruskal(*group_data_lists)
                        effect_size = calc_epsilon_squared(stat, n_total)
                        effect_size_name = 'epsilon_squared'
                    except ValueError:
                        continue

                if pd.isna(p_val): continue

                # --- 3.4 Tanımlayıcı istatistikler ---
                # ANOVA yollarında ortalama ± SS (ddof=1, örneklem SS'si),
                # Kruskal-Wallis yolunda medyan [Ç1 – Ç3] raporlanır.
                desc_dict = {}
                for g_label, g_data in zip(group_labels, group_data_lists):
                    if 'ANOVA' in test_used:
                        mean_val = np.mean(g_data)
                        sd_val = np.std(g_data, ddof=1) if len(g_data) > 1 else 0
                        desc_dict[f"{g_label}_Mean_SD"] = f"{mean_val:.4f} ± {sd_val:.4f}"
                    else:
                        median_val = np.median(g_data)
                        q1, q3 = np.percentile(g_data, 25), np.percentile(g_data, 75)
                        desc_dict[f"{g_label}_Median_IQR"] = f"{median_val:.4f} [{q1:.4f} - {q3:.4f}]"

                # --- 3.5 Ana test sonucunun kaydı ---
                res_dict = {
                    'Analit_Sekme': sheet_name,
                    'Metric': metric,
                    'Time_Comparison': time_comp,
                    'Test': test_used,
                    'Statistic': stat,
                    'Welch_df1': welch_df1,
                    'Welch_df2': welch_df2,
                    'p_value': format_p_value(p_val),
                    'Significance': get_significance_stars(p_val),
                    effect_size_name: effect_size,
                    'normal_dist': is_normal,
                    'var_homogeneous': is_homogeneous,
                    'n_total': n_total,
                }
                res_dict.update(desc_dict)
                all_anova_results.append(res_dict)

                # --- 3.6 Post-hoc ikili karşılaştırmalar (yalnız ana test p < 0,05 ise) ---
                if p_val < 0.05:
                    # scikit-posthocs için uzun biçimli tablo: her satır bir gözlem
                    long_data = pd.DataFrame({
                        'value': np.concatenate(group_data_lists),
                        'group': np.concatenate([[g] * len(d) for g, d in zip(group_labels, group_data_lists)])
                    })

                    try:
                        if 'Kruskal' in test_used:
                            # Parametrik olmayan yol: Dunn testi, Bonferroni düzeltmeli
                            ph_result = sp.posthoc_dunn(long_data, val_col='value', group_col='group',
                                                        p_adjust='bonferroni')
                            # Simetrik p matrisinin üst üçgeni gezilir (her çift bir kez)
                            for gi in range(len(ph_result.columns)):
                                for gj in range(gi + 1, len(ph_result.columns)):
                                    g1, g2 = ph_result.columns[gi], ph_result.columns[gj]
                                    p_adj = ph_result.loc[g1, g2]

                                    median_g1 = long_data[long_data['group'] == g1]['value'].median()
                                    median_g2 = long_data[long_data['group'] == g2]['value'].median()

                                    all_posthoc_results.append({
                                        'Analit_Sekme': sheet_name,
                                        'Metric': metric,
                                        'Time_Comparison': time_comp,
                                        'PostHoc_Test': 'Dunn (Bonferroni)',
                                        'group1': g1, 'group2': g2,
                                        'Group1_Descriptive': desc_dict.get(f"{g1}_Median_IQR", "NA"),
                                        'Group2_Descriptive': desc_dict.get(f"{g2}_Median_IQR", "NA"),
                                        'Overall_p_value': format_p_value(p_val),
                                        'p_adj': format_p_value(p_adj),
                                        'Significance': get_significance_stars(p_adj),
                                        'mediandiff': median_g1 - median_g2,  # grup1 − grup2 medyan farkı
                                    })
                        elif test_used == 'Welch ANOVA':
                            # Eşit olmayan varyanslar: Tamhane T2 (kendi içinde çoklu
                            # karşılaştırma düzeltmesi içerir, ayrıca Bonferroni uygulanmaz)
                            ph_result = sp.posthoc_tamhane(long_data, val_col='value', group_col='group')
                            for gi in range(len(ph_result.columns)):
                                for gj in range(gi + 1, len(ph_result.columns)):
                                    g1, g2 = ph_result.columns[gi], ph_result.columns[gj]
                                    p_adj = ph_result.loc[g1, g2]
                                    mean_g1 = long_data[long_data['group'] == g1]['value'].mean()
                                    mean_g2 = long_data[long_data['group'] == g2]['value'].mean()
                                    all_posthoc_results.append({
                                        'Analit_Sekme': sheet_name,
                                        'Metric': metric,
                                        'Time_Comparison': time_comp,
                                        'PostHoc_Test': 'Tamhane T2',
                                        'group1': g1, 'group2': g2,
                                        'Group1_Descriptive': desc_dict.get(f"{g1}_Mean_SD", "NA"),
                                        'Group2_Descriptive': desc_dict.get(f"{g2}_Mean_SD", "NA"),
                                        'Overall_p_value': format_p_value(p_val),
                                        'p_adj': format_p_value(p_adj),
                                        'Significance': get_significance_stars(p_adj),
                                        'meandiff': mean_g1 - mean_g2,  # grup1 − grup2 ortalama farkı
                                    })
                        else:
                            # Parametrik yol: ikili t testleri, Bonferroni düzeltmeli
                            ph_result = sp.posthoc_ttest(long_data, val_col='value', group_col='group',
                                                         p_adjust='bonferroni')
                            for gi in range(len(ph_result.columns)):
                                for gj in range(gi + 1, len(ph_result.columns)):
                                    g1, g2 = ph_result.columns[gi], ph_result.columns[gj]
                                    p_adj = ph_result.loc[g1, g2]

                                    mean_g1 = long_data[long_data['group'] == g1]['value'].mean()
                                    mean_g2 = long_data[long_data['group'] == g2]['value'].mean()

                                    all_posthoc_results.append({
                                        'Analit_Sekme': sheet_name,
                                        'Metric': metric,
                                        'Time_Comparison': time_comp,
                                        'PostHoc_Test': 'T-test (Bonferroni)',
                                        'group1': g1, 'group2': g2,
                                        'Group1_Descriptive': desc_dict.get(f"{g1}_Mean_SD", "NA"),
                                        'Group2_Descriptive': desc_dict.get(f"{g2}_Mean_SD", "NA"),
                                        'Overall_p_value': format_p_value(p_val),
                                        'p_adj': format_p_value(p_adj),
                                        'Significance': get_significance_stars(p_adj),
                                        'meandiff': mean_g1 - mean_g2,
                                    })
                    except Exception as e:
                        # Post-hoc hesaplanamazsa (ör. tek gözlemli grup) bu karşılaştırma
                        # sessizce atlanır; ana test sonucu yine de kaydedilmiştir.
                        pass

        # =====================================================================
        # 4. SONUÇLARIN EXCEL'E YAZILMASI (her sekme için ayrı dosya)
        # =====================================================================
        if not all_anova_results:
            continue

        output_file_base = f"{sheet_name}_ANOVA_SONUCLARI.xlsx"
        output_excel_file = os.path.join(output_directory, output_file_base)

        with pd.ExcelWriter(output_excel_file, engine='openpyxl') as writer:
            pd.DataFrame(all_anova_results).to_excel(writer, sheet_name='Ana_Testler', index=False)
            if all_posthoc_results:
                pd.DataFrame(all_posthoc_results).to_excel(writer, sheet_name='PostHoc', index=False)
            else:
                pd.DataFrame({'Bilgi': ['p < 0.05 bulunamadı.']}).to_excel(writer, sheet_name='PostHoc', index=False)

        print(f"✅ BAŞARILI: '{output_excel_file}' kaydedildi.")

    except Exception as e:
        print(f"❌ HATA: '{sheet_name}' sekmesi işlenirken sorun: {e}")

print("\n🎉 Tüm istatistiksel analizler tamamlandı!")
