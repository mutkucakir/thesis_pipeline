# -*- coding: utf-8 -*-
"""
===============================================================================
 DYS YANSIMA ORANI SPEKTRUMLARI: PCA VE DALGA BOYU BAZINDA GRUP KARŞILAŞTIRMASI
===============================================================================

 AMAÇ
   Diffüz yansıma spektroskopisi (DYS) yansıma oranı spektrumları ön
   işlemden geçirilir; temel bileşen analizi (PCA) ile özetlenir ve gruplar
   (K, IR, PAR, IRP) hem PC skorları hem tek tek dalga boyları üzerinden
   karşılaştırılır.

 GİRDİ
   Excel/CSV: 'nm' sütunu (dalga boyu) ve her örnek için bir sütun.
   Örnek adı biçimi: <grup><n>_t<zaman>  (grup: kontrol, ir, irp, p ya da
   par; ör. 'irp3_t1'). 'p' ve 'par' PAR grubuna, 'kontrol' K'ya eşlenir.
   Eksik değerler dalga boyu ekseninde doğrusal enterpolasyonla, uçlarda
   en yakın değerle doldurulur.

 ÖN İŞLEM (her spektrum için)
   1. SNV: (spektrum − ortalama) / SS
   2. Doğrusal eğilim çıkarma (detrend)
   3. PCA öncesi her dalga boyu tüm örnekler üzerinden standartlaştırılır
      (StandardScaler: ortalama 0, SS 1)

 ANALİZLER
   A. PCA (2 bileşen). Aykırı değer: PC1 ya da PC2 skoru tüm örneklerin
      ortalamasından ±3 SS dışında olan örnek. Aykırı değerler YALNIZ PC
      skoru analizlerinden çıkarılır; PCA modeli ve dalga boyu analizleri
      tüm örneklerle yapılır.
   B. PC1 ve PC2 skorları için iki yönlü ANOVA (OLS, tip II kareler
      toplamı): grup, zaman ve grup×zaman. Tekrarlı ölçüm yapısı modele
      alınmaz; her örnek bağımsız kabul edilir.
   C. Grup post-hoc: PC1 ya da PC2'de grup etkisi p < 0,05 ise, grup p
      değeri daha küçük olan bileşende tüm zaman noktaları birlikte
      alınarak eşit varyanslı bağımsız t testleri + Bonferroni (6 çift).
      'meandiff' = grup2 ortalaması − grup1 ortalaması.
   D. Zaman post-hoc: her grup içinde PC2 ~ zaman tek yönlü ANOVA; p < 0,05
      ise zaman noktaları arasında bağımsız (eşleştirilmemiş) t testleri +
      Bonferroni. Bu adım yalnız PC2 için yapılır.
   E. Dalga boyu bazında: ön işlemli spektrumda her dalga boyunda dört grup
      tek yönlü ANOVA ile karşılaştırılır (tüm zaman noktaları birlikte);
      p değerleri Benjamini-Hochberg FDR ile düzeltilir.
   F. FDR-anlamlı dalga boylarında, her zaman noktası için ayrı ayrı 6 grup
      çifti Mann-Whitney U testiyle karşılaştırılır; Bonferroni düzeltmesi
      her dalga boyunda 6 çift üzerinden yapılır (dalga boyları arasında
      ek düzeltme yoktur). Bir grupta 2'den az örnek varsa p = 1.
      Arasında 2 nm'den az fark olan anlamlı dalga boyları aralık olarak
      birleştirilir.

 ÇIKTI
   Excel (çok sayfalı): aykırı değerler, PCA skorları ve yükleri, dalga boyu
   ANOVA sonuçları (tümü / anlamlılar / aralıklar), PC1 ve PC2 ANOVA
   tabloları, grup ve zaman post-hoc sonuçları, zaman noktası bazında ikili
   dalga boyu karşılaştırmaları (özet ve ayrıntı).
   Şekiller (betiğin çalıştığı klasöre, 300 dpi): PCA skor grafiği, yük
   grafiği, dalga boyu p değeri grafiği, zaman noktalarına göre ortalama
   spektrumlar (± SS, ddof=0) ve anlamlı bölgelerin gölgelendirmesi.

 GEREKSİNİMLER
   numpy, pandas, scipy, scikit-learn, statsmodels, matplotlib, seaborn,
   openpyxl
===============================================================================
"""

import pandas as pd
import numpy as np
import re
import warnings
from itertools import combinations

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.signal import detrend

from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from statsmodels.formula.api import ols


# =============================================================================
# FONKSİYON: Bonferroni düzeltmeli ikili t testleri
# =============================================================================
def bonferroni_posthoc(data, val_col, group_col):
    """
    group_col'daki tüm grup çiftleri için eşit varyanslı bağımsız t testi
    yapar; p değerleri çift sayısı üzerinden Bonferroni ile düzeltilir.
    'meandiff' = grup2 ortalaması − grup1 ortalaması.
    Döndürür: group1, group2, meandiff, p-adj, reject sütunlu tablo.
    """
    groups = data[group_col].unique()
    pairs = list(combinations(groups, 2))

    results = []
    raw_p_values = []

    for g1, g2 in pairs:
        d1 = data[data[group_col] == g1][val_col]
        d2 = data[data[group_col] == g2][val_col]

        # Eşit varyanslı bağımsız örneklem t testi
        t_stat, p_val = stats.ttest_ind(d1, d2, equal_var=True)
        raw_p_values.append(p_val)

        results.append({
            'group1': g1,
            'group2': g2,
            'meandiff': d2.mean() - d1.mean(),
        })

    # Bonferroni düzeltmesi (tüm çiftler üzerinden)
    _, p_adj, _, _ = multipletests(raw_p_values, alpha=0.05, method='bonferroni')

    for i in range(len(results)):
        results[i]['p-adj'] = p_adj[i]
        results[i]['reject'] = p_adj[i] < 0.05

    return pd.DataFrame(results)


# =============================================================================
# FONKSİYON: Zaman noktası bazında, anlamlı dalga boylarında ikili grup karşılaştırması
# =============================================================================

def pairwise_wavelength_analysis_by_time(df_processed_full, wavelengths, sig_wavelengths):
    """Her zaman noktasında ve her anlamlı dalga boyunda (en yakın ölçülen
    dalga boyu alınır) 6 grup çifti Mann-Whitney U ile karşılaştırılır;
    Bonferroni düzeltmesi o dalga boyundaki 6 çift üzerinden yapılır.
    Döndürür: (ayrıntı tablosu, çift başına anlamlı dalga boyu aralıkları özeti)."""
    groups = ['K', 'IR', 'IRP', 'PAR']
    pairs = list(combinations(groups, 2))
    pair_labels = [f"{g1}_vs_{g2}" for g1, g2 in pairs]
    time_points = sorted(df_processed_full['Time'].unique())

    all_detail_rows = []
    summary_rows = []

    for time in time_points:
        df_time = df_processed_full[df_processed_full['Time'] == time].copy()

        for wl in sig_wavelengths:
            col = min(wavelengths, key=lambda x: abs(x - wl))
            group_data = {g: df_time[df_time['Group'] == g][col].values for g in groups}

            row = {'Time': time, 'Wavelength': round(wl, 3)}
            raw_p = []

            for g1, g2 in pairs:
                d1, d2 = group_data.get(g1, np.array([])), group_data.get(g2, np.array([]))
                if len(d1) >= 2 and len(d2) >= 2:
                    _, p = stats.mannwhitneyu(d1, d2, alternative='two-sided')
                else:
                    p = 1.0
                raw_p.append(p)

            # Bonferroni: bu dalga boyundaki 6 çift üzerinden
            _, corrected_p, _, _ = multipletests(raw_p, alpha=0.05, method='bonferroni')

            for label, p_corr in zip(pair_labels, corrected_p):
                row[f'{label}_p_bonf'] = round(float(p_corr), 5)
                row[f'{label}_sig'] = bool(p_corr < 0.05)

            all_detail_rows.append(row)

        time_detail = pd.DataFrame([r for r in all_detail_rows if r['Time'] == time])

        for label, (g1, g2) in zip(pair_labels, pairs):
            sig_mask = time_detail[f'{label}_sig'] == True
            sig_wls = time_detail.loc[sig_mask, 'Wavelength'].values
            n_sig = len(sig_wls)

            if n_sig == 0:
                ranges_str = '-'
            else:
                ranges = []
                start = end = sig_wls[0]
                for w in sig_wls[1:]:
                    if w - end < 2:
                        end = w
                    else:
                        ranges.append(f"{start:.2f}" if start == end else f"{start:.2f}-{end:.2f}")
                        start = end = w
                ranges.append(f"{start:.2f}" if start == end else f"{start:.2f}-{end:.2f}")
                ranges_str = ' | '.join(ranges)

            summary_rows.append({
                'Time': time,
                'Pair': label,
                'Group1': g1,
                'Group2': g2,
                'N_Significant_Wavelengths': n_sig,
                'Significant_Ranges_nm': ranges_str
            })

    detail_df = pd.DataFrame(all_detail_rows)
    summary_df = pd.DataFrame(summary_rows).sort_values(
        ['Time', 'N_Significant_Wavelengths'], ascending=[True, False]
    )

    return detail_df, summary_df


# =============================================================================
# FONKSİYON: Zaman noktalarına göre ortalama spektrumlar ve anlamlılık şeritleri
# =============================================================================

def plot_time_based_mean_spectra(df_processed_full, wavelengths, pairwise_detail_df):
    """Her zaman noktası için ayrı panel: grupların ön işlemli (SNV + detrend)
    ortalama spektrumu ± SS (ddof=0). İkili karşılaştırmada anlamlı çıkan
    dalga boyları çift rengine göre gölgelendirilir."""
    import matplotlib.lines as mlines
    import matplotlib.patches as mpatches

    times = sorted(df_processed_full['Time'].unique())
    groups = ['K', 'IR', 'PAR', 'IRP']

    colors = {'K': '#03a103', 'IR': '#997986', 'PAR': '#7a49c9', 'IRP': '#b03864'}

    pair_styles = {
        'K_vs_IR': {'color': 'forestgreen', 'label': 'K vs IR'},
        'K_vs_IRP': {'color': 'gold', 'label': 'K vs IRP'},
        'K_vs_PAR': {'color': 'yellowgreen', 'label': 'K vs PAR'},
        'IR_vs_IRP': {'color': 'darkcyan', 'label': 'IR vs IRP'},
        'IR_vs_PAR': {'color': 'deepskyblue', 'label': 'IR vs PAR'},
        'IRP_vs_PAR': {'color': 'lightpink', 'label': 'IRP vs PAR'}
    }

    fig, axes = plt.subplots(1, len(times), figsize=(18, 6.5), sharey=True)
    plt.subplots_adjust(bottom=0.25)

    for i, time_pt in enumerate(times):
        ax = axes[i]
        df_t = df_processed_full[df_processed_full['Time'] == time_pt]

        for g in groups:
            g_data = df_t[df_t['Group'] == g][wavelengths].values
            if g_data.shape[0] > 0:
                mean_spec = np.mean(g_data, axis=0)
                std_spec = np.std(g_data, axis=0)
                ax.plot(wavelengths, mean_spec, color=colors[g], lw=2)
                ax.fill_between(wavelengths, mean_spec - std_spec, mean_spec + std_spec,
                                color=colors[g], alpha=0.1)

        if pairwise_detail_df is not None and not pairwise_detail_df.empty:
            time_detail = pairwise_detail_df[pairwise_detail_df['Time'] == time_pt].copy()
            sig_cols = [c for c in time_detail.columns if c.endswith('_sig')]

            for col in sig_cols:
                if time_detail[col].any():
                    pair_name = col.replace('_sig', '')
                    style = pair_styles.get(pair_name, {'color': 'grey', 'label': pair_name})

                    full_sig_mask = np.zeros(len(wavelengths), dtype=bool)
                    sig_rows = time_detail[time_detail[col]]

                    for _, row in sig_rows.iterrows():
                        idx = np.argmin(np.abs(wavelengths - row['Wavelength']))
                        full_sig_mask[idx] = True

                    ax.fill_between(wavelengths, 0, 1,
                                    where=full_sig_mask,
                                    color=style['color'], alpha=0.5, transform=ax.get_xaxis_transform())

        time_map = {'T0': r'$T_0$', 'T1': r'$T_1$', 'T2': r'$T_2$'}
        formatted_time = time_map.get(time_pt, time_pt)
        ax.set_title(f'Zaman Noktası: {formatted_time}', fontsize=14, weight='bold')
        ax.set_xlabel('Dalga Boyu (nm)', fontsize=12)
        if i == 0:
            ax.set_ylabel('Yansıma (SNV sonrası)', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.4)

    legend_handles = []

    for g in groups:
        legend_handles.append(mlines.Line2D([], [], color=colors[g], lw=2.5, label=g))

    if pairwise_detail_df is not None and not pairwise_detail_df.empty:
        active_pairs = []
        all_sig_cols = [c for c in pairwise_detail_df.columns if c.endswith('_sig')]
        for col in all_sig_cols:
            if pairwise_detail_df[col].any():
                active_pairs.append(col.replace('_sig', ''))

        for pair in active_pairs:
            style = pair_styles.get(pair, {'color': 'grey', 'label': pair})
            patch = mpatches.Patch(color=style['color'], alpha=0.5, label=f"Anlamlı: {style['label']} ($p < 0.05$)")
            legend_handles.append(patch)

    fig.legend(handles=legend_handles, loc='lower center', bbox_to_anchor=(0.5, 0.02),
               ncol=min(len(legend_handles), 5), fontsize=11, frameon=True, borderpad=0.8, columnspacing=1.5)

    plt.savefig('mean_spectra_with_shading_by_time3.png', dpi=300, bbox_inches='tight')
    plt.close()


# =============================================================================
# SONUÇLARIN EXCEL'E YAZILMASI
# =============================================================================

def export_results_to_excel(writer, output_filename, anova_pc1, anova_pc2, bonf_results_group,
                            pca_scores, pca_loadings, outliers, t_test_df, t_test_significant_df,
                            t_test_ranges_df, time_analysis_results,
                            pairwise_detail_df=None, pairwise_summary_df=None):
    print("\n--- Tüm istatistiksel sonuçlar Excel'e aktarılıyor ---")

    if not outliers.empty:
        outliers.to_excel(writer, sheet_name='Removed_Outliers', index=False)

    pca_scores.to_excel(writer, sheet_name='PCA_Scores_No_Outliers', index=False)
    pca_loadings.to_excel(writer, sheet_name='PCA_Loadings', index=False)
    t_test_df.to_excel(writer, sheet_name='ANOVA_All_Groups_Wavelengths', index=False)

    if not t_test_significant_df.empty:
        t_test_significant_df.to_excel(writer, sheet_name='ANOVA_Significant_Only', index=False)

    if not t_test_ranges_df.empty:
        t_test_ranges_df.to_excel(writer, sheet_name='ANOVA_Significant_Ranges', index=False)

    anova_pc1.to_excel(writer, sheet_name='ANOVA_PC1_Results')
    anova_pc2.to_excel(writer, sheet_name='ANOVA_PC2_Results')

    # Grup post-hoc (Bonferroni) sonuçları
    if bonf_results_group is not None and not bonf_results_group.empty:
        bonf_results_group.to_excel(writer, sheet_name='Bonferroni_Group_Results', index=False)

    if time_analysis_results:
        all_time_bonf_df = pd.concat(time_analysis_results)
        all_time_bonf_df.to_excel(writer, sheet_name='Time_Analysis_By_Group', index=False)

    if pairwise_summary_df is not None and not pairwise_summary_df.empty:
        pairwise_summary_df.to_excel(writer, sheet_name='Pairwise_Summary_ByTime', index=False)

    if pairwise_detail_df is not None and not pairwise_detail_df.empty:
        pairwise_detail_df.to_excel(writer, sheet_name='Pairwise_Detail_ByTime', index=False)

    print(f"Sonuçlar başarıyla '{output_filename}' dosyasına kaydedildi.")


# =============================================================================
# MAIN
# =============================================================================

def main():
    file_name = r"VERI_DOSYASI.xlsx"                 # yansıma oranı spektrumları
    output_excel_file = r"DYS_PCA_sonuclari.xlsx"     # sonuç dosyası

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    warnings.filterwarnings("ignore")

    print("--- Reflection Ratio Analizi Başlıyor ---")

    try:
        df = pd.read_excel(file_name) if file_name.endswith('.xlsx') else pd.read_csv(file_name)
    except Exception as e:
        print(f"Yükleme hatası: {e}")
        return

    # Eksik değerler: dalga boyu ekseninde doğrusal enterpolasyon, uçlarda en yakın değer
    df = df.interpolate(method='linear', axis=0).bfill().ffill()

    # Satır = örnek, sütun = dalga boyu
    df_wide = df.set_index('nm').T
    wavelengths = df_wide.columns.values
    data = df_wide.reset_index().rename(columns={'index': 'SampleName'})

    def parse_name(name):
        # "p1_t0" VEYA "par1_t0" -> her ikisi de kabul edilir, ikisi de "PAR" grubuna eşlenir.
        match = re.match(r'^(kontrol|irp|ir|par|p)(\d+)_t(\d+)$', name, re.IGNORECASE)
        if match:
            group, _, time = match.groups()
            group = group.lower()
            if group == 'kontrol':
                group_name = 'K'
            elif group in ('p', 'par'):
                group_name = 'PAR'
            else:
                group_name = group.upper()
            return group_name, f"T{time}"
        return 'Unknown', 'Unknown'

    parsed_info = data['SampleName'].apply(parse_name)
    data['Group'] = [info[0] for info in parsed_info]
    data['Time'] = [info[1] for info in parsed_info]
    data = data[data['Group'] != 'Unknown']

    metadata = data[['SampleName', 'Group', 'Time']]
    X_raw = data[wavelengths].values

    # 1. SNV: her spektrum kendi ortalaması ve SS'siyle standartlaştırılır
    X_snv = np.zeros_like(X_raw)
    for i in range(X_raw.shape[0]):
        spectrum = X_raw[i, :]
        std_dev = np.std(spectrum)
        X_snv[i, :] = (spectrum - np.mean(spectrum)) / std_dev if std_dev != 0 else np.zeros_like(spectrum)

    # 2. Doğrusal eğilim çıkarma
    X_processed = detrend(X_snv, axis=1, type='linear')
    X_processed = np.nan_to_num(X_processed)

    # 3. Her dalga boyu örnekler üzerinden standartlaştırılır, sonra 2 bileşenli PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_processed)

    pca = PCA(n_components=2)
    principal_components = pca.fit_transform(X_scaled)
    explained_variance = pca.explained_variance_ratio_

    pca_df = pd.DataFrame(data=principal_components, columns=['PC1', 'PC2'])
    pca_df = pd.concat([pca_df, metadata.reset_index(drop=True)], axis=1)

    # Aykırı değer: PC1 ya da PC2 skoru ortalamadan ±3 SS dışında
    pc1_mean, pc1_std = pca_df['PC1'].mean(), pca_df['PC1'].std()
    pc2_mean, pc2_std = pca_df['PC2'].mean(), pca_df['PC2'].std()

    outliers = pca_df[
        (pca_df['PC1'] < pc1_mean - 3 * pc1_std) | (pca_df['PC1'] > pc1_mean + 3 * pc1_std) |
        (pca_df['PC2'] < pc2_mean - 3 * pc2_std) | (pca_df['PC2'] > pc2_mean + 3 * pc2_std)
        ]

    if not outliers.empty:
        pca_df_no_outliers = pca_df.drop(outliers.index).reset_index(drop=True)
    else:
        pca_df_no_outliers = pca_df.copy()

    # PCA skor grafiği (aykırı değerler hariç)
    plt.figure(figsize=(11, 9))
    plot_df = pca_df_no_outliers.rename(columns={'Group': 'Grup', 'Time': 'Zaman'})
    plot_df['Zaman'] = plot_df['Zaman'].replace({'T0': r'$T_0$', 'T1': r'$T_1$', 'T2': r'$T_2$'})

    custom_palette = {'K': '#2ca02c', 'IR': '#d62728', 'PAR': '#1f77b4', 'IRP': '#9467bd'}

    sns.scatterplot(data=plot_df, x='PC1', y='PC2', hue='Grup', style='Zaman',
                    palette=custom_palette, s=180, alpha=0.9, edgecolor='black',
                    markers=['o', 's', '^'], linewidth=1.5)

    plt.title('Temel Bileşen Analizi (PCA)', fontsize=16, weight='bold')
    plt.xlabel(f'PC1 ({explained_variance[0] * 100:.2f}%)', fontsize=12)
    plt.ylabel(f'PC2 ({explained_variance[1] * 100:.2f}%)', fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', markerscale=1.1, labelspacing=1.4)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.axhline(0, color='grey', lw=1, linestyle='dashed')
    plt.axvline(0, color='grey', lw=1, linestyle='dashed')
    plt.savefig('ratio_pca_plot_no_outliers3.png', dpi=300, bbox_inches='tight')

    # PCA yükleri ve grafiği
    loadings = pca.components_
    loading_df = pd.DataFrame(loadings.T, columns=['PC1_Loading', 'PC2_Loading'], index=wavelengths)
    loading_df.index.name = 'Wavelength'

    plt.figure(figsize=(12, 6))
    plt.plot(wavelengths, loadings[0, :], label=f'PC1 ({explained_variance[0] * 100:.1f}%)')
    plt.plot(wavelengths, loadings[1, :], label=f'PC2 ({explained_variance[1] * 100:.1f}%)')
    plt.title('PCA Yük Değerleri', fontsize=16, weight='bold')
    plt.xlabel('Dalga Boyu (nm)', fontsize=12)
    plt.ylabel('Yük Değerleri', fontsize=12)
    plt.legend()
    plt.axhline(0, color='black', lw=0.5)
    plt.savefig('ratio_loading_plot3.png', dpi=300, bbox_inches='tight')

    # Dalga boyu bazında grup karşılaştırması (ön işlemli spektrum, tüm örnekler)
    df_processed_full = pd.concat([metadata.reset_index(drop=True),
                                   pd.DataFrame(X_processed, columns=wavelengths)], axis=1)

    g_k = df_processed_full[df_processed_full['Group'] == 'K'][wavelengths].values
    g_ir = df_processed_full[df_processed_full['Group'] == 'IR'][wavelengths].values
    g_par = df_processed_full[df_processed_full['Group'] == 'PAR'][wavelengths].values
    g_irp = df_processed_full[df_processed_full['Group'] == 'IRP'][wavelengths].values

    p_values = [stats.f_oneway(g_k[:, i], g_ir[:, i], g_par[:, i], g_irp[:, i])[1]
                for i in range(len(wavelengths))]
    # Benjamini-Hochberg FDR düzeltmesi (tüm dalga boyları üzerinden)
    _, p_values_corrected, _, _ = multipletests(p_values, alpha=0.05, method='fdr_bh')

    t_test_df = pd.DataFrame({
        'Wavelength': wavelengths,
        'P_Value': p_values,
        'P_Value_Corrected_FDR': p_values_corrected,
        'Is_Significant': p_values_corrected < 0.05
    })
    t_test_significant_df = t_test_df[t_test_df['Is_Significant']].copy()

    # Arasında 2 nm'den az fark olan anlamlı dalga boyları aralık olarak birleştirilir
    t_test_ranges_df = pd.DataFrame(columns=['Significant_Range_nm'])
    if not t_test_significant_df.empty:
        sig_ranges = []
        wl_vals = t_test_significant_df['Wavelength'].values
        start = end = wl_vals[0]
        for w in wl_vals[1:]:
            if w - end < 2:
                end = w
            else:
                sig_ranges.append(f"{start:.2f}" if start == end else f"{start:.2f} - {end:.2f}")
                start = end = w
        sig_ranges.append(f"{start:.2f}" if start == end else f"{start:.2f} - {end:.2f}")
        t_test_ranges_df = pd.DataFrame(sig_ranges, columns=['Significant_Range_nm'])

    plt.figure(figsize=(12, 6))
    plt.plot(wavelengths, -np.log10(p_values_corrected), color='darkslateblue', lw=1.5)
    plt.axhline(-np.log10(0.05), color='red', linestyle='--', label='$p$ = 0,05')
    plt.title('Gruplar Arası Dalga Boylarının İstatistiksel Anlamlılığı (ANOVA)', fontsize=14, weight='bold')
    plt.xlabel('Dalga Boyu (nm)', fontsize=10)
    plt.ylabel(r'$-\log_{10}(\text{FDR ile düzeltilmiş } p)$', fontsize=10)
    plt.legend()
    plt.savefig('ratio_p_value_plot3.png', dpi=300, bbox_inches='tight')

    # PC skorları için iki yönlü ANOVA (grup, zaman, etkileşim; tip II)
    model_pc1 = ols("PC1 ~ C(Group) + C(Time) + C(Group):C(Time)", data=pca_df_no_outliers).fit()
    anova_table_pc1 = sm.stats.anova_lm(model_pc1, typ=2)
    model_pc2 = ols("PC2 ~ C(Group) + C(Time) + C(Group):C(Time)", data=pca_df_no_outliers).fit()
    anova_table_pc2 = sm.stats.anova_lm(model_pc2, typ=2)

    # Grup post-hoc: grup etkisi anlamlıysa, grup p değeri küçük olan PC'de
    p_val_group_pc1 = anova_table_pc1['PR(>F)']['C(Group)']
    p_val_group_pc2 = anova_table_pc2['PR(>F)']['C(Group)']
    bonf_results_group = None

    if p_val_group_pc1 < 0.05 or p_val_group_pc2 < 0.05:
        target_pc = 'PC1' if p_val_group_pc1 < p_val_group_pc2 else 'PC2'
        bonf_results_group = bonferroni_posthoc(pca_df_no_outliers, target_pc, 'Group')

    # Zaman post-hoc: her grupta PC2 ~ zaman; anlamlıysa zamanlar arası t testleri
    time_analysis_results = []
    for group in pca_df_no_outliers['Group'].unique():
        group_data = pca_df_no_outliers[pca_df_no_outliers['Group'] == group]
        if len(group_data['Time'].unique()) > 1:
            time_model = ols('PC2 ~ C(Time)', data=group_data).fit()
            time_anova = sm.stats.anova_lm(time_model, typ=2)
            if time_anova['PR(>F)']['C(Time)'] < 0.05:
                # Zaman noktaları arasında Bonferroni düzeltmeli bağımsız t testleri
                bonf_df_time = bonferroni_posthoc(group_data, 'PC2', 'Time')
                bonf_df_time['Group'] = group
                time_analysis_results.append(bonf_df_time)

    # FDR-anlamlı dalga boylarında zaman noktası bazında ikili karşılaştırma
    pairwise_detail_df = pd.DataFrame()
    pairwise_summary_df = pd.DataFrame()

    if not t_test_significant_df.empty:
        sig_wavelengths = t_test_significant_df['Wavelength'].values
        pairwise_detail_df, pairwise_summary_df = pairwise_wavelength_analysis_by_time(
            df_processed_full, wavelengths, sig_wavelengths
        )

    plot_time_based_mean_spectra(df_processed_full, wavelengths, pairwise_detail_df)

    with pd.ExcelWriter(output_excel_file, engine='openpyxl') as writer:
        export_results_to_excel(
            writer=writer,
            output_filename=output_excel_file,
            anova_pc1=anova_table_pc1,
            anova_pc2=anova_table_pc2,
            bonf_results_group=bonf_results_group,
            pca_scores=pca_df_no_outliers,
            pca_loadings=loading_df.reset_index(),
            outliers=outliers,
            t_test_df=t_test_df,
            t_test_significant_df=t_test_significant_df,
            t_test_ranges_df=t_test_ranges_df,
            time_analysis_results=time_analysis_results,
            pairwise_detail_df=pairwise_detail_df,
            pairwise_summary_df=pairwise_summary_df
        )


if __name__ == '__main__':
    main()