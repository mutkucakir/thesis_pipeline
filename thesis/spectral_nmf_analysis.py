# -*- coding: utf-8 -*-
"""
===============================================================================
 DYS YANSIMA ORANI SPEKTRUMLARININ NMF İLE AYRIŞTIRILMASI VE GRUP KARŞILAŞTIRMASI
===============================================================================

 AMAÇ
   Yansıma oranı spektrumları negatif olmayan matris çarpanlarına ayırma
   (NMF) ile 5 spektral bileşene ayrılır. Her örneğin bileşen katkıları
   (W matrisi) gruplar arasında karşılaştırılır.

 GİRDİ
   Excel/CSV: 'nm' sütunu (dalga boyu) ve her örnek için bir sütun.
   Örnek adı biçimi: <grup><n>_t<zaman>  (grup: kontrol, ir, irp, p;
   ör. 'irp3_t1'). Gruplar 'Kontrol', 'IR', 'P', 'IRP' olarak etiketlenir.
   Eksik değerler dalga boyu ekseninde doğrusal enterpolasyonla, uçlarda
   en yakın değerle doldurulur.

 ÖN İŞLEM
   Alan normalizasyonu: her spektrum kendi toplamına bölünür (toplam = 1).
   Toplamı ≤ 0 olan spektrum sıfır olarak kalır. NMF negatif olmayan veri
   gerektirir.

 NMF
   5 bileşen, rastgele başlangıç (random_state = 0, tekrarlanabilir),
   en fazla 1000 yineleme. X ≈ W · H; H = bileşen spektrumları,
   W = her örnekteki bileşen katkıları. Her bileşenin tepe dalga boyu,
   H'deki en büyük değerin dalga boyudur.

 AYKIRI DEĞER KONTROLÜ
   Her grup × zaman alt kümesinde, her bileşen için ortalamadan ±3 SS
   dışındaki katkılar aranır.
   NOT: n gözlemli bir örneklemde örneklem SS'siyle hesaplanan z değeri en
   fazla (n − 1)/√n olabilir; n ≤ 10 için bu değer 3'ten küçüktür. Grup ×
   zaman alt kümeleri 10'dan küçük olduğundan bu kontrol hiçbir örneği
   çıkaramaz. (Ayrıca kod yapısı gereği her alt kümede yalnız son bileşenin
   sonucu korunur.)

 İSTATİSTİK (her bileşen için)
   Bileşen katkısı ~ grup, tek yönlü ANOVA (OLS, tip II). Tüm zaman
   noktaları birlikte alınır; zaman ve tekrarlı ölçüm yapısı modele girmez,
   her örnek bağımsız kabul edilir. ANOVA p < 0,05 ise eşit varyanslı
   bağımsız t testleri + Bonferroni (tüm grup çiftleri).

 ÇIKTI
   Excel (çok sayfalı): bileşen tepe dalga boyları, aykırı değerler (varsa),
   bileşen katkıları, her bileşen için ANOVA tablosu ve Bonferroni sonuçları.
   Şekil: NMF bileşen spektrumları (betiğin çalıştığı klasöre, 300 dpi).

 GEREKSİNİMLER
   numpy, pandas, scikit-learn, statsmodels, matplotlib, seaborn, openpyxl
===============================================================================
"""

# --- 1. Gerekli Kütüphanelerin İçe Aktarılması ---
import pandas as pd
import numpy as np
import re
import warnings

# Grafik Kütüphaneleri
import matplotlib.pyplot as plt
import seaborn as sns

# NMF Modeli
from sklearn.decomposition import NMF

# İstatistiksel Testler
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import MultiComparison


def export_unmixing_results_to_excel(writer, output_filename, outliers, contribution_df, analysis_results,
                                     peak_wavelengths_df):
    """
    Tepe dalga boyları, aykırı değerler, bileşen katkıları, ANOVA tabloları
    ve Bonferroni sonuçlarını çok sayfalı Excel'e yazar. Bonferroni
    sonuçları statsmodels çıktısından grup çifti tablosuna çevrilir; çift
    sırası, statsmodels'in kullandığı alfabetik grup sırasıyla aynıdır.
    """
    print(f"\n--- Tüm ayrıştırma sonuçları {output_filename} dosyasına aktarılıyor ---")

    peak_wavelengths_df.to_excel(writer, sheet_name='NMF_Bilesen_Pikleri', index=False)

    if not outliers.empty:
        outliers.to_excel(writer, sheet_name='Cikarilan_Aykiri_Degerler', index=False)

    contribution_df.to_excel(writer, sheet_name='Bilesen_Katkilari', index=False)

    for component_name, results in analysis_results.items():
        display_name = component_name.replace('Comp_', 'Bilesen_')
        results['anova'].to_excel(writer, sheet_name=f'ANOVA_{display_name}')

        if results['bonferroni'] is not None:
            # allpairtest çıktısı (demet) okunur bir tabloya çevrilir
            try:
                # Gruplar alfabetik sırada; çiftler (i < j) sırasıyla
                unique_groups = sorted(contribution_df['Group'].dropna().unique())
                pairs = []
                for gi in range(len(unique_groups)):
                    for gj in range(gi + 1, len(unique_groups)):
                        pairs.append((unique_groups[gi], unique_groups[gj]))

                # Demetten düzeltilmiş p değerleri ve red kararları
                p_values_corrected = results['bonferroni'][2]
                reject_decision = results['bonferroni'][1]

                # Excel'e yazılacak tablo
                bonf_list = []
                for idx, (g1, g2) in enumerate(pairs):
                    p_adj = p_values_corrected[idx]
                    rej = reject_decision[idx]

                    # Anlamlılık simgesi: *** p<0,001  ** p<0,01  * p<0,05
                    if p_adj < 0.001:
                        stars = '***'
                    elif p_adj < 0.01:
                        stars = '**'
                    elif p_adj < 0.05:
                        stars = '*'
                    else:
                        stars = 'ns'

                    bonf_list.append({
                        'Grup 1': g1,
                        'Grup 2': g2,
                        'Düzeltilmiş p Değeri': f"{p_adj:.4f}" if p_adj >= 0.0001 else "<0.0001",
                        'Anlamlı Fark Var Mı': 'Evet' if rej else 'Hayır',
                        'Anlamlılık Sembolü': stars
                    })

                bonf_df = pd.DataFrame(bonf_list)
            except Exception as e:
                # Dönüştürme başarısız olursa hata mesajı yazılır
                bonf_df = pd.DataFrame({'Hata': [f"Tablo dönüştürülemedi: {e}"]})

            bonf_df.to_excel(writer, sheet_name=f'Bonferroni_{display_name}', index=False)

    print(f"Başarıyla '{output_filename}' dosyasına kaydedildi.")


def main():
    """Veri okuma, ön işlem, NMF, aykırı değer kontrolü, istatistik ve
    Excel çıktısını sırayla çalıştırır."""
    # --- Yapılandırma / Konfigürasyon ---
    file_name = r"VERI_DOSYASI.xlsx"                    # yansıma oranı spektrumları
    output_excel_file = 'DYS_NMF_sonuclari.xlsx'          # sonuç dosyası
    n_components_to_find = 5                             # NMF bileşen sayısı

    # Grafik görsel tarz ayarları
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    warnings.filterwarnings("ignore")

    print("--- Spektral Ayrıştırma ve İstatistiki Analiz Başlatılıyor ---")

    # --- 2. Veri Yükleme ve Ön İşleme ---
    try:
        if file_name.endswith('.xlsx'):
            df = pd.read_excel(file_name)
        else:
            df = pd.read_csv(file_name)
        print(f"Veri başarıyla yüklendi: '{file_name}'.")
    except FileNotFoundError:
        print(f"HATA: '{file_name}' dosyası bulunamadı.")
        return

    df = df.interpolate(method='linear', axis=0).bfill().ffill()
    df_wide = df.set_index('nm').T
    wavelengths = df_wide.columns.values
    data = df_wide.reset_index().rename(columns={'index': 'SampleName'})

    def parse_name(name):
        match = re.match(r'^(kontrol|ir|p|irp)(\d+)_t(\d+)$', name)
        if match:
            group, _, time = match.groups()
            group_name = 'Kontrol' if group == 'kontrol' else group.upper()
            return group_name, f"t{time}"
        return 'Unknown', 'Unknown'

    parsed_info = data['SampleName'].apply(parse_name)
    data['Group'] = [info[0] for info in parsed_info]
    data['Time'] = [info[1] for info in parsed_info]
    data = data[data['Group'] != 'Unknown']

    metadata = data[['SampleName', 'Group', 'Time']]
    X_raw = data[wavelengths].values

    # Alan normalizasyonu: her spektrum kendi toplamına bölünür (toplam = 1)
    X_processed_nmf = np.zeros_like(X_raw)
    for i in range(X_raw.shape[0]):
        spectrum = X_raw[i, :]
        total_area = np.sum(spectrum)
        if total_area > 0:
            X_processed_nmf[i, :] = spectrum / total_area

    print("Veri yükleme ve ön işleme tamamlandı.")

    # --- 3. NMF Analizinin Çalıştırılması ---
    print(f"\nNMF modeli {n_components_to_find} bileşen için çalıştırılıyor...")
    model = NMF(n_components=n_components_to_find, init='random', random_state=0, max_iter=1000)
    W = model.fit_transform(X_processed_nmf)
    H = model.components_
    print("NMF model uyumu tamamlandı.")

    # --- 4. Pik Dalga Boylarının Tespiti ve Raporlanması ---
    print("\n--- NMF Bileşen Pik Dalga Boyları ---")
    peak_info = []
    for i in range(n_components_to_find):
        peak_index = np.argmax(H[i, :])
        peak_wavelength = wavelengths[peak_index]
        peak_info.append({
            'Bileşen': f'Bileşen {i + 1}',
            'Pik_Dalga_Boyu_nm': f"{peak_wavelength:.2f}"
        })
    peak_wavelengths_df = pd.DataFrame(peak_info)
    print(peak_wavelengths_df.to_string(index=False))

    # --- 5. Spektral Bileşen Grafiğinin Üretilmesi ---
    print("\nSpektral bileşen grafiği üretiliyor...")
    palette = sns.color_palette("colorblind", n_components_to_find)
    linestyles = ['-', '--', ':', '-.']

    plt.figure(figsize=(12, 6))
    for i in range(n_components_to_find):
        plt.plot(wavelengths, H[i, :],
                 label=f'Bileşen {i + 1}',
                 color=palette[i],
                 linestyle=linestyles[i % len(linestyles)],
                 linewidth=2)

    plt.title(f'NMF ile Ayrıştırılan Spektral Bileşenler', fontsize=16, weight='bold')
    plt.xlabel('Dalga Boyu (nm)', fontsize=12)
    plt.ylabel('Bağıl Şiddet (A.U.)', fontsize=12)
    plt.legend()
    plt.savefig('n4mf_components_plot.png', dpi=300, bbox_inches='tight')
    print("Grafik kaydedildi: 'n4mf_components_plot.png'")

    # --- 6. Aykırı değer kontrolü (grup × zaman, ±3 SS; bkz. modül notu) ---
    component_columns = [f'Comp_{i + 1}' for i in range(n_components_to_find)]
    contribution_df = pd.DataFrame(W, columns=component_columns)
    contribution_df = pd.concat([metadata.reset_index(drop=True), contribution_df], axis=1)

    print("\n--- Aykırı Değer Analizi Yapılıyor (Grup x Zaman Bazlı) ---")
    is_outlier = pd.Series(False, index=contribution_df.index)
    grouped = contribution_df.groupby(['Group', 'Time'])

    for (group, time), group_data in grouped:
        for component in component_columns:
            mean = group_data[component].mean()
            std = group_data[component].std()

            if std == 0:
                continue

            cut_off = std * 3
            lower, upper = mean - cut_off, mean + cut_off
            outlier_condition = (group_data[component] < lower) | (group_data[component] > upper)
            is_outlier.update(outlier_condition)

    outliers = contribution_df[is_outlier]

    if not outliers.empty:
        print(f"Tespit edilen ve silinen aykırı değer sayısı: {len(outliers)}")
        print(outliers.to_string())
        contribution_df_no_outliers = contribution_df[~is_outlier].reset_index(drop=True)
    else:
        print("Gruplar içinde 3-sigma kuralına göre aykırı değer bulunamadı.")
        contribution_df_no_outliers = contribution_df.copy()

    print(f"İstatistiki analiz {len(contribution_df_no_outliers)} örnek ile devam edecek.")

    # --- 7. Her bileşen için grup karşılaştırması (tüm zaman noktaları birlikte) ---
    print("\n--- Bileşen Katkıları Üzerinde İstatistiki Analiz Çalıştırılıyor ---")
    analysis_results = {}

    for component in component_columns:
        display_name = component.replace('Comp_', 'Bileşen ')
        print("\n=======================================================")
        print(f"    ANALİZ EDİLEN: {display_name}")
        print("=======================================================")

        # Tek yönlü ANOVA: katkı ~ grup
        model = ols(f'{component} ~ C(Group)', data=contribution_df_no_outliers).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)
        p_value_anova = anova_table['PR(>F)']['C(Group)']

        print(f"Grup etkisi için Tek Yönlü ANOVA p-değeri: {p_value_anova:.6f}")

        bonferroni_results = None
        if p_value_anova < 0.05:
            print("ANOVA anlamlı çıktı. Bonferroni post-hoc çoklu karşılaştırma testi çalıştırılıyor...")

            # Tüm grup çiftleri için eşit varyanslı t testi
            mc = MultiComparison(
                data=contribution_df_no_outliers[component],
                groups=contribution_df_no_outliers['Group']
            )
            # Bonferroni düzeltmesi (tüm çiftler üzerinden)
            bonferroni_results = mc.allpairtest(sm.stats.ttest_ind, method='bonferroni')[1]
            print(bonferroni_results)
        else:
            print("ANOVA anlamlı değil; gruplar arası fark tespit edilemedi.")

        # Sonuçlar Excel fonksiyonu için saklanır
        analysis_results[component] = {'anova': anova_table, 'bonferroni': bonferroni_results}

    # --- 8. Tüm Sonuçların Excel Dosyasına Yazdırılması ---
    with pd.ExcelWriter(output_excel_file, engine='openpyxl') as writer:
        export_unmixing_results_to_excel(
            writer=writer,
            output_filename=output_excel_file,
            outliers=outliers,
            contribution_df=contribution_df_no_outliers,
            analysis_results=analysis_results,
            peak_wavelengths_df=peak_wavelengths_df
        )

    print("\n\n--- İstatistiki Analiz Başarıyla Tamamlandı ---")


if __name__ == '__main__':
    main()