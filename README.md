# thesis_pipeline

Sıçan karaciğerinde iskemi-reperfüzyon ve subhepatotoksik parasetamol modelinin çok kipli optik görüntülemeyle izlendiği doktora tezinde kullanılan analiz kodları. Betikler dört ölçüm hattını kapsar: filtreli CMOS görüntüleme sistemi (GOGS) ile NADH, FAD, HbO₂ ve dHb ölçümü; termal kamera ile yüzey sıcaklığı; diffüz yansıma spektroskopisi (DYS); ve bunların gruplar arası istatistiği. Her betiğin başında yöntem, girdi ve çıktılar Türkçe olarak açıklanmıştır. Klasör yolları `VERI_KLASORU` / `VERI_DOSYASI` olarak bırakılmıştır, çalıştırmadan önce düzenlenmelidir. Ham veriler bu depoda yer almaz.

**Çalışma sırası**

- **Kalibrasyon:** `absorbance_conv.py` → `Calibration_Validation.py`
- **GOGS:** `Fluoro_ROI_Select.py` → `Fluoro_Intensity_Calibration.py` (→ `pivottable_organizer.py`)
  - Görüntü karşılaştırma: `ORR_StO2_Matrix_Maker.py` → `ORR_StO2_matrix_comparisons.py` → `matrix_stat_analysis.py`
  - Görüntü karşılaştırma: `fluoro_metrics_wholemain.py` → `fluoro_stat_analysis.py`
- **Termal:** `Thermal_ROI_Select.py` → `Thermal_RGB_to_Temperature.py` → `therm_comp.py` → `thermal_stat_analysis.py`
- **DYS:** `spectral_pca_analysis.py`, `spectral_nmf_analysis.py`

Kurulum: `pip install -r requirements.txt` (Python 3.14).
