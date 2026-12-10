# -*- coding: utf-8 -*-
"""
===============================================================================
 KALİBRASYON EĞRİLERİ VE BİRİNİ-DIŞARIDA-BIRAK ÇAPRAZ DOĞRULAMA (LOO-CV)
===============================================================================

 AMAÇ
   Fantom/çözelti ölçümlerinden GOGS kalibrasyon eğrileri elde edilir ve
   eğrilerin genellenebilirliği LOO-CV ile değerlendirilir. Bulunan
   katsayılar Fluoro_Intensity_Calibration.py'de kullanılır.

 VERİ (kod içinde sabit, 5 derişim noktası)
   NADH, FAD : 0,625–10 µM;  y = zemini çıkarılmış net floresans şiddeti
   HbO₂      : 9,38–150 µM;  y = soğurbanlık A = −log₁₀(I/I₀)
   dHb (SDT) : 9,38–150 µM;  y = soğurbanlık (sodyum ditiyonitle indirgenmiş)
   dHb (N₂)  : 9,38–150 µM;  y = soğurbanlık (N₂ ile deoksijenize)
   NOT: Kodda Hb için değişken adı '_int' olsa da değerler soğurbanlıktır.

 MODEL
   Üs yasası y = a · x^b, scipy curve_fit (doğrusal olmayan en küçük
   kareler). Başlangıç değerleri: floroforlar [1, 1], Hb türleri [1, 0,5].
   R² eğrinin uyduğu veride hesaplanır.
   Elde edilen katsayılar (bu veriyle):
     NADH      a = 0,9251  b = 1,0933  R² = 0,9962
     FAD       a = 1,3126  b = 0,9682  R² = 0,9869
     HbO₂      a = 0,1156  b = 0,3379  R² = 0,9981
     dHb (SDT) a = 0,0531  b = 0,5270  R² = 0,9886
     dHb (N₂)  a = 0,1567  b = 0,2830  R² = 0,9429

 LOO-CV
   Her adımda bir nokta dışarıda bırakılır, eğri kalan 4 noktaya uydurulur
   (başlangıç [1, 1]) ve dışarıdaki noktanın y değeri tahmin edilir.
   R², RMSE ve MAE gerçek ve tahmin edilen y değerleri arasında hesaplanır
   (derişim değil, ölçülen sinyal tahmin edilir). Bu veriyle LOO-CV R²:
   NADH 0,951; FAD 0,744; HbO₂ 0,993; dHb SDT 0,921; dHb N₂ 0,744.
   Uydurma başarısız olursa tahmin başlangıç parametreleriyle yapılır.

 ÇIKTI (betiğin çalıştığı klasöre, 300 dpi)
   Calibration_Curves_Dual_dHb.png : 2×2 panel kalibrasyon eğrileri
   LOOCV_Parity_Plots_Dual_dHb.png : 2×2 panel LOO-CV gerçek–tahmin grafikleri
   Konsola katsayılar, R² ve LOO-CV metrikleri yazdırılır (konsol
   çıktısında Hb denklemleri 'I_' ile etiketlenmiştir; y soğurbanlıktır).

 GEREKSİNİMLER
   numpy, matplotlib, scipy, scikit-learn
===============================================================================
"""
"""
Integrated Optical Calibration & Leave-One-Out Cross-Validation (LOO-CV) Pipeline
----------------------------------------------------------------------------------
This script performs a two-stage quantitative evaluation for optical biomarkers:
  - Stage 1: Non-linear curve fitting and calibration equation derivation.
  - Stage 2: Model generalization assessment via Leave-One-Out Cross-Validation (LOO-CV).

Model Architecture:
  - NADH & FAD (Autofluorescence Coenzymes): Power Law Model (y = a * x^b)
  - Oxyhemoglobin (HbO2): Power Law Model (y = a * x^b)
  - Deoxyhemoglobin (dHb - SDT Standard): Power Law Model (y = a * x^b)
  - Deoxyhemoglobin (dHb - N2 Standard): Power Law Model (y = a * x^b)

Outputs:
  1. 'Calibration_Curves_Dual_dHb.png' (300 DPI - Includes both SDT and N2 dHb curves)
  2. 'LOOCV_Parity_Plots_Dual_dHb.png' (300 DPI - Includes both SDT and N2 parity points)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Set Matplotlib publication-quality parameters
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

# =========================================================================
# --- 1. EXPERIMENTAL DATASETS ---
# =========================================================================

# Autofluorescence Coenzymes (Concentrations in uM, Intensity in A.U.)
nadh_conc = np.array([0.625, 1.25, 2.5, 5.0, 10.0])
nadh_int = np.array([0.833, 1.549, 2.372, 5.155, 11.552])

fad_conc = np.array([0.625, 1.25, 2.5, 5.0, 10.0])
fad_int = np.array([0.701, 1.613, 2.497, 7.025, 11.989])

# Oxyhemoglobin (HbO2)
oxy_conc = np.array([9.38, 18.75, 37.5, 75.0, 150.0])
oxy_int = np.array([0.245, 0.3206, 0.3874, 0.4912, 0.6324])

# Deoxyhemoglobin - Sodium Dithionite (SDT) Reduced Standard
deoxy_sdt_conc = np.array([9.38, 18.75, 37.5, 75.0, 150.0])
deoxy_sdt_int = np.array([0.1849, 0.2666, 0.3556, 0.4781, 0.7633])

# Deoxyhemoglobin - Nitrogen (N2) Bubbling Anoxia Standard
deoxy_n2_conc = np.array([9.38, 18.75, 37.5, 75.0, 150.0])
deoxy_n2_int = np.array([0.334, 0.361, 0.397, 0.508, 0.675])


# =========================================================================
# --- 2. MATHEMATICAL MODEL DEFINITIONS & LOO-CV ENGINE ---
# =========================================================================

def power_law_func(x, a, b):
    """Power Law regression equation: y = a * x^b"""
    return a * (x ** b)


def loo_power_law_validation(concentrations, intensities):
    """
    Executes Leave-One-Out Cross-Validation for Power Law fitting.
    Iteratively fits on (N-1) samples and tests on the remaining single sample.
    """
    loo = LeaveOneOut()
    y_true, y_pred = [], []
    p0_initial = [1.0, 1.0]

    for train_idx, test_idx in loo.split(concentrations):
        x_train, y_train = concentrations[train_idx], intensities[train_idx]
        x_test = concentrations[test_idx]

        try:
            params, _ = curve_fit(power_law_func, x_train, y_train, p0=p0_initial, maxfev=5000)
            y_test_pred = power_law_func(x_test[0], *params)
        except RuntimeError:
            y_test_pred = power_law_func(x_test[0], *p0_initial)

        y_true.append(intensities[test_idx][0])
        y_pred.append(y_test_pred)

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    return r2, rmse, mae, y_true, y_pred


# =========================================================================
# --- STAGE 1: CALIBRATION CURVE FITTING & PLOTTING ---
# =========================================================================

# Domain evaluation arrays for smooth curve rendering
x_fit_flo = np.linspace(0.1, 11.0, 200)
x_fit_hb = np.linspace(0.1, 160.0, 200)

# 1A) NADH Fit
popt_nadh, _ = curve_fit(power_law_func, nadh_conc, nadh_int, p0=[1.0, 1.0])
nadh_a, nadh_b = popt_nadh
nadh_r2_fit = r2_score(nadh_int, power_law_func(nadh_conc, nadh_a, nadh_b))
nadh_fit_line = power_law_func(x_fit_flo, nadh_a, nadh_b)

# 1B) FAD Fit
popt_fad, _ = curve_fit(power_law_func, fad_conc, fad_int, p0=[1.0, 1.0])
fad_a, fad_b = popt_fad
fad_r2_fit = r2_score(fad_int, power_law_func(fad_conc, fad_a, fad_b))
fad_fit_line = power_law_func(x_fit_flo, fad_a, fad_b)

# 1C) OxyHb Fit
popt_oxy, _ = curve_fit(power_law_func, oxy_conc, oxy_int, p0=[1.0, 0.5])
oxy_a, oxy_b = popt_oxy
oxy_r2_fit = r2_score(oxy_int, power_law_func(oxy_conc, oxy_a, oxy_b))
oxy_fit_line = power_law_func(x_fit_hb, oxy_a, oxy_b)

# 1D) DeoxyHb - SDT Fit
popt_sdt, _ = curve_fit(power_law_func, deoxy_sdt_conc, deoxy_sdt_int, p0=[1.0, 0.5])
sdt_a, sdt_b = popt_sdt
sdt_r2_fit = r2_score(deoxy_sdt_int, power_law_func(deoxy_sdt_conc, sdt_a, sdt_b))
sdt_fit_line = power_law_func(x_fit_hb, sdt_a, sdt_b)

# 1E) DeoxyHb - N2 Fit
popt_n2, _ = curve_fit(power_law_func, deoxy_n2_conc, deoxy_n2_int, p0=[1.0, 0.5])
n2_a, n2_b = popt_n2
n2_r2_fit = r2_score(deoxy_n2_int, power_law_func(deoxy_n2_conc, n2_a, n2_b))
n2_fit_line = power_law_func(x_fit_hb, n2_a, n2_b)

# --- FIGURE 1: CALIBRATION CURVES (2x2 PANEL) ---
fig1, axes1 = plt.subplots(2, 2, figsize=(14, 12))
props = dict(boxstyle='round', facecolor='#f8f9fa', alpha=0.9, edgecolor='lightgray')

# Subplot A: NADH
ax1 = axes1[0, 0]
ax1.scatter(nadh_conc, nadh_int, color='black', marker='o', s=60, label='Experimental Data', zorder=5)
ax1.plot(x_fit_flo, nadh_fit_line, color='royalblue', linewidth=2.5, label='Power Law Fit')
ax1.set_xlabel('NADH Concentration ($\\mu$M)', fontsize=13)
ax1.set_ylabel('Fluorescence intensity (a.u.)', fontsize=13)
ax1.set_title('NADH Calibration', fontsize=14, fontweight='bold')
ax1.set_xlim(-0.5, 11)
ax1.set_ylim(0, 13)
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.text(-0.1, 1.05, 'A', transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')
ax1.legend(loc='lower right', fontsize=11)
ax1.text(0.05, 0.95, f'$y = {nadh_a:.4f} \\cdot x^{{{nadh_b:.4f}}}$\n$R^2 = {nadh_r2_fit:.4f}$', transform=ax1.transAxes, fontsize=13, va='top', bbox=props)

# Subplot B: FAD
ax2 = axes1[0, 1]
ax2.scatter(fad_conc, fad_int, color='black', marker='o', s=60, label='Experimental Data', zorder=5)
ax2.plot(x_fit_flo, fad_fit_line, color='forestgreen', linewidth=2.5, label='Power Law Fit')
ax2.set_xlabel('FAD Concentration ($\\mu$M)', fontsize=13)
ax2.set_ylabel('Fluorescence intensity (a.u.)', fontsize=13)
ax2.set_title('FAD Calibration', fontsize=14, fontweight='bold')
ax2.set_xlim(-0.5, 11)
ax2.set_ylim(0, 13)
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.text(-0.1, 1.05, 'B', transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')
ax2.legend(loc='lower right', fontsize=11)
ax2.text(0.05, 0.95, f'$y = {fad_a:.4f} \\cdot x^{{{fad_b:.4f}}}$\n$R^2 = {fad_r2_fit:.4f}$', transform=ax2.transAxes, fontsize=13, va='top', bbox=props)

# Subplot C: OxyHb
ax3 = axes1[1, 0]
ax3.scatter(oxy_conc, oxy_int, color='black', marker='o', s=60, label='Experimental Data', zorder=5)
ax3.plot(x_fit_hb, oxy_fit_line, color='darkred', linewidth=2.5, label='Power Law Fit')
ax3.set_xlabel('Oxyhemoglobin Concentration ($\\mu$M)', fontsize=13)
ax3.set_ylabel('Relative absorbance', fontsize=13)
ax3.set_title('Oxyhemoglobin (HbO$_2$) Calibration', fontsize=14, fontweight='bold')
ax3.set_xlim(-5, 160)
ax3.set_ylim(0, 0.8)
ax3.grid(True, linestyle='--', alpha=0.5)
ax3.text(-0.1, 1.05, 'C', transform=ax3.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')
ax3.legend(loc='lower right', fontsize=11)
ax3.text(0.05, 0.95, f'$y = {oxy_a:.4f} \\cdot x^{{{oxy_b:.4f}}}$\n$R^2 = {oxy_r2_fit:.4f}$', transform=ax3.transAxes, fontsize=13, va='top', bbox=props)

# Subplot D: DeoxyHb (SDT & N2 Combined)
ax4 = axes1[1, 1]
ax4.scatter(deoxy_sdt_conc, deoxy_sdt_int, color='black', marker='o', s=60, label='SDT Data', zorder=5)
ax4.plot(x_fit_hb, sdt_fit_line, color='crimson', linewidth=2.5, label='SDT Power Law Fit')
ax4.scatter(deoxy_n2_conc, deoxy_n2_int, color='black', marker='s', s=60, label='N$_2$ Data', zorder=5)
ax4.plot(x_fit_hb, n2_fit_line, color='darkgreen', linewidth=2.5, label='N$_2$ Power Law Fit')
ax4.set_xlabel('Deoxyhemoglobin Concentration ($\\mu$M)', fontsize=13)
ax4.set_ylabel('Relative absorbance', fontsize=13)
ax4.set_title('Deoxyhemoglobin (dHb) - SDT & N$_2$ Calibration', fontsize=14, fontweight='bold')
ax4.set_xlim(-5, 160)
ax4.set_ylim(0, 0.8)
ax4.grid(True, linestyle='--', alpha=0.5)
ax4.text(-0.1, 1.05, 'D', transform=ax4.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')
ax4.legend(loc='lower right', fontsize=10)
textstr_deoxy = (f'SDT: $y = {sdt_a:.4f} \\cdot x^{{{sdt_b:.4f}}}$  ($R^2 = {sdt_r2_fit:.4f}$)\n'
                 f'N$_2$: $y = {n2_a:.4f} \\cdot x^{{{n2_b:.4f}}}$  ($R^2 = {n2_r2_fit:.4f}$)')
ax4.text(0.05, 0.95, textstr_deoxy, transform=ax4.transAxes, fontsize=12, va='top', bbox=props)

fig1.tight_layout(pad=3.0)
fig1.savefig("Calibration_Curves_Dual_dHb.png", dpi=300, format="png", bbox_inches='tight')


# =========================================================================
# --- STAGE 2: LEAVE-ONE-OUT CROSS-VALIDATION (LOO-CV) & PARITY PLOTS ---
# =========================================================================

nadh_cv_r2, nadh_rmse, nadh_mae, nadh_true, nadh_pred = loo_power_law_validation(nadh_conc, nadh_int)
fad_cv_r2, fad_rmse, fad_mae, fad_true, fad_pred = loo_power_law_validation(fad_conc, fad_int)
oxy_cv_r2, oxy_rmse, oxy_mae, oxy_true, oxy_pred = loo_power_law_validation(oxy_conc, oxy_int)
sdt_cv_r2, sdt_rmse, sdt_mae, sdt_true, sdt_pred = loo_power_law_validation(deoxy_sdt_conc, deoxy_sdt_int)
n2_cv_r2, n2_rmse, n2_mae, n2_true, n2_pred = loo_power_law_validation(deoxy_n2_conc, deoxy_n2_int)

# --- FIGURE 2: LOO-CV PARITY PLOTS (2x2 PANEL) ---
fig2, axes2 = plt.subplots(2, 2, figsize=(12, 12))

# Subplot A: NADH
ax1_cv = axes2[0, 0]
ax1_cv.scatter(nadh_true, nadh_pred, color='royalblue', s=70, label='Predicted Data', zorder=5)
ax1_cv.plot([0, 13], [0, 13], color='black', linestyle='--', linewidth=2, label='Ideal Fit (y=x)')
ax1_cv.set_xlabel("True fluorescence intensity (a.u.)", fontsize=13)
ax1_cv.set_ylabel("Predicted fluorescence intensity (a.u.)", fontsize=13)
ax1_cv.set_title(f"NADH Cross-Validation\nPower Law ($R^2_{{\\mathrm{{CV}}}} = {nadh_cv_r2:.3f}$)", fontsize=14, fontweight='bold')
ax1_cv.set_xlim(0, 13)
ax1_cv.set_ylim(0, 13)
ax1_cv.set_aspect('equal', adjustable='box')
ax1_cv.grid(True, linestyle='--', alpha=0.6, color='gray')
ax1_cv.legend(loc='lower right', fontsize=11)
ax1_cv.text(-0.15, 1.05, 'A', transform=ax1_cv.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')

# Subplot B: FAD
ax2_cv = axes2[0, 1]
ax2_cv.scatter(fad_true, fad_pred, color='forestgreen', s=70, label='Predicted Data', zorder=5)
ax2_cv.plot([0, 18], [0, 18], color='black', linestyle='--', linewidth=2, label='Ideal Fit (y=x)')
ax2_cv.set_xlabel("True fluorescence intensity (a.u.)", fontsize=13)
ax2_cv.set_ylabel("Predicted fluorescence intensity (a.u.)", fontsize=13)
ax2_cv.set_title(f"FAD Cross-Validation\nPower Law ($R^2_{{\\mathrm{{CV}}}} = {fad_cv_r2:.3f}$)", fontsize=14, fontweight='bold')
ax2_cv.set_xlim(0, 18)
ax2_cv.set_ylim(0, 18)
ax2_cv.set_aspect('equal', adjustable='box')
ax2_cv.grid(True, linestyle='--', alpha=0.6, color='gray')
ax2_cv.legend(loc='lower right', fontsize=11)
ax2_cv.text(-0.15, 1.05, 'B', transform=ax2_cv.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')

# Subplot C: OxyHb
ax3_cv = axes2[1, 0]
ax3_cv.scatter(oxy_true, oxy_pred, color='darkred', s=70, label='Predicted Data', zorder=5)
ax3_cv.plot([0.1, 0.8], [0.1, 0.8], color='black', linestyle='--', linewidth=2, label='Ideal Fit (y=x)')
ax3_cv.set_xlim([0.1, 0.8])
ax3_cv.set_ylim([0.1, 0.8])
ax3_cv.set_xlabel("True relative absorbance", fontsize=13)
ax3_cv.set_ylabel("Predicted relative absorbance", fontsize=13)
ax3_cv.set_title(f"Oxyhemoglobin (HbO$_2$)\nPower Law ($R^2_{{\\mathrm{{CV}}}} = {oxy_cv_r2:.3f}$)", fontsize=14, fontweight='bold')
ax3_cv.legend(loc='lower right', fontsize=11)
ax3_cv.set_aspect('equal', adjustable='box')
ax3_cv.grid(True, linestyle='--', alpha=0.6, color='gray')
ax3_cv.text(-0.15, 1.05, 'C', transform=ax3_cv.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')

# Subplot D: DeoxyHb (SDT & N2 Combined Parity Plot)
ax4_cv = axes2[1, 1]
ax4_cv.scatter(sdt_true, sdt_pred, color='crimson', marker='s', s=70, label=f'SDT ($R^2_{{\\mathrm{{CV}}}} = {sdt_cv_r2:.3f}$)', zorder=5)
ax4_cv.scatter(n2_true, n2_pred, color='darkgreen', marker='^', s=70, label=f'N$_2$ ($R^2_{{\\mathrm{{CV}}}} = {n2_cv_r2:.3f}$)', zorder=5)
ax4_cv.plot([0.1, 0.85], [0.1, 0.85], color='black', linestyle='--', linewidth=2, label='Ideal Fit (y=x)')
ax4_cv.set_xlim([0.1, 0.85])
ax4_cv.set_ylim([0.1, 0.85])
ax4_cv.set_xlabel("True relative absorbance", fontsize=13)
ax4_cv.set_ylabel("Predicted relative absorbance", fontsize=13)
ax4_cv.set_title(f"Deoxyhemoglobin (dHb) - SDT & N$_2$\nPower Law (SDT $R^2_{{\\mathrm{{CV}}}} = {sdt_cv_r2:.3f}$, N$_2$ $R^2_{{\\mathrm{{CV}}}} = {n2_cv_r2:.3f}$)", fontsize=14, fontweight='bold')
ax4_cv.legend(loc='lower right', fontsize=10)
ax4_cv.set_aspect('equal', adjustable='box')
ax4_cv.grid(True, linestyle='--', alpha=0.6, color='gray')
ax4_cv.text(-0.15, 1.05, 'D', transform=ax4_cv.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')

fig2.tight_layout(h_pad=2.0, w_pad=2.0)
fig2.savefig("LOOCV_Parity_Plots_Dual_dHb.png", dpi=300, format="png", bbox_inches='tight')


# =========================================================================
# --- CONSOLE SUMMARY REPORTING ---
# =========================================================================

print("\n" + "=" * 70)
print(" STAGE 1: CALIBRATION MODEL FORMULAS & IN-SAMPLE R^2 METRICS")
print("=" * 70)
print(f"NADH      (Power Law) : I_NADH  = {nadh_a:.4f} * C^{nadh_b:.4f} | R^2 = {nadh_r2_fit:.4f}")
print(f"FAD       (Power Law) : I_FAD   = {fad_a:.4f} * C^{fad_b:.4f} | R^2 = {fad_r2_fit:.4f}")
print(f"HbO2      (Power Law) : I_HbO2  = {oxy_a:.4f} * C^{oxy_b:.4f} | R^2 = {oxy_r2_fit:.4f}")
print(f"dHb (SDT) (Power Law) : I_dHb  = {sdt_a:.4f} * C^{sdt_b:.4f} | R^2 = {sdt_r2_fit:.4f}")
print(f"dHb (N2)  (Power Law) : I_dHb  = {n2_a:.4f} * C^{n2_b:.4f} | R^2 = {n2_r2_fit:.4f}")

print("\n" + "=" * 70)
print(" STAGE 2: LEAVE-ONE-OUT CROSS-VALIDATION (LOO-CV) PERFORMANCE")
print("=" * 70)
print(f"NADH      (Power Law) : R^2_CV = {nadh_cv_r2:.4f} | RMSE = {nadh_rmse:.4f} | MAE = {nadh_mae:.4f}")
print(f"FAD       (Power Law) : R^2_CV = {fad_cv_r2:.4f} | RMSE = {fad_rmse:.4f} | MAE = {fad_mae:.4f}")
print(f"HbO2      (Power Law) : R^2_CV = {oxy_cv_r2:.4f} | RMSE = {oxy_rmse:.4f} | MAE = {oxy_mae:.4f}")
print(f"dHb (SDT) (Power Law) : R^2_CV = {sdt_cv_r2:.4f} | RMSE = {sdt_rmse:.4f} | MAE = {sdt_mae:.4f}")
print(f"dHb (N2)  (Power Law) : R^2_CV = {n2_cv_r2:.4f} | RMSE = {n2_rmse:.4f} | MAE = {n2_mae:.4f}")
print("=" * 70 + "\n")

print("[SUCCESS] Calibration figures saved as:")
print("  1. 'Calibration_Curves_Dual_dHb.png'")
print("  2. 'LOOCV_Parity_Plots_Dual_dHb.png'")