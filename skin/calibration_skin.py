"""
Spectrophotometric and Fluorescence Calibration Analysis Pipeline
-----------------------------------------------------------------
This script performs non-linear curve fitting using a Power Law model (y = a * x^b) 
for metabolic fluorophores (NADH, FAD) and hemoglobin chromophore species (HbO2, dHb).

Outputs:
  - High-resolution 2x2 panel figure suitable for peer-reviewed publication.
  - Formatted regression metrics (a, b coefficients, and R^2 scores) for manuscript reporting.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score

# =========================================================================
# --- 1. EXPERIMENTAL DATASETS ---
# =========================================================================

# Autofluorescence Coenzymes (Concentrations in uM, Intensity in A.U.)
nadh_conc = np.array([0.625, 1.25, 2.5, 5.0, 10.0])
nadh_flo = np.array([0.833, 1.549, 2.372, 5.155, 11.552])

fad_conc = np.array([0.625, 1.25, 2.5, 5.0, 10.0])
fad_flo = np.array([0.701, 1.613, 2.497, 7.025, 11.989])

# Hemoglobin Chromophores (Concentrations in uM, Relative Absorbance in A.U.)
oxy_conc = np.array([9.38, 18.75, 37.5, 75.0, 150.0])
oxy_int = np.array([0.272, 0.348, 0.415, 0.518, 0.660])

deoxy_sdt_conc = np.array([9.38, 18.75, 37.5, 75.0, 150.0])
deoxy_sdt_int = np.array([0.184, 0.266, 0.355, 0.478, 0.763])

deoxy_n2_conc = np.array([9.38, 18.75, 37.5, 75.0, 150.0])
deoxy_n2_int = np.array([0.334, 0.361, 0.397, 0.508, 0.675])


# =========================================================================
# --- 2. NON-LINEAR POWER LAW MODEL FITTING ---
# =========================================================================

def power_law(x, a, b):
    """Power Law regression model: y = a * x^b"""
    return a * (x ** b)


# Domain evaluation ranges for continuous curve plotting
x_fit_flo = np.linspace(0.1, 11.0, 200)
x_fit_hb = np.linspace(0.1, 160.0, 200)

# A) NADH Regression
popt_nadh, _ = curve_fit(power_law, nadh_conc, nadh_flo, p0=[1.0, 1.0])
nadh_a, nadh_b = popt_nadh
nadh_r2 = r2_score(nadh_flo, power_law(nadh_conc, nadh_a, nadh_b))
nadh_fit_line = power_law(x_fit_flo, nadh_a, nadh_b)

# B) FAD Regression
popt_fad, _ = curve_fit(power_law, fad_conc, fad_flo, p0=[1.0, 1.0])
fad_a, fad_b = popt_fad
fad_r2 = r2_score(fad_flo, power_law(fad_conc, fad_a, fad_b))
fad_fit_line = power_law(x_fit_flo, fad_a, fad_b)

# C) Oxyhemoglobin (HbO2) Regression
popt_oxy, _ = curve_fit(power_law, oxy_conc, oxy_int, p0=[1.0, 0.5])
oxy_a, oxy_b = popt_oxy
oxy_r2 = r2_score(oxy_int, power_law(oxy_conc, oxy_a, oxy_b))
oxy_fit_line = power_law(x_fit_hb, oxy_a, oxy_b)

# D) Deoxyhemoglobin (dHb - Sodium Dithionite) Regression
popt_sdt, _ = curve_fit(power_law, deoxy_sdt_conc, deoxy_sdt_int, p0=[1.0, 0.5])
sdt_a, sdt_b = popt_sdt
sdt_r2 = r2_score(deoxy_sdt_int, power_law(deoxy_sdt_conc, sdt_a, sdt_b))
sdt_fit_line = power_law(x_fit_hb, sdt_a, sdt_b)

# E) Deoxyhemoglobin (dHb - Nitrogen Anoxia) Regression
popt_n2, _ = curve_fit(power_law, deoxy_n2_conc, deoxy_n2_int, p0=[1.0, 0.5])
n2_a, n2_b = popt_n2
n2_r2 = r2_score(deoxy_n2_int, power_law(deoxy_n2_conc, n2_a, n2_b))
n2_fit_line = power_law(x_fit_hb, n2_a, n2_b)


# =========================================================================
# --- 3. PUBLICATION FIGURE GENERATION (2x2 GRID) ---
# =========================================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
props = dict(boxstyle='round', facecolor='#f8f9fa', alpha=0.9, edgecolor='lightgray')

# --- SUBPLOT A: NADH CALIBRATION ---
ax1 = axes[0, 0]
ax1.scatter(nadh_conc, nadh_flo, color='black', marker='o', s=60, label='Experimental Data', zorder=5)
ax1.plot(x_fit_flo, nadh_fit_line, color='royalblue', linewidth=2.5, label='Power Law Fit')
ax1.set_xlabel('NADH Concentration ($\\mu$M)', fontsize=13)
ax1.set_ylabel('Fluorescence Intensity (A.U.)', fontsize=13)
ax1.set_title('NADH Calibration', fontsize=14, fontweight='bold')
ax1.set_xlim(-0.5, 11)
ax1.set_ylim(0, 13)
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.text(-0.1, 1.05, 'A', transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')
ax1.legend(loc='lower right', fontsize=11)
textstr_nadh = f'$y = {nadh_a:.4f} \\cdot x^{{{nadh_b:.4f}}}$\n$R^2 = {nadh_r2:.4f}$'
ax1.text(0.05, 0.95, textstr_nadh, transform=ax1.transAxes, fontsize=13, va='top', bbox=props)

# --- SUBPLOT B: FAD CALIBRATION ---
ax2 = axes[0, 1]
ax2.scatter(fad_conc, fad_flo, color='black', marker='o', s=60, label='Experimental Data', zorder=5)
ax2.plot(x_fit_flo, fad_fit_line, color='forestgreen', linewidth=2.5, label='Power Law Fit')
ax2.set_xlabel('FAD Concentration ($\\mu$M)', fontsize=13)
ax2.set_ylabel('Fluorescence Intensity (A.U.)', fontsize=13)
ax2.set_title('FAD Calibration', fontsize=14, fontweight='bold')
ax2.set_xlim(-0.5, 11)
ax2.set_ylim(0, 13)
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.text(-0.1, 1.05, 'B', transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')
ax2.legend(loc='lower right', fontsize=11)
textstr_fad = f'$y = {fad_a:.4f} \\cdot x^{{{fad_b:.4f}}}$\n$R^2 = {fad_r2:.4f}$'
ax2.text(0.05, 0.95, textstr_fad, transform=ax2.transAxes, fontsize=13, va='top', bbox=props)

# --- SUBPLOT C: OXYHEMOGLOBIN CALIBRATION ---
ax3 = axes[1, 0]
ax3.scatter(oxy_conc, oxy_int, color='black', marker='o', s=60, label='Experimental Data', zorder=5)
ax3.plot(x_fit_hb, oxy_fit_line, color='darkred', linewidth=2.5, label='Power Law Fit')
ax3.set_xlabel('Oxyhemoglobin Concentration ($\\mu$M)', fontsize=13)
ax3.set_ylabel('Relative Absorbance (A.U.)', fontsize=13)
ax3.set_title('Oxyhemoglobin (HbO$_2$) Calibration', fontsize=14, fontweight='bold')
ax3.set_xlim(-5, 160)
ax3.set_ylim(0, 0.8)
ax3.grid(True, linestyle='--', alpha=0.5)
ax3.text(-0.1, 1.05, 'C', transform=ax3.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')
ax3.legend(loc='lower right', fontsize=11)
textstr_oxy = f'$y = {oxy_a:.4f} \\cdot x^{{{oxy_b:.4f}}}$\n$R^2 = {oxy_r2:.4f}$'
ax3.text(0.05, 0.95, textstr_oxy, transform=ax3.transAxes, fontsize=13, va='top', bbox=props)

# --- SUBPLOT D: DEOXYHEMOGLOBIN (SDT & N2) CALIBRATION ---
ax4 = axes[1, 1]
ax4.scatter(deoxy_sdt_conc, deoxy_sdt_int, color='black', marker='o', s=60, label='SDT Data', zorder=5)
ax4.plot(x_fit_hb, sdt_fit_line, color='crimson', linewidth=2.5, label='SDT Power Law Fit')
ax4.scatter(deoxy_n2_conc, deoxy_n2_int, color='black', marker='s', s=60, label='N$_2$ Data', zorder=5)
ax4.plot(x_fit_hb, n2_fit_line, color='darkgreen', linewidth=2.5, label='N$_2$ Power Law Fit')
ax4.set_xlabel('Deoxyhemoglobin Concentration ($\\mu$M)', fontsize=13)
ax4.set_ylabel('Relative Absorbance (A.U.)', fontsize=13)
ax4.set_title('Deoxyhemoglobin (dHb) - SDT & N$_2$ Calibration', fontsize=14, fontweight='bold')
ax4.set_xlim(-5, 160)
ax4.set_ylim(0, 0.8)
ax4.grid(True, linestyle='--', alpha=0.5)
ax4.text(-0.1, 1.05, 'D', transform=ax4.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')
ax4.legend(loc='lower right', fontsize=10)
textstr_deoxy = (f'SDT: $y = {sdt_a:.4f} \\cdot x^{{{sdt_b:.4f}}}$  ($R^2 = {sdt_r2:.4f}$)\n'
                 f'N$_2$: $y = {n2_a:.4f} \\cdot x^{{{n2_b:.4f}}}$  ($R^2 = {n2_r2:.4f}$)')
ax4.text(0.05, 0.95, textstr_deoxy, transform=ax4.transAxes, fontsize=12, va='top', bbox=props)


# =========================================================================
# --- 4. CONSOLE REPORTING & FIGURE SAVING ---
# =========================================================================

print("\n" + "=" * 65)
print(" CALIBRATION EQUATIONS AND R^2 METRICS FOR MANUSCRIPT REPORTING")
print("=" * 65)

print("\n--- 1. AUTOFLUORESCENCE FLUOFLOROPHORES (Power Law: y = a * x^b) ---")
print(f"NADH Equation : I_NADH  = {nadh_a:.4f} * C^{nadh_b:.4f}")
print(f"NADH R^2 Score: {nadh_r2:.4f}")
print("-" * 45)
print(f"FAD Equation  : I_FAD   = {fad_a:.4f} * C^{fad_b:.4f}")
print(f"FAD R^2 Score : {fad_r2:.4f}")

print("\n--- 2. HEMOGLOBIN CHROMOPHORES (Power Law: y = a * x^b) ---")
print(f"HbO2 Equation      : I_HbO2 = {oxy_a:.4f} * C^{oxy_b:.4f}")
print(f"HbO2 R^2 Score     : {oxy_r2:.4f}")
print("-" * 45)
print(f"dHb (SDT) Equation : I_dHb  = {sdt_a:.4f} * C^{sdt_b:.4f}")
print(f"dHb (SDT) R^2 Score: {sdt_r2:.4f}")
print("-" * 45)
print(f"dHb (N2) Equation  : I_dHb  = {n2_a:.4f} * C^{n2_b:.4f}")
print(f"dHb (N2) R^2 Score : {n2_r2:.4f}")
print("=" * 65 + "\n")

plt.tight_layout(pad=3.0)
plt.savefig("Combined_Calibration_Curves_Paper.png", dpi=300, format="png", bbox_inches='tight')
print("[SUCCESS] Publication figure saved as 'Combined_Calibration_Curves_Paper.png' (300 DPI).")