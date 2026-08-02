"""
Leave-One-Out Cross-Validation (LOO-CV) Model Validation Pipeline
-------------------------------------------------------------------
This script validates the predictive accuracy and generalization performance of 
the Power Law calibration models (y = a * x^b) using Leave-One-Out Cross-Validation.

Target Biomolecules:
  - NADH & FAD (Autofluorescence coenzymes)
  - Oxyhemoglobin (HbO2) & Deoxyhemoglobin (dHb via SDT and N2 reduction methods)

Validation Metrics Calculated:
  - Coefficient of Determination (R^2)
  - Root Mean Squared Error (RMSE)
  - Mean Absolute Error (MAE)
  - True vs. Predicted parity plots against line of identity (y = x)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


# =========================================================================
# --- 1. MODEL DEFINITIONS & LOO-CV FUNCTION ---
# =========================================================================

def power_law_func(x, a, b):
    """Power Law regression model: y = a * x^b"""
    return a * (x ** b)


def loo_power_law_validation(concentrations, intensities):
    """
    Executes Leave-One-Out Cross-Validation for Power Law fitting.
    Iteratively trains the model on (N-1) samples and predicts the held-out sample.

    Returns:
        r2 (float): LOO-CV R^2 score.
        rmse (float): Root Mean Squared Error.
        mae (float): Mean Absolute Error.
        y_true (np.ndarray): Array of true observed values.
        y_pred (np.ndarray): Array of cross-validated predicted values.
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
# --- 2. EXPERIMENTAL DATASETS ---
# =========================================================================

# Autofluorescence Coenzymes
nadh_conc = np.array([0.625, 1.25, 2.5, 5.0, 10.0])
nadh_int = np.array([0.833, 1.549, 2.372, 5.155, 11.552])

fad_conc = np.array([0.625, 1.25, 2.5, 5.0, 10.0])
fad_int = np.array([0.701, 1.613, 2.497, 7.025, 11.989])

# Hemoglobin Species
oxy_conc = np.array([9.38, 18.75, 37.5, 75.0, 150.0])
oxy_int = np.array([0.272, 0.348, 0.415, 0.518, 0.660])

# Deoxyhemoglobin - Sodium Dithionite (SDT) Fully Reduced Standard
deoxy_sdt_conc = np.array([9.38, 18.75, 37.5, 75.0, 150.0])
deoxy_sdt_int = np.array([0.184, 0.266, 0.355, 0.478, 0.763])

# Deoxyhemoglobin - Nitrogen (N2) Anoxia Standard
deoxy_n2_conc = np.array([9.38, 18.75, 37.5, 75.0, 150.0])
deoxy_n2_int = np.array([0.334, 0.361, 0.397, 0.508, 0.675])


# =========================================================================
# --- 3. CROSS-VALIDATION CALCULATIONS ---
# =========================================================================

nadh_r2, nadh_rmse, nadh_mae, nadh_true, nadh_pred = loo_power_law_validation(nadh_conc, nadh_int)
fad_r2, fad_rmse, fad_mae, fad_true, fad_pred = loo_power_law_validation(fad_conc, fad_int)
oxy_r2, oxy_rmse, oxy_mae, oxy_true, oxy_pred = loo_power_law_validation(oxy_conc, oxy_int)
sdt_r2, sdt_rmse, sdt_mae, sdt_true, sdt_pred = loo_power_law_validation(deoxy_sdt_conc, deoxy_sdt_int)
n2_r2, n2_rmse, n2_mae, n2_true, n2_pred = loo_power_law_validation(deoxy_n2_conc, deoxy_n2_int)


# =========================================================================
# --- 4. CONSOLE REPORTING ---
# =========================================================================

print("\n" + "=" * 65)
print(" LEAVE-ONE-OUT CROSS-VALIDATION (LOO-CV) PERFORMANCE METRICS")
print("=" * 65)
print(f"NADH      -> R^2: {nadh_r2:.4f}, RMSE: {nadh_rmse:.4f}, MAE: {nadh_mae:.4f}")
print(f"FAD       -> R^2: {fad_r2:.4f}, RMSE: {fad_rmse:.4f}, MAE: {fad_mae:.4f}")
print(f"HbO2      -> R^2: {oxy_r2:.4f}, RMSE: {oxy_rmse:.4f}, MAE: {oxy_mae:.4f}")
print(f"dHb (SDT) -> R^2: {sdt_r2:.4f}, RMSE: {sdt_rmse:.4f}, MAE: {sdt_mae:.4f}")
print(f"dHb (N2)  -> R^2: {n2_r2:.4f}, RMSE: {n2_rmse:.4f}, MAE: {n2_mae:.4f}")
print("=" * 65 + "\n")


# =========================================================================
# --- 5. PARITY PLOT FIGURE GENERATION (2x2 PANEL) ---
# =========================================================================

fig, axes = plt.subplots(2, 2, figsize=(12, 12))

# --- SUBPLOT A: NADH LOO-CV PARITY PLOT ---
ax1 = axes[0, 0]
ax1.scatter(nadh_true, nadh_pred, color='royalblue', s=70, label='Predicted Data', zorder=5)
ax1.plot([0, 13], [0, 13], color='black', linestyle='--', linewidth=2, label='Ideal Fit (y=x)')
ax1.set_xlabel("True Fluorescence Intensity (A.U.)", fontsize=13)
ax1.set_ylabel("Predicted Fluorescence Intensity (A.U.)", fontsize=13)
ax1.set_title(f"NADH \nPower Law ($R^2 = {nadh_r2:.3f}$)", fontsize=14, fontweight='bold')
ax1.set_xlim(0, 13)
ax1.set_ylim(0, 13)
ax1.set_aspect('equal', adjustable='box')
ax1.grid(True, linestyle='--', alpha=0.6, color='gray')
ax1.tick_params(axis='both', which='major', labelsize=11)
ax1.legend(loc='lower right', fontsize=11)
ax1.text(-0.15, 1.05, 'A', transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')

# --- SUBPLOT B: FAD LOO-CV PARITY PLOT ---
ax2 = axes[0, 1]
ax2.scatter(fad_true, fad_pred, color='forestgreen', s=70, label='Predicted Data', zorder=5)
ax2.plot([0, 18], [0, 18], color='black', linestyle='--', linewidth=2, label='Ideal Fit (y=x)')
ax2.set_xlabel("True Fluorescence Intensity (A.U.)", fontsize=13)
ax2.set_ylabel("Predicted Fluorescence Intensity (A.U.)", fontsize=13)
ax2.set_title(f"FAD \nPower Law ($R^2 = {fad_r2:.3f}$)", fontsize=14, fontweight='bold')
ax2.set_xlim(0, 18)
ax2.set_ylim(0, 18)
ax2.set_aspect('equal', adjustable='box')
ax2.grid(True, linestyle='--', alpha=0.6, color='gray')
ax2.tick_params(axis='both', which='major', labelsize=11)
ax2.legend(loc='lower right', fontsize=11)
ax2.text(-0.15, 1.05, 'B', transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')

# --- SUBPLOT C: HbO2 LOO-CV PARITY PLOT ---
ax3 = axes[1, 0]
ax3.scatter(oxy_true, oxy_pred, color='darkred', s=70, label='Predicted Data', zorder=5)
ax3.plot([0.1, 0.8], [0.1, 0.8], color='black', linestyle='--', linewidth=2, label='Ideal Fit (y=x)')
ax3.set_xlim([0.1, 0.8])
ax3.set_ylim([0.1, 0.8])
ax3.set_xlabel("True Absorbance (A.U.)", fontsize=13)
ax3.set_ylabel("Predicted Absorbance (A.U.)", fontsize=13)
ax3.set_title(f"Oxyhemoglobin (HbO$_2$)\nPower Law ($R^2 = {oxy_r2:.3f}$)", fontsize=14, fontweight='bold')
ax3.legend(fontsize=11, loc='lower right')
ax3.tick_params(axis='both', which='major', labelsize=11)
ax3.set_aspect('equal', adjustable='box')
ax3.grid(True, linestyle='--', alpha=0.6, color='gray')
ax3.text(-0.15, 1.05, 'C', transform=ax3.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')

# --- SUBPLOT D: dHb (SDT & N2) LOO-CV PARITY PLOT ---
ax4 = axes[1, 1]
ax4.scatter(sdt_true, sdt_pred, color='crimson', marker='s', s=70, label=f'SDT ($R^2={sdt_r2:.3f}$)', zorder=5)
ax4.scatter(n2_true, n2_pred, color='darkgreen', marker='^', s=70, label=f'N$_2$ ($R^2={n2_r2:.3f}$)', zorder=5)
ax4.plot([0.1, 0.85], [0.1, 0.85], color='black', linestyle='--', linewidth=2, label='Ideal Fit (y=x)')
ax4.set_xlim([0.1, 0.85])
ax4.set_ylim([0.1, 0.85])
ax4.set_xlabel("True Absorbance (A.U.)", fontsize=13)
ax4.set_ylabel("Predicted Absorbance (A.U.)", fontsize=13)
ax4.set_title(f"Deoxyhemoglobin (dHb) - SDT & N$_2$\nPower Law (SDT $R^2 = {sdt_r2:.3f}$, N$_2$ $R^2 = {n2_r2:.3f}$)", fontsize=14, fontweight='bold')
ax4.legend(fontsize=11, loc='lower right')
ax4.tick_params(axis='both', which='major', labelsize=11)
ax4.set_aspect('equal', adjustable='box')
ax4.grid(True, linestyle='--', alpha=0.6, color='gray')
ax4.text(-0.15, 1.05, 'D', transform=ax4.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')

# Adjust layout spacing
plt.tight_layout(h_pad=2.0, w_pad=2.0)

# Save high-resolution PNG for publication
plt.savefig("Combined_Calibration_LOOCV_Paper.png", dpi=300, format="png", bbox_inches='tight')
print("[SUCCESS] Cross-validation figure saved as 'Combined_Calibration_LOOCV_Paper.png' (300 DPI).")