"""
Automated Parametric & Non-Parametric Statistical Hypothesis Testing Pipeline
----------------------------------------------------------------------------
This script executes automated statistical hypothesis testing on optical imaging 
and biomolecular metrics across experimental groups and longitudinal timepoint comparisons.

Methodological Decision Matrix:
  1. Normality Assessment: Shapiro-Wilk test (alpha = 0.05) evaluated independently per group.
  2. Homogeneity of Variance: Bartlett's test (alpha = 0.05) evaluated across groups.
  3. Parametric Path: One-Way ANOVA + Eta-squared (eta^2) effect size + Post-hoc pairwise 
     t-tests with Bonferroni correction.
     - Executed ONLY when data meet both Normality and Homoscedasticity assumptions.
     - Descriptive Statistics: Mean +/- Standard Deviation (SD).
  4. Non-Parametric Path: Kruskal-Wallis H-test + Epsilon-squared (eps^2) effect size + 
     Post-hoc Dunn's test with Bonferroni correction.
     - Executed when either Normality OR Homoscedasticity assumption is violated.
     - Descriptive Statistics: Median [Interquartile Range: Q1 - Q3].
"""

import os
import re
import numpy as np
import pandas as pd
import scipy.stats as stats
import scikit_posthocs as sp  # Requires: pip install scikit-posthocs

try:
    import tkinter as tk
    from tkinter import filedialog
except ImportError:
    print("[ERROR] Tkinter GUI package not found. Execution terminated.")
    exit()


# =========================================================================
# --- STATISTICAL HELPER FUNCTIONS ---
# =========================================================================

def get_significance_stars(p_value):
    """
    Maps numerical p-values to standard academic significance asterisks:
      *** : p < 0.001
      **  : p < 0.01
      *   : p < 0.05
      ns  : Not Significant (p >= 0.05)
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
    """Formats p-values to 4 decimal places or returns '<0.0001' for ultra-low values."""
    if pd.isna(p):
        return 'NA'
    try:
        p_float = float(p)
    except ValueError:
        return str(p)

    if p_float < 0.0001:
        return '<0.0001'
    return f"{p_float:.4f}"


def calc_eta_squared(group_data_lists):
    """
    Computes Eta-squared (eta^2) effect size for One-Way ANOVA:
      eta^2 = SS_between / SS_total
    """
    all_data = np.concatenate(group_data_lists)
    grand_mean = np.mean(all_data)
    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in group_data_lists)
    ss_total = sum((x - grand_mean) ** 2 for x in all_data)
    return float(ss_between / ss_total) if ss_total > 0 else 0.0


def calc_epsilon_squared(kruskal_stat, n_total):
    """
    Computes Epsilon-squared (eps^2) effect size for Kruskal-Wallis test:
      eps^2 = H / ((N^2 - 1) / (N + 1))
    """
    return float(kruskal_stat / ((n_total ** 2 - 1) / (n_total + 1))) if n_total > 1 else 0.0


def check_normality(group_data_lists, alpha=0.05):
    """
    Evaluates normality assumption using Shapiro-Wilk test for each group.
    Returns False if any group fails normality (p < alpha) or has n < 3.
    """
    for data in group_data_lists:
        if len(data) < 3:
            return False
        _, p = stats.shapiro(data)
        if p < alpha:
            return False
    return True


# =========================================================================
# --- GUI FILE SELECTION ---
# =========================================================================

root = tk.Tk()
root.withdraw()

print("[INFO] Prompting user for master analysis dataset selection...")
excel_file_name = filedialog.askopenfilename(
    title="Select Consolidated Master Analysis Excel File",
    filetypes=[("Excel Files", "*.xlsx"), ("All Files", "*.*")]
)

if not excel_file_name:
    print("[INFO] No file selected. Execution canceled.")
    exit()

print(f"[INFO] Selected Dataset File: {excel_file_name}")
output_directory = os.path.dirname(excel_file_name)

# =========================================================================
# --- DATASET LOADING & PREPROCESSING ---
# =========================================================================

df = pd.read_excel(excel_file_name)

# Ensure 'Group' column exists (Parse from 'Group_Subject' or 'Subject' via RegEx if missing)
if 'Group' not in df.columns:
    if 'Group_Subject' in df.columns:
        df['Group'] = df['Group_Subject'].apply(
            lambda x: re.match(r'^([a-zA-Z]+)', str(x)).group(1) if re.match(r'^([a-zA-Z]+)', str(x)) else None
        )
    elif 'Subject' in df.columns:
        df['Group'] = df['Subject'].apply(
            lambda x: re.match(r'^([a-zA-Z]+)', str(x)).group(1) if re.match(r'^([a-zA-Z]+)', str(x)) else None
        )

# Identify non-numeric metadata columns
metadata_cols = [
    'Group_Subject', 'Subject', 'Group', 'Parameter',
    'Timepoint Comparison', 'Time_Comparison', 'Timepoint'
]

# Isolate numeric metrics for statistical testing
metric_columns = [
    col for col in df.columns
    if col not in metadata_cols and pd.api.types.is_numeric_dtype(df[col])
]

unique_params = df['Parameter'].dropna().unique()

print(f"[INFO] Number of Quantitative Metrics: {len(metric_columns)}")
print(f"[INFO] Optical/Biomolecular Parameters Identified: {list(unique_params)}")

# =========================================================================
# --- BATCH STATISTICAL HYPOTHESIS TESTING PIPELINE ---
# =========================================================================

for param_name in unique_params:
    print(f"\n{'=' * 60}")
    print(f"Processing Parameter: '{param_name}'")
    print(f"{'=' * 60}")

    df_param = df[df['Parameter'] == param_name]
    unique_groups = sorted(df_param['Group'].dropna().unique())
    unique_time_comparisons = df_param['Timepoint Comparison'].dropna().unique()

    if len(unique_groups) < 2:
        print(f"[WARNING] Insufficient experimental groups (<2) for '{param_name}'. Skipping.")
        continue

    all_anova_results = []
    all_posthoc_results = []

    for metric in metric_columns:
        for time_comp in unique_time_comparisons:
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

            # -------------------------------------------------------------
            # A. Normality Assessment (Shapiro-Wilk Test)
            # -------------------------------------------------------------
            is_normal = check_normality(group_data_lists)

            # -------------------------------------------------------------
            # B. Homogeneity of Variance Assessment (Bartlett's Test)
            # -------------------------------------------------------------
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

            # -------------------------------------------------------------
            # C. Hypothesis Test Selection & Execution
            # -------------------------------------------------------------
            p_val = 1.0
            stat = 0.0

            # Parametric Route: Require both Normality AND Homoscedasticity
            if is_normal and is_homogeneous:
                test_used = 'One-Way ANOVA'
                try:
                    stat, p_val = stats.f_oneway(*group_data_lists)
                    effect_size = calc_eta_squared(group_data_lists)
                    effect_size_name = 'Eta_Squared (eta2)'
                except ValueError:
                    continue

            # Non-Parametric Route: Fallback if either assumption is violated
            else:
                test_used = 'Kruskal-Wallis' + (' (Bartlett Rejected)' if is_normal and not is_homogeneous else '')
                try:
                    stat, p_val = stats.kruskal(*group_data_lists)
                    effect_size = calc_epsilon_squared(stat, n_total)
                    effect_size_name = 'Epsilon_Squared (eps2)'
                except ValueError:
                    continue

            if pd.isna(p_val):
                continue

            # -------------------------------------------------------------
            # D. Descriptive Statistics Computation
            # -------------------------------------------------------------
            desc_dict = {}
            for g_label, g_data in zip(group_labels, group_data_lists):
                if is_normal and is_homogeneous:
                    mean_val = np.mean(g_data)
                    sd_val = np.std(g_data, ddof=1) if len(g_data) > 1 else 0
                    desc_dict[f"{g_label}_Mean_SD"] = f"{mean_val:.4f} ± {sd_val:.4f}"
                else:
                    median_val = np.median(g_data)
                    q1 = np.percentile(g_data, 25)
                    q3 = np.percentile(g_data, 75)
                    desc_dict[f"{g_label}_Median_IQR"] = f"{median_val:.4f} [{q1:.4f} - {q3:.4f}]"

            # Structure omnibus statistical test summary
            res_dict = {
                'Parameter': param_name,
                'Metric': metric,
                'Timepoint Comparison': time_comp,
                'Statistical Test': test_used,
                'Test Statistic': stat,
                'p-value': format_p_value(p_val),
                'Significance Level': get_significance_stars(p_val),
                effect_size_name: effect_size,
                'Normality (Shapiro-Wilk)': is_normal,
                'Homogeneity p-value (Bartlett)': format_p_value(bartlett_p) if bartlett_p != "NA" else "NA",
                'Homoscedasticity (Bartlett)': is_homogeneous,
                'Total Sample Size (N)': n_total,
            }
            res_dict.update(desc_dict)
            all_anova_results.append(res_dict)

            # -------------------------------------------------------------
            # E. Post-Hoc Pairwise Comparisons (Executed ONLY if p < 0.05)
            # -------------------------------------------------------------
            if p_val < 0.05:
                long_data = pd.DataFrame({
                    'value': np.concatenate(group_data_lists),
                    'group': np.concatenate([[g] * len(d) for g, d in zip(group_labels, group_data_lists)])
                })

                # Non-Parametric Post-Hoc: Dunn's test with Bonferroni correction
                if 'Kruskal' in test_used:
                    try:
                        dunn_result = sp.posthoc_dunn(
                            long_data, val_col='value', group_col='group', p_adjust='bonferroni'
                        )
                        groups = dunn_result.columns.tolist()
                        for gi in range(len(groups)):
                            for gj in range(gi + 1, len(groups)):
                                g1, g2 = groups[gi], groups[gj]
                                p_adj = dunn_result.loc[g1, g2]

                                median_g1 = long_data[long_data['group'] == g1]['value'].median()
                                median_g2 = long_data[long_data['group'] == g2]['value'].median()

                                g1_desc = desc_dict.get(f"{g1}_Median_IQR", "NA")
                                g2_desc = desc_dict.get(f"{g2}_Median_IQR", "NA")

                                all_posthoc_results.append({
                                    'Parameter': param_name,
                                    'Metric': metric,
                                    'Timepoint Comparison': time_comp,
                                    'PostHoc Test': 'Dunn (Bonferroni)',
                                    'Group 1': g1,
                                    'Group 2': g2,
                                    'Group 1 Descriptive': g1_desc,
                                    'Group 2 Descriptive': g2_desc,
                                    'Omnibus p-value': format_p_value(p_val),
                                    'Adjusted p-value': format_p_value(p_adj),
                                    'Significance Level': get_significance_stars(p_adj),
                                    'Median Difference': median_g1 - median_g2,
                                })
                    except Exception:
                        pass

                # Parametric Post-Hoc: Pairwise t-tests with Bonferroni correction
                else:
                    try:
                        ttest_result = sp.posthoc_ttest(
                            long_data, val_col='value', group_col='group', p_adjust='bonferroni'
                        )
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
                                    'Parameter': param_name,
                                    'Metric': metric,
                                    'Timepoint Comparison': time_comp,
                                    'PostHoc Test': 'T-test (Bonferroni)',
                                    'Group 1': g1,
                                    'Group 2': g2,
                                    'Group 1 Descriptive': g1_desc,
                                    'Group 2 Descriptive': g2_desc,
                                    'Omnibus p-value': format_p_value(p_val),
                                    'Adjusted p-value': format_p_value(p_adj),
                                    'Significance Level': get_significance_stars(p_adj),
                                    'Mean Difference': mean_g1 - mean_g2,
                                })
                    except Exception:
                        pass

    # =========================================================================
    # --- EXCEL REPORT GENERATION ---
    # =========================================================================
    output_file = os.path.join(output_directory, f"{param_name}_STATISTICAL_ANALYSIS.xlsx")

    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        pd.DataFrame(all_anova_results).to_excel(writer, sheet_name='Overall_Statistical_Tests', index=False)

        if all_posthoc_results:
            pd.DataFrame(all_posthoc_results).to_excel(writer, sheet_name='PostHoc_Pairwise_Comparisons', index=False)
        else:
            pd.DataFrame({'Information': ['No statistically significant metrics (p < 0.05) detected. Post-hoc analysis bypassed.']}).to_excel(
                writer, sheet_name='PostHoc_Pairwise_Comparisons', index=False
            )

    print(f"[SUCCESS] Statistical report generated: {output_file}")

print("\n Statistical Analysis Pipeline Completed Successfully.")