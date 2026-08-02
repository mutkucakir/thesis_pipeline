"""
Multi-Tab Automated Statistical Hypothesis Testing Pipeline for Optical Biomarkers
----------------------------------------------------------------------------------
This script iterates across worksheet tabs (representing individual optical analytes 
or fluorophores such as NADH, FAD, HbO2, dHb) within a consolidated Excel workbook.

Pipeline Workflow per Analyte Sheet:
  1. Automated Sheet Filtering: Bypasses raw data worksheets ('RAW_BINNED_BY_ROI', 'RAW_DATA').
  2. Normality Assessment: Shapiro-Wilk test (alpha = 0.05) evaluated independently per group.
  3. Homogeneity of Variance: Bartlett's test (alpha = 0.05) evaluated across groups.
  4. Decision Matrix:
     - Parametric Path: One-Way ANOVA + Eta-squared (eta^2) effect size + Pairwise t-tests 
       with Bonferroni adjustment. (Descriptives: Mean +/- SD).
     - Non-Parametric Path: Kruskal-Wallis H-test + Epsilon-squared (eps^2) effect size + 
       Dunn's post-hoc test with Bonferroni adjustment. (Descriptives: Median [Q1 - Q3]).
  5. Multi-Workbook Output: Exports structured Excel reports per analyte sheet containing 
     'Overall_Statistical_Tests' and 'PostHoc_Pairwise_Comparisons'.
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
    Returns False if any group fails normality (p < alpha) or has sample size n < 3.
    """
    for data in group_data_lists:
        if len(data) < 3:
            return False
        _, p = stats.shapiro(data)
        if p < alpha:
            return False
    return True


def check_variance_homogeneity(group_data_lists, alpha=0.05):
    """
    Evaluates homoscedasticity using Bartlett's test across groups.
    Returns True if variances are homogeneous (p >= alpha).
    """
    if len(group_data_lists) < 2:
        return True
    try:
        _, p = stats.bartlett(*group_data_lists)
        return p >= alpha
    except Exception:
        return False


# =========================================================================
# --- GUI FILE SELECTION ---
# =========================================================================

print("[INFO] Prompting user to select master image processing output Excel file...")
root = tk.Tk()
root.withdraw()

excel_file_name = filedialog.askopenfilename(
    title="Select Consolidated Analysis Excel Workbook",
    filetypes=[("Excel Files", "*.xlsx"), ("All Files", "*.*")]
)

if not excel_file_name:
    print("[INFO] No file selected. Execution canceled.")
    exit()

print(f"[INFO] Selected Excel Workbook: {excel_file_name}")
output_directory = os.path.dirname(excel_file_name)

# =========================================================================
# --- MULTI-TAB BATCH STATISTICAL ANALYSIS LOOP ---
# =========================================================================

xl = pd.ExcelFile(excel_file_name)
sheets_to_process = xl.sheet_names

print(f"[INFO] Worksheet Tabs Identified: {sheets_to_process}")
print("\n--- Starting Batch Multi-Analyte Statistical Analysis Pipeline ---\n")

for sheet_name in sheets_to_process:
    # Bypass raw pixel-level data sheets across legacy and current naming formats
    if sheet_name in ['RAW_BINNED_BY_ROI', 'RAW_DATA']:
        print(f"[INFO] Bypassing raw data worksheet tab: '{sheet_name}'")
        continue

    print(f"\n{'=' * 60}")
    print(f"Processing Analyte Tab: '{sheet_name}'")
    print(f"{'=' * 60}")

    try:
        df = pd.read_excel(excel_file_name, sheet_name=sheet_name)

        # Backward compatibility: Extract 'Group' column from 'Group_Subject' if missing
        if 'Group' not in df.columns and 'Group_Subject' in df.columns:
            df['Group'] = df['Group_Subject'].apply(
                lambda x: re.match(r'^([a-zA-Z]+)', str(x)).group(1) if re.match(r'^([a-zA-Z]+)', str(x)) else x
            )

        unique_groups = sorted(df['Group'].dropna().unique())
        if len(unique_groups) < 2:
            print(f"[WARNING] Insufficient comparison groups (<2) in tab '{sheet_name}'. Skipping.")
            continue

        unique_time_comparisons = df['Timepoint Comparison'].dropna().unique()

        # Isolate metadata columns from quantitative metric columns
        metadata_cols = [
            'Group_Subject', 'Group', 'Subject', 'Timepoint Comparison', 
            'Parameter', 'Map_Parameter', 'ROI'
        ]
        metric_columns = [col for col in df.columns if col not in metadata_cols]

        all_anova_results = []
        all_posthoc_results = []

        for metric in metric_columns:
            for time_comp in unique_time_comparisons:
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

                # ---------------------------------------------------------
                # Assumption Testing & Model Selection
                # ---------------------------------------------------------
                is_normal = check_normality(group_data_lists)
                is_homogeneous = check_variance_homogeneity(group_data_lists)

                p_val, stat = 1.0, 0.0

                # Parametric Path: One-Way ANOVA
                if is_normal and is_homogeneous:
                    test_used = 'One-Way ANOVA'
                    try:
                        stat, p_val = stats.f_oneway(*group_data_lists)
                        effect_size = calc_eta_squared(group_data_lists)
                        effect_size_name = 'Eta_Squared (eta2)'
                    except ValueError:
                        continue
                # Non-Parametric Path: Kruskal-Wallis H-Test
                else:
                    test_used = 'Kruskal-Wallis' + (' (Heteroscedastic Variance)' if is_normal else '')
                    try:
                        stat, p_val = stats.kruskal(*group_data_lists)
                        effect_size = calc_epsilon_squared(stat, n_total)
                        effect_size_name = 'Epsilon_Squared (eps2)'
                    except ValueError:
                        continue

                if pd.isna(p_val):
                    continue

                # ---------------------------------------------------------
                # Descriptive Statistics Calculation
                # ---------------------------------------------------------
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

                # Aggregate omnibus statistical result
                res_dict = {
                    'Analyte / Sheet': sheet_name,
                    'Metric': metric,
                    'Timepoint Comparison': time_comp,
                    'Statistical Test': test_used,
                    'Test Statistic': stat,
                    'p-value': format_p_value(p_val),
                    'Significance Level': get_significance_stars(p_val),
                    effect_size_name: effect_size,
                    'Normality (Shapiro-Wilk)': is_normal,
                    'Homoscedasticity (Bartlett)': is_homogeneous,
                    'Total Sample Size (N)': n_total,
                }
                res_dict.update(desc_dict)
                all_anova_results.append(res_dict)

                # ---------------------------------------------------------
                # Post-Hoc Pairwise Comparisons (Executed ONLY if p < 0.05)
                # ---------------------------------------------------------
                if p_val < 0.05:
                    long_data = pd.DataFrame({
                        'value': np.concatenate(group_data_lists),
                        'group': np.concatenate([[g] * len(d) for g, d in zip(group_labels, group_data_lists)])
                    })

                    try:
                        # Non-Parametric Post-Hoc: Dunn's test with Bonferroni correction
                        if 'Kruskal' in test_used:
                            ph_result = sp.posthoc_dunn(
                                long_data, val_col='value', group_col='group', p_adjust='bonferroni'
                            )
                            for gi in range(len(ph_result.columns)):
                                for gj in range(gi + 1, len(ph_result.columns)):
                                    g1, g2 = ph_result.columns[gi], ph_result.columns[gj]
                                    p_adj = ph_result.loc[g1, g2]

                                    median_g1 = long_data[long_data['group'] == g1]['value'].median()
                                    median_g2 = long_data[long_data['group'] == g2]['value'].median()

                                    all_posthoc_results.append({
                                        'Analyte / Sheet': sheet_name,
                                        'Metric': metric,
                                        'Timepoint Comparison': time_comp,
                                        'PostHoc Test': 'Dunn (Bonferroni)',
                                        'Group 1': g1, 
                                        'Group 2': g2,
                                        'Group 1 Descriptive': desc_dict.get(f"{g1}_Median_IQR", "NA"),
                                        'Group 2 Descriptive': desc_dict.get(f"{g2}_Median_IQR", "NA"),
                                        'Omnibus p-value': format_p_value(p_val),
                                        'Adjusted p-value': format_p_value(p_adj),
                                        'Significance Level': get_significance_stars(p_adj),
                                        'Median Difference': median_g1 - median_g2,
                                    })
                        # Parametric Post-Hoc: Pairwise t-tests with Bonferroni correction
                        else:
                            ph_result = sp.posthoc_ttest(
                                long_data, val_col='value', group_col='group', p_adjust='bonferroni'
                            )
                            for gi in range(len(ph_result.columns)):
                                for gj in range(gi + 1, len(ph_result.columns)):
                                    g1, g2 = ph_result.columns[gi], ph_result.columns[gj]
                                    p_adj = ph_result.loc[g1, g2]

                                    mean_g1 = long_data[long_data['group'] == g1]['value'].mean()
                                    mean_g2 = long_data[long_data['group'] == g2]['value'].mean()

                                    all_posthoc_results.append({
                                        'Analyte / Sheet': sheet_name,
                                        'Metric': metric,
                                        'Timepoint Comparison': time_comp,
                                        'PostHoc Test': 'T-test (Bonferroni)',
                                        'Group 1': g1, 
                                        'Group 2': g2,
                                        'Group 1 Descriptive': desc_dict.get(f"{g1}_Mean_SD", "NA"),
                                        'Group 2 Descriptive': desc_dict.get(f"{g2}_Mean_SD", "NA"),
                                        'Omnibus p-value': format_p_value(p_val),
                                        'Adjusted p-value': format_p_value(p_adj),
                                        'Significance Level': get_significance_stars(p_adj),
                                        'Mean Difference': mean_g1 - mean_g2,
                                    })
                    except Exception:
                        pass

        # -----------------------------------------------------------------
        # EXCEL REPORT EXPORT PER ANALYTE SHEET
        # -----------------------------------------------------------------
        if not all_anova_results:
            continue

        output_file_base = f"{sheet_name}_STATISTICAL_ANALYSIS.xlsx"
        output_excel_file = os.path.join(output_directory, output_file_base)

        with pd.ExcelWriter(output_excel_file, engine='openpyxl') as writer:
            pd.DataFrame(all_anova_results).to_excel(writer, sheet_name='Overall_Statistical_Tests', index=False)
            if all_posthoc_results:
                pd.DataFrame(all_posthoc_results).to_excel(writer, sheet_name='PostHoc_Pairwise_Comparisons', index=False)
            else:
                pd.DataFrame({'Information': ['No statistically significant metrics (p < 0.05) detected. Post-hoc analysis bypassed.']}).to_excel(
                    writer, sheet_name='PostHoc_Pairwise_Comparisons', index=False
                )

        print(f"[SUCCESS] Statistical report generated for sheet '{sheet_name}': '{output_excel_file}'")

    except Exception as e:
        print(f"[ERROR] Failed to process sheet tab '{sheet_name}': {e}")

print("\n Multi-Tab Statistical Analysis Pipeline Completed Successfully.")