"""
================================================================================
Automated Statistical Analysis Pipeline (Thermal Matrix Comparisons)
================================================================================
Description:
This script performs a fully automated, decision-tree-based statistical
analysis on extracted image comparison metrics. It automatically checks
assumptions of normality (Shapiro-Wilk) and variance homogeneity (Bartlett).
Based on these assumptions, it dynamically routes the data to either
Parametric (One-Way ANOVA) or Non-Parametric (Kruskal-Wallis) tests.
If significant differences are found (p < 0.05), it proceeds to compute
Bonferroni-corrected Post-Hoc analyses (T-test or Dunn's Test) and
exports the results to an Excel report.

Dependencies: numpy, pandas, scipy, scikit-posthocs, tkinter, openpyxl
================================================================================
"""

import os
import numpy as np
import pandas as pd
import scipy.stats as stats
import scikit_posthocs as sp

# --- File Dialog Setup ---
try:
    import tkinter as tk
    from tkinter import filedialog
except ImportError:
    print("[ERROR] Tkinter library is missing. Cannot open file dialog.")
    exit()


# ==============================================================================
# 1. STATISTICAL HELPER FUNCTIONS
# ==============================================================================
def get_significance_stars(p_value) -> str:
    """Returns standard significance asterisks based on p-value."""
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


def format_p_value(p) -> str:
    """Formats p-values for academic reporting (e.g., <0.0001)."""
    if pd.isna(p): return 'NA'
    try:
        p_float = float(p)
    except ValueError:
        return str(p)

    if p_float < 0.0001: return '<0.0001'
    return f"{p_float:.4f}"


def calc_eta_squared(group_data_lists: list) -> float:
    """Calculates Eta Squared (η²) effect size for One-Way ANOVA."""
    all_data = np.concatenate(group_data_lists)
    grand_mean = np.mean(all_data)
    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in group_data_lists)
    ss_total = sum((x - grand_mean) ** 2 for x in all_data)
    return float(ss_between / ss_total) if ss_total > 0 else 0.0


def calc_epsilon_squared(kruskal_stat: float, n_total: int) -> float:
    """Calculates Epsilon Squared (ε²) effect size for Kruskal-Wallis test."""
    return float(kruskal_stat / ((n_total ** 2 - 1) / (n_total + 1))) if n_total > 1 else 0.0


def check_normality(group_data_lists: list, alpha: float = 0.05) -> bool:
    """Checks normality for all groups using the Shapiro-Wilk test."""
    for data in group_data_lists:
        if len(data) < 3:
            return False  # Shapiro-Wilk requires at least 3 samples
        _, p = stats.shapiro(data)
        if p < alpha:
            return False
    return True


# ==============================================================================
# 2. FILE SELECTION & DATA LOADING
# ==============================================================================
print("[INFO] Please select your averaged Thermal Matrix Excel file...")
root = tk.Tk()
root.withdraw()

excel_file_name = filedialog.askopenfilename(
    title="Select Averaged Thermal Excel File",
    filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
)

if not excel_file_name:
    print("[WARN] No file selected. Exiting.")
    exit()

print(f"[INFO] Selected file: {excel_file_name}")
output_directory = os.path.dirname(excel_file_name)
input_basename = os.path.splitext(os.path.basename(excel_file_name))[0]
target_sheet_name = "Sheet1"

try:
    df = pd.read_excel(excel_file_name, sheet_name=target_sheet_name)

    if 'Group' not in df.columns or df['Group'].isnull().all():
        print("[ERROR] A valid 'Group' column was not found in the Excel file.")
        exit()

    unique_groups = sorted(df['Group'].dropna().unique())
    if not unique_groups:
        print(f"[WARN] No valid groups found in '{target_sheet_name}'.")
        exit()

    print(f"[INFO] Detected Groups: {unique_groups}")

    # Exclude identifier columns to isolate metric columns
    exclude_cols = ['Group_Subject', 'Group', 'Timepoint Comparison', 'Parameter', 'ROI']
    metric_columns = [col for col in df.columns if col not in exclude_cols]

    if not metric_columns:
        print("[ERROR] No metric columns found for analysis.")
        exit()

    unique_time_comparisons = df['Timepoint Comparison'].dropna().unique()

    all_anova_results = []
    all_posthoc_results = []

    # ==============================================================================
    # 3. STATISTICAL DECISION TREE EXECUTION
    # ==============================================================================
    print("[INFO] Initiating statistical decision tree (Normality & Bartlett checks)...")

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

            # --- Step A: Check Assumptions (Shapiro-Wilk & Bartlett) ---
            is_normal = check_normality(group_data_lists)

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

            # --- Step B: Select and Execute Main Test ---
            if is_normal and is_homogeneous:
                test_used = 'One-Way ANOVA'
                try:
                    stat, p_val = stats.f_oneway(*group_data_lists)
                    effect_size = calc_eta_squared(group_data_lists)
                    effect_size_name = 'eta_squared'
                except ValueError:
                    continue
            else:
                test_used = 'Kruskal-Wallis' + (' (Bartlett Reject)' if is_normal and not is_homogeneous else '')
                try:
                    stat, p_val = stats.kruskal(*group_data_lists)
                    effect_size = calc_epsilon_squared(stat, n_total)
                    effect_size_name = 'epsilon_squared'
                except ValueError:
                    continue

            if pd.isna(p_val):
                continue

            # --- Step C: Compute Descriptive Statistics ---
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

            # Aggregate Main Test Results
            res_dict = {
                'Map_Parameter': 'Thermal',
                'Metric': metric,
                'Time_Comparison': time_comp,
                'Test': test_used,
                'Statistic': stat,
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

            # --- Step D: Post-Hoc Analysis (Only if p < 0.05) ---
            if p_val < 0.05:
                long_data = pd.DataFrame({
                    'value': np.concatenate(group_data_lists),
                    'group': np.concatenate([[g] * len(d) for g, d in zip(group_labels, group_data_lists)])
                })

                if 'Kruskal' in test_used:
                    try:
                        dunn_result = sp.posthoc_dunn(long_data, val_col='value', group_col='group',
                                                      p_adjust='bonferroni')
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
                                    'mediandiff': median_g1 - median_g2,
                                })
                    except Exception:
                        pass
                else:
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

    # ==============================================================================
    # 4. EXPORTING RESULTS TO EXCEL
    # ==============================================================================
    output_excel_file = os.path.join(output_directory, f"{input_basename}_STATS_REPORT.xlsx")

    with pd.ExcelWriter(output_excel_file, engine='openpyxl') as writer:
        if all_anova_results:
            pd.DataFrame(all_anova_results).to_excel(writer, sheet_name='Main_Tests_(All)', index=False)
        else:
            pd.DataFrame({'Info': ['No results found.']}).to_excel(writer, sheet_name='Main_Tests_(All)', index=False)

        if all_posthoc_results:
            # Filter for significant post-hoc results only (p_adj < 0.05)
            df_posthoc = pd.DataFrame(all_posthoc_results)
            df_posthoc['p_adj_float'] = pd.to_numeric(df_posthoc['p_adj'], errors='coerce')
            df_posthoc_sig = df_posthoc[(df_posthoc['p_adj_float'] < 0.05) | (df_posthoc['p_adj'] == '<0.0001')].drop(
                columns=['p_adj_float'])

            df_posthoc_sig.to_excel(writer, sheet_name='PostHoc_(Significant_Only)', index=False)
        else:
            pd.DataFrame({'Info': ['No significant main effects (p < 0.05) found; Post-Hoc not performed.']}).to_excel(
                writer, sheet_name='PostHoc_(Significant_Only)', index=False
            )

    print(f"\n[SUCCESS] Analysis completed. Report saved to -> '{output_excel_file}'")

except ValueError as e:
    print(f"[ERROR] Value mismatch encountered. Is the Excel sheet name correct? Detail: {e}")
except Exception as e:
    print(f"[ERROR] An unexpected error occurred: {e}")