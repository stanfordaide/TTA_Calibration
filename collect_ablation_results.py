#!/usr/bin/env python3
"""
Collect DualTTA ablation results and generate figures/tables.

Run after all ablation SLURM jobs have completed:
    python collect_ablation_results.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import os


def find_latest_results_csv(output_dir: str) -> str:
    """Find the most recent final_results_*.csv in a directory."""
    csv_files = list(Path(output_dir).glob("final_results_*.csv"))
    if not csv_files:
        return None
    return str(max(csv_files, key=lambda p: p.stat().st_mtime))


def extract_dual_metrics(csv_path: str) -> dict:
    """Extract DUAL metrics from a final_results CSV."""
    df = pd.read_csv(csv_path)
    dual_row = df[df['Method'] == 'DUAL']
    if dual_row.empty:
        return None
    return {
        'ECE_mean': float(dual_row['ECE_mean'].iloc[0]),
        'ECE_std': float(dual_row['ECE_std'].iloc[0]),
        'Brier_mean': float(dual_row['Brier_mean'].iloc[0]),
        'Brier_std': float(dual_row['Brier_std'].iloc[0]),
        'AUC_mean': float(dual_row['AUC_mean'].iloc[0]),
        'AUC_std': float(dual_row['AUC_std'].iloc[0]),
    }


def main():
    # Defaults sit next to this file; override with OUTPUT_ROOT / PLOTS_DIR.
    # OUTPUT_ROOT must match the one used by run_ablation_dual.sh.
    repo_dir = Path(__file__).resolve().parent
    base_dir = Path(os.environ.get('OUTPUT_ROOT', repo_dir / 'ablation_outputs'))
    plots_dir = Path(os.environ.get('PLOTS_DIR', repo_dir / 'plots'))

    aug_families = ['motion', 'noise', 'rotation', 'scaling',
                    'shearing', 'undersampling']
    aug_labels = ['Motion', 'Noise', 'Rotation', 'Scaling',
                  'Shearing', 'Undersampling']
    levels = [1, 2, 3]

    # =========================================================================
    # Collect results
    # =========================================================================
    results = {'PE': {}, 'ICH': {}}

    for dataset in ['pe', 'ich']:
        dname = dataset.upper()

        # Per-family results
        for family in aug_families:
            result_dir = base_dir / dataset / f'family_{family}'
            csv_path = find_latest_results_csv(str(result_dir))
            if csv_path:
                metrics = extract_dual_metrics(csv_path)
                if metrics:
                    results[dname][f'family_{family}'] = metrics
                    print(f"  {dname}/family_{family}: ECE={metrics['ECE_mean']:.4f}+/-{metrics['ECE_std']:.4f}")
                else:
                    print(f"  {dname}/family_{family}: DUAL row not found")
            else:
                print(f"  {dname}/family_{family}: No results CSV found")

        # Per-severity results
        for level in levels:
            result_dir = base_dir / dataset / f'severity_level_{level}'
            csv_path = find_latest_results_csv(str(result_dir))
            if csv_path:
                metrics = extract_dual_metrics(csv_path)
                if metrics:
                    results[dname][f'severity_{level}'] = metrics
                    print(f"  {dname}/severity_{level}: ECE={metrics['ECE_mean']:.4f}+/-{metrics['ECE_std']:.4f}")
                else:
                    print(f"  {dname}/severity_{level}: DUAL row not found")
            else:
                print(f"  {dname}/severity_{level}: No results CSV found")

    # =========================================================================
    # Generate bar plot: per-family (left) + per-severity (right)
    # PE and ICH side by side with different colors
    # =========================================================================
    plt.rcParams.update({
        'font.size': 14, 'font.family': 'sans-serif',
        'axes.labelsize': 16, 'axes.titlesize': 17,
        'xtick.labelsize': 13, 'ytick.labelsize': 13,
        'axes.spines.top': False, 'axes.spines.right': False,
    })

    color_pe = '#EE7733'
    color_ich = '#0A1045'
    bar_width = 0.35

    fig, (ax_fam, ax_sev) = plt.subplots(1, 2, figsize=(14, 4), sharey=True,
                                          gridspec_kw={'width_ratios': [2.5, 1], 'wspace': 0.12})

    # Reference lines: DualTTA with all 18 augmentations (from main results)
    all_pe_ece = 0.1090
    all_ich_ece = 0.0292

    # Reference lines: No TTA baseline
    no_tta_pe_ece = 0.2391
    no_tta_ich_ece = 0.0514

    # --- Left: per-family ---
    for dname, color, offset in [('PE', color_pe, -bar_width/2), ('ICH', color_ich, bar_width/2)]:
        ece_means = []
        ece_stds = []
        for family in aug_families:
            key = f'family_{family}'
            if key in results[dname]:
                ece_means.append(results[dname][key]['ECE_mean'])
                ece_stds.append(results[dname][key]['ECE_std'])
            else:
                ece_means.append(np.nan)
                ece_stds.append(0)

        x = np.arange(len(aug_families))
        ax_fam.bar(x + offset, ece_means, yerr=ece_stds, width=bar_width,
                   capsize=3, color=color, alpha=0.8, edgecolor='black',
                   linewidth=0.5, label=dname)

    h_pe = ax_fam.axhline(y=all_pe_ece, color=color_pe, linestyle='--', linewidth=1.5)
    h_ich = ax_fam.axhline(y=all_ich_ece, color=color_ich, linestyle='--', linewidth=1.5)
    ax_fam.axhline(y=no_tta_pe_ece, color=color_pe, linestyle='-', linewidth=1.5)
    ax_fam.axhline(y=no_tta_ich_ece, color=color_ich, linestyle='-', linewidth=1.5)

    ax_fam.set_xticks(np.arange(len(aug_families)))
    ax_fam.set_xticklabels(aug_labels, rotation=0, ha='center')
    ax_fam.set_ylabel('ECE $\\downarrow$')
    ax_fam.set_ylim(0, 0.25)
    ax_fam.set_title('Per Augmentation Type', fontweight='bold')
    ax_fam.grid(axis='y', alpha=0.3)

    # --- Right: per-severity ---
    for dname, color, offset in [('PE', color_pe, -bar_width/2), ('ICH', color_ich, bar_width/2)]:
        ece_means = []
        ece_stds = []
        for level in levels:
            key = f'severity_{level}'
            if key in results[dname]:
                ece_means.append(results[dname][key]['ECE_mean'])
                ece_stds.append(results[dname][key]['ECE_std'])
            else:
                ece_means.append(np.nan)
                ece_stds.append(0)

        x = np.arange(len(levels))
        ax_sev.bar(x + offset, ece_means, yerr=ece_stds, width=bar_width,
                   capsize=3, color=color, alpha=0.8, edgecolor='black',
                   linewidth=0.5)

    ax_sev.axhline(y=all_pe_ece, color=color_pe, linestyle='--', linewidth=1.5)
    ax_sev.axhline(y=all_ich_ece, color=color_ich, linestyle='--', linewidth=1.5)
    ax_sev.axhline(y=no_tta_pe_ece, color=color_pe, linestyle='-', linewidth=1.5)
    ax_sev.axhline(y=no_tta_ich_ece, color=color_ich, linestyle='-', linewidth=1.5)

    ax_sev.set_xticks(np.arange(len(levels)))
    ax_sev.set_xticklabels([f'Level {l}' for l in levels])
    ax_sev.set_ylabel('ECE $\\downarrow$')
    ax_sev.set_title('Per Severity Level', fontweight='bold')
    ax_sev.grid(axis='y', alpha=0.3)

    # Panel labels
    ax_fam.text(-0.08, 1.08, 'A', transform=ax_fam.transAxes,
                fontsize=16, fontweight='bold', va='top')
    ax_sev.text(-0.12, 1.08, 'B', transform=ax_sev.transAxes,
                fontsize=16, fontweight='bold', va='top')

    # Single shared legend below both subplots
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=color_pe, edgecolor='black', linewidth=0.5, alpha=0.8),
        plt.Rectangle((0, 0), 1, 1, facecolor=color_ich, edgecolor='black', linewidth=0.5, alpha=0.8),
        plt.Line2D([0], [0], color=color_pe, linestyle='--', linewidth=1.5),
        plt.Line2D([0], [0], color=color_ich, linestyle='--', linewidth=1.5),
        plt.Line2D([0], [0], color=color_pe, linestyle='-', linewidth=1.5),
        plt.Line2D([0], [0], color=color_ich, linestyle='-', linewidth=1.5),
    ]
    labels = ['PE', 'ICH', 'PE — All augs.', 'ICH — All augs.', 'PE — No TTA', 'ICH — No TTA']
    fig.legend(handles, labels, loc='lower center', ncol=6, frameon=False,
               bbox_to_anchor=(0.5, -0.08), fontsize=15)

    plt.savefig(str(plots_dir / 'ablation_dual_barplot.png'),
                dpi=600, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nSaved: {plots_dir / 'ablation_dual_barplot.png'}")

    # =========================================================================
    # Generate Brier score bar plot (same layout)
    # =========================================================================
    all_pe_brier = 0.1851
    all_ich_brier = 0.0743

    fig, (ax_fam, ax_sev) = plt.subplots(1, 2, figsize=(14, 4), sharey=True,
                                          gridspec_kw={'width_ratios': [2.5, 1], 'wspace': 0.12})

    # --- Left: per-family ---
    for dname, color, offset in [('PE', color_pe, -bar_width/2), ('ICH', color_ich, bar_width/2)]:
        brier_means = []
        brier_stds = []
        for family in aug_families:
            key = f'family_{family}'
            if key in results[dname]:
                brier_means.append(results[dname][key]['Brier_mean'])
                brier_stds.append(results[dname][key]['Brier_std'])
            else:
                brier_means.append(np.nan)
                brier_stds.append(0)

        x = np.arange(len(aug_families))
        ax_fam.bar(x + offset, brier_means, yerr=brier_stds, width=bar_width,
                   capsize=3, color=color, alpha=0.8, edgecolor='black',
                   linewidth=0.5, label=dname)

    ax_fam.axhline(y=all_pe_brier, color=color_pe, linestyle='--', linewidth=1.5)
    ax_fam.axhline(y=all_ich_brier, color=color_ich, linestyle='--', linewidth=1.5)

    ax_fam.set_xticks(np.arange(len(aug_families)))
    ax_fam.set_xticklabels(aug_labels, rotation=0, ha='center')
    ax_fam.set_ylabel('Brier Score $\\downarrow$')
    ax_fam.set_title('Per Augmentation Type', fontweight='bold')
    ax_fam.grid(axis='y', alpha=0.3)

    # --- Right: per-severity ---
    for dname, color, offset in [('PE', color_pe, -bar_width/2), ('ICH', color_ich, bar_width/2)]:
        brier_means = []
        brier_stds = []
        for level in levels:
            key = f'severity_{level}'
            if key in results[dname]:
                brier_means.append(results[dname][key]['Brier_mean'])
                brier_stds.append(results[dname][key]['Brier_std'])
            else:
                brier_means.append(np.nan)
                brier_stds.append(0)

        x = np.arange(len(levels))
        ax_sev.bar(x + offset, brier_means, yerr=brier_stds, width=bar_width,
                   capsize=3, color=color, alpha=0.8, edgecolor='black',
                   linewidth=0.5)

    ax_sev.axhline(y=all_pe_brier, color=color_pe, linestyle='--', linewidth=1.5)
    ax_sev.axhline(y=all_ich_brier, color=color_ich, linestyle='--', linewidth=1.5)

    ax_sev.set_xticks(np.arange(len(levels)))
    ax_sev.set_xticklabels([f'Level {l}' for l in levels])
    ax_sev.set_ylabel('Brier Score $\\downarrow$')
    ax_sev.set_title('Per Severity Level', fontweight='bold')
    ax_sev.grid(axis='y', alpha=0.3)

    # Panel labels
    ax_fam.text(-0.08, 1.08, 'A', transform=ax_fam.transAxes,
                fontsize=16, fontweight='bold', va='top')
    ax_sev.text(-0.12, 1.08, 'B', transform=ax_sev.transAxes,
                fontsize=16, fontweight='bold', va='top')

    # Single shared legend below both subplots
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=color_pe, edgecolor='black', linewidth=0.5, alpha=0.8),
        plt.Rectangle((0, 0), 1, 1, facecolor=color_ich, edgecolor='black', linewidth=0.5, alpha=0.8),
        plt.Line2D([0], [0], color=color_pe, linestyle='--', linewidth=1.5),
        plt.Line2D([0], [0], color=color_ich, linestyle='--', linewidth=1.5),
    ]
    labels = ['PE', 'ICH', 'PE — All augs.', 'ICH — All augs.']
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.08), fontsize=15)

    plt.savefig(str(plots_dir / 'ablation_dual_brier_barplot.png'),
                dpi=600, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {plots_dir / 'ablation_dual_brier_barplot.png'}")

    # =========================================================================
    # Save summary CSV
    # =========================================================================
    rows = []
    for dname in ['PE', 'ICH']:
        for family in aug_families:
            key = f'family_{family}'
            if key in results[dname]:
                m = results[dname][key]
                rows.append({'Dataset': dname, 'Ablation': 'Per-family', 'Config': family.capitalize(),
                             'ECE_mean': m['ECE_mean'], 'ECE_std': m['ECE_std'],
                             'Brier_mean': m['Brier_mean'], 'Brier_std': m['Brier_std']})
        for level in levels:
            key = f'severity_{level}'
            if key in results[dname]:
                m = results[dname][key]
                rows.append({'Dataset': dname, 'Ablation': 'Per-severity', 'Config': f'Level {level}',
                             'ECE_mean': m['ECE_mean'], 'ECE_std': m['ECE_std'],
                             'Brier_mean': m['Brier_mean'], 'Brier_std': m['Brier_std']})

    df = pd.DataFrame(rows)
    csv_out = plots_dir / 'ablation_dual_results.csv'
    df.to_csv(csv_out, index=False)
    print(f"Saved: {csv_out}")

    # =========================================================================
    # Print LaTeX table
    # =========================================================================
    print("\n% LaTeX table:")
    print("\\begin{table}[t]")
    print("\\centering")
    print("\\caption{DualTTA ablation: ECE when trained with individual augmentation families (all 3 severity levels) or individual severity levels (all 6 families). Values are mean $\\pm$ std over three seeds.}")
    print("\\label{tab:ablation_dual}")
    print("\\resizebox{\\linewidth}{!}{")
    print("\\setlength{\\tabcolsep}{8pt}")
    print("\\begin{tabular}{@{}llcc@{}}")
    print("\\toprule")
    print("& & \\textbf{PE ECE} $\\downarrow$ & \\textbf{ICH ECE} $\\downarrow$ \\\\")
    print("\\midrule")

    # Per-family rows
    for i, family in enumerate(aug_families):
        label = aug_labels[i]
        pe_key = f'family_{family}'
        ich_key = f'family_{family}'
        pe_str = f"{results['PE'][pe_key]['ECE_mean']:.3f} $\\pm$ {results['PE'][pe_key]['ECE_std']:.3f}" if pe_key in results['PE'] else "---"
        ich_str = f"{results['ICH'][ich_key]['ECE_mean']:.3f} $\\pm$ {results['ICH'][ich_key]['ECE_std']:.3f}" if ich_key in results['ICH'] else "---"
        prefix = "\\multirow{6}{*}{\\rotatebox[origin=c]{90}{Per-family}} " if i == 0 else ""
        print(f"{prefix}& {label} & {pe_str} & {ich_str} \\\\")

    print("\\midrule")

    # Per-severity rows
    for j, level in enumerate(levels):
        pe_key = f'severity_{level}'
        ich_key = f'severity_{level}'
        pe_str = f"{results['PE'][pe_key]['ECE_mean']:.3f} $\\pm$ {results['PE'][pe_key]['ECE_std']:.3f}" if pe_key in results['PE'] else "---"
        ich_str = f"{results['ICH'][ich_key]['ECE_mean']:.3f} $\\pm$ {results['ICH'][ich_key]['ECE_std']:.3f}" if ich_key in results['ICH'] else "---"
        prefix = "\\multirow{3}{*}{\\rotatebox[origin=c]{90}{Per-sev.}} " if j == 0 else ""
        print(f"{prefix}& Level {level} & {pe_str} & {ich_str} \\\\")

    print("\\midrule")
    # All augmentations row (from main results)
    print("& All (18 augs.) & --- $\\pm$ --- & --- $\\pm$ --- \\\\")
    print("\\bottomrule")
    print("\\end{tabular}}")
    print("\\end{table}")


if __name__ == '__main__':
    main()
