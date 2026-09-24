#!/usr/bin/env python3
"""
Calibration plots for TTA weight strategies.
Compares different TTA methods on PE and ICH datasets.

Fixed issues (v2):
- Proper fixed-bin calibration (no sklearn calibration_curve for bootstrap)
- Consistent binning across ECE, curves, and CI
- ID-based multi-model aggregation
- Correct bootstrap CI computation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_auc_score, brier_score_loss
import warnings
import os

# Set random seed for reproducibility
RANDOM_SEED = 42

# Default plot settings (will be overridden for paper figure)
DEFAULT_RCPARAMS = {
    'font.size': 11,
    'font.family': 'sans-serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.figsize': (5, 5),
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
}
plt.rcParams.update(DEFAULT_RCPARAMS)


# =============================================================================
# PER-MODEL METRICS LOADING
# =============================================================================









# =============================================================================
# FIXED-BIN CALIBRATION FUNCTIONS
# =============================================================================

def compute_calibration_curve_fixed_bins(y_true, y_prob, n_bins=10):
    """
    Compute calibration curve with FIXED uniform bins.

    Unlike sklearn's calibration_curve, this:
    - Always returns n_bins values (NaN for empty bins)
    - Uses consistent bin edges [0, 0.1), [0.1, 0.2), ..., [0.9, 1.0]
    - Handles edge cases (y_prob=0, y_prob=1) correctly

    Returns:
        bin_centers: (n_bins,) center of each bin
        mean_pred: (n_bins,) mean predicted probability in each bin (NaN if empty)
        frac_pos: (n_bins,) fraction of positives in each bin (NaN if empty)
        bin_counts: (n_bins,) number of samples in each bin
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    # Fixed bin edges: [0, 0.1, 0.2, ..., 1.0]
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    mean_pred = np.full(n_bins, np.nan)
    frac_pos = np.full(n_bins, np.nan)
    bin_counts = np.zeros(n_bins, dtype=int)

    for i in range(n_bins):
        # Use [lower, upper) for all bins except the last which is [lower, upper]
        if i < n_bins - 1:
            in_bin = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        else:
            # Last bin includes right edge
            in_bin = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])

        bin_counts[i] = np.sum(in_bin)
        if bin_counts[i] > 0:
            mean_pred[i] = np.mean(y_prob[in_bin])
            frac_pos[i] = np.mean(y_true[in_bin])

    return bin_centers, mean_pred, frac_pos, bin_counts


def compute_ece_fixed_bins(y_true, y_prob, n_bins=10):
    """
    Compute Expected Calibration Error using fixed bins.

    Uses the same binning as compute_calibration_curve_fixed_bins for consistency.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n_samples = len(y_true)

    if n_samples == 0:
        return np.nan

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        if i < n_bins - 1:
            in_bin = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        else:
            in_bin = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])

        n_in_bin = np.sum(in_bin)
        if n_in_bin > 0:
            avg_confidence = np.mean(y_prob[in_bin])
            avg_accuracy = np.mean(y_true[in_bin])
            ece += np.abs(avg_confidence - avg_accuracy) * (n_in_bin / n_samples)

    return ece




# =============================================================================
# DATA LOADING FUNCTIONS (with ID-based joins for multi-model aggregation)
# =============================================================================

def load_pe_predictions_df(predictions_dir: str, method: str, model_idx: int = 0):
    """Load PE prediction CSV as DataFrame for a given method and model index."""
    filepath = Path(predictions_dir) / f"method_{method}_model_{model_idx}_predictions.csv"
    if filepath.exists():
        return pd.read_csv(filepath)
    return None






# =============================================================================
# PER-MODEL LOADING (for inter-model variance)
# =============================================================================

def load_pe_per_model(predictions_dir: str, method: str):
    """
    Load PE predictions for each model seed separately.

    Returns:
        List of (probs, labels) tuples, one per model. Empty list if no data.
    """
    per_model = []
    for model_idx in range(3):
        df = load_pe_predictions_df(predictions_dir, method, model_idx)
        if df is not None and 'probability' in df.columns and 'label' in df.columns:
            per_model.append((df['probability'].values, df['label'].values))
    return per_model




# =============================================================================
# ADAPTIVE (QUANTILE) BINNING FUNCTIONS
# =============================================================================

def compute_adaptive_bin_edges(all_probs, n_bins=10):
    """
    Compute adaptive bin edges from pooled probabilities so each bin has
    roughly the same number of samples.

    Args:
        all_probs: 1-D array of predicted probabilities (pooled across seeds)
        n_bins: number of bins

    Returns:
        bin_edges: (n_bins+1,) array with edges clamped to [0, 1]
    """
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(all_probs, quantiles)
    edges[0] = 0.0
    edges[-1] = 1.0
    return edges


def compute_calibration_curve_adaptive(y_true, y_prob, bin_edges):
    """
    Compute calibration curve using pre-computed adaptive bin edges.

    Returns:
        mean_pred: (n_bins,) mean predicted probability per bin (NaN if empty)
        frac_pos:  (n_bins,) fraction of positives per bin (NaN if empty)
        bin_counts:(n_bins,) samples per bin
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n_bins = len(bin_edges) - 1

    mean_pred = np.full(n_bins, np.nan)
    frac_pos = np.full(n_bins, np.nan)
    bin_counts = np.zeros(n_bins, dtype=int)

    for i in range(n_bins):
        if i < n_bins - 1:
            in_bin = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        else:
            in_bin = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])

        bin_counts[i] = np.sum(in_bin)
        if bin_counts[i] > 0:
            mean_pred[i] = np.mean(y_prob[in_bin])
            frac_pos[i] = np.mean(y_true[in_bin])

    return mean_pred, frac_pos, bin_counts


def intermodel_calibration_adaptive(per_model_data, n_bins=10):
    """
    Compute calibration curve with inter-model variance using adaptive bins.

    Bin edges are determined from the pooled predictions across all seeds,
    ensuring each bin has roughly equal sample count and consistent edges
    across seeds for proper averaging.

    Args:
        per_model_data: list of (probs, labels) for each model seed
        n_bins: number of bins

    Returns:
        bin_edges: (n_bins+1,) adaptive bin edges
        mean_frac_pos: (n_bins,) mean fraction of positives across seeds
        lower: (n_bins,) mean - std
        upper: (n_bins,) mean + std
        mean_mean_pred: (n_bins,) mean predicted probability across seeds
    """
    # Pool all seeds' probabilities to determine shared bin edges
    pooled_probs = np.concatenate([probs for probs, _ in per_model_data])
    bin_edges = compute_adaptive_bin_edges(pooled_probs, n_bins)

    all_frac_pos = []
    all_mean_pred = []

    for probs, labels in per_model_data:
        mean_pred, frac_pos, _ = compute_calibration_curve_adaptive(
            labels, probs, bin_edges
        )
        all_frac_pos.append(frac_pos)
        all_mean_pred.append(mean_pred)

    all_frac_pos = np.array(all_frac_pos)
    all_mean_pred = np.array(all_mean_pred)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_frac = np.nanmean(all_frac_pos, axis=0)
        std_frac = np.nanstd(all_frac_pos, axis=0)
        mean_pred_avg = np.nanmean(all_mean_pred, axis=0)

    lower = mean_frac - std_frac
    upper = mean_frac + std_frac

    return bin_edges, mean_frac, lower, upper, mean_pred_avg


# =============================================================================
# INTER-MODEL VARIANCE FUNCTIONS
# =============================================================================



def compute_nll(y_true, y_prob, eps=1e-15):
    """Compute negative log-likelihood (binary cross-entropy)."""
    y_prob = np.clip(y_prob, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob))


def compute_all_intermodel_metrics(per_model_data, n_bins=10):
    """
    Compute all metrics per model seed and return mean ± std.

    Args:
        per_model_data: list of (probs, labels) for each model seed
        n_bins: number of bins for ECE

    Returns:
        Dict mapping metric_name to (mean, std). Metrics:
        AUC, Brier, ECE, NLL, Accuracy, Precision, Recall, Specificity
    """
    metric_lists = {
        'AUC': [], 'Brier': [], 'ECE': [], 'NLL': [],
        'Accuracy': [], 'Precision': [], 'Recall': [], 'Specificity': []
    }

    for probs, labels in per_model_data:
        probs_clipped = np.clip(probs, 0.0, 1.0)
        metric_lists['AUC'].append(roc_auc_score(labels, probs))
        metric_lists['Brier'].append(brier_score_loss(labels, probs_clipped))
        metric_lists['ECE'].append(compute_ece_fixed_bins(labels, probs_clipped, n_bins=n_bins))
        metric_lists['NLL'].append(compute_nll(labels, probs_clipped))

        preds = (probs >= 0.5).astype(int)
        metric_lists['Accuracy'].append(np.mean(preds == labels))

        tp = np.sum((preds == 1) & (labels == 1))
        fp = np.sum((preds == 1) & (labels == 0))
        fn = np.sum((preds == 0) & (labels == 1))
        tn = np.sum((preds == 0) & (labels == 0))

        metric_lists['Precision'].append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
        metric_lists['Recall'].append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        metric_lists['Specificity'].append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)

    result = {}
    for key, values in metric_lists.items():
        result[key] = (np.mean(values), np.std(values))
    return result


def print_metrics_table(dataset_name: str, all_methods_metrics: dict):
    """
    Print a formatted metrics table and return as DataFrame.

    Args:
        dataset_name: e.g., "PE" or "ICH"
        all_methods_metrics: dict mapping method_name -> output of compute_all_intermodel_metrics

    Returns:
        pd.DataFrame with the results
    """
    print(f"\n{'='*90}")
    print(f" {dataset_name} Results (Inter-Model Mean ± Std, N=3 seeds)")
    print(f"{'='*90}")

    metric_names = ['AUC', 'Brier', 'ECE', 'NLL', 'Accuracy']
    header = f"{'Method':<12}" + "".join(f"{'':>2}{m:>16}" for m in metric_names)
    print(header)
    print("-" * 90)

    rows = []
    for method_name, metrics in all_methods_metrics.items():
        row = {'Method': method_name}
        parts = [f"{method_name:<12}"]
        for m in metric_names:
            mean, std = metrics[m]
            parts.append(f"  {mean:.4f}±{std:.4f}")
            row[f'{m}_mean'] = mean
            row[f'{m}_std'] = std
        # Also store Precision, Recall, Specificity
        for m in ['Precision', 'Recall', 'Specificity']:
            mean, std = metrics[m]
            row[f'{m}_mean'] = mean
            row[f'{m}_std'] = std
        print("".join(parts))
        rows.append(row)

    print(f"{'='*90}\n")
    return pd.DataFrame(rows)


# Alias for backward compatibility - use the fixed-bin version
def compute_ece(y_true, y_prob, n_bins=10):
    """Compute Expected Calibration Error (wrapper for fixed-bin version)."""
    return compute_ece_fixed_bins(y_true, y_prob, n_bins=n_bins)








def plot_calibration_curve(ax, y_true, y_prob, label, color, n_bins=10,
                          marker='o', linestyle='-'):
    """Plot a single calibration curve on the given axis using fixed bins."""
    bin_centers, mean_pred, frac_pos, _ = compute_calibration_curve_fixed_bins(
        y_true, y_prob, n_bins=n_bins
    )
    ece = compute_ece(y_true, y_prob, n_bins=n_bins)

    # Mask NaN values for plotting
    valid = ~np.isnan(frac_pos)
    if not np.any(valid):
        return None, None

    x_valid = mean_pred[valid]
    y_valid = frac_pos[valid]

    # Sort by x for proper line plotting
    sort_idx = np.argsort(x_valid)
    x_valid = x_valid[sort_idx]
    y_valid = y_valid[sort_idx]

    ax.plot(x_valid, y_valid,
            marker=marker, markersize=5, linewidth=1.8,
            label=f'{label} (ECE={ece:.3f})', color=color, linestyle=linestyle)
    return frac_pos, mean_pred






def get_method_colors_markers():
    """Return consistent color and marker dictionaries for methods."""
    colors = {
        # No TTA — golden amber (pops against reds & blues)
        'Baseline': '#D4A017',      # Golden amber
        # Simple aggregation — burgundy/red (tighter range)
        'Equal': '#8B1A1A',         # Dark burgundy
        'Max': '#B33030',           # Medium burgundy-red
        'GPS': '#D45050',           # Lighter burgundy-red
        # Learned TTA — blues (tighter range)
        'V_ATTA': '#1A5276',        # Dark blue
        'AugTTA': '#2874A6',        # Medium blue
        'DUAL': '#3498DB',          # Lighter blue
    }
    markers = {
        'Baseline': 'o',
        'Equal': 's',
        'Max': '^',
        'V_ATTA': 'D',
        'AugTTA': 'v',
        'DUAL': 'p',
        'GPS': 'h',
    }
    return colors, markers


def sort_methods_by_ece(methods_data: dict, n_bins: int = 10):
    """Sort methods by ECE (lowest to highest)."""
    ece_list = []
    for method_name, (y_prob, y_true) in methods_data.items():
        if y_prob is not None and len(y_prob) > 0:
            ece = compute_ece(y_true, y_prob, n_bins=n_bins)
            ece_list.append((method_name, ece))
    # Sort by ECE ascending
    ece_list.sort(key=lambda x: x[1])
    return [m[0] for m in ece_list]


def create_calibration_plot(methods_data: dict, title: str, output_path: str, n_bins: int = 10):
    """
    Create a calibration plot comparing multiple methods.

    Args:
        methods_data: dict mapping method_name -> (y_prob, y_true)
        title: Plot title
        output_path: Path to save the figure
        n_bins: Number of calibration bins
    """
    fig, ax = plt.subplots(figsize=(5.5, 5))

    colors, markers = get_method_colors_markers()

    # Plot perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.7, label='Perfect')

    # Sort methods by ECE (lowest to highest)
    sorted_methods = sort_methods_by_ece(methods_data, n_bins)

    # Plot each method in sorted order
    for method_name in sorted_methods:
        y_prob, y_true = methods_data[method_name]
        if y_prob is not None and len(y_prob) > 0:
            color = colors.get(method_name, '#333333')
            marker = markers.get(method_name, 'o')
            plot_calibration_curve(ax, y_true, y_prob, method_name, color,
                                  n_bins=n_bins, marker=marker)

    ax.set_xlabel('Mean Predicted Probability')
    ax.set_ylabel('Fraction of Positives')
    ax.set_title(title, fontweight='bold')
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.legend(loc='upper left', framealpha=0.9, edgecolor='none')
    ax.set_aspect('equal')

    # Add subtle grid
    ax.grid(True, alpha=0.2, linestyle='-', linewidth=0.5)

    # Set ticks
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")
    return fig






def create_paper_figure(pe_per_model: dict, ich_per_model: dict, output_path: str,
                        n_bins: int = 10):
    """
    Create a side-by-side calibration figure for paper publication.

    Uses inter-model variance (mean ± std across 3 seeds) for CI bands
    instead of bootstrap resampling.

    Args:
        pe_per_model: Dict mapping method_name -> list of (probs, labels) per seed
        ich_per_model: Dict mapping method_name -> list of (probs, labels) per seed
        output_path: Path to save figure
        n_bins: Number of calibration bins
    """
    # Paper-quality settings
    plt.rcParams.update({
        'font.size': 14,
        'font.family': 'sans-serif',
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 11,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Define consistent colors and markers for all methods
    # Grouped: No TTA (gray), Simple aggregation (reds), Learned TTA (blues)
    method_colors = {
        # No TTA — golden amber (pops against reds & blues)
        'Baseline': '#D4A017',      # Golden amber
        # Simple aggregation — burgundy/red (tighter range)
        'Equal': '#8B1A1A',         # Dark burgundy
        'Max': '#B33030',           # Medium burgundy-red
        'GPS': '#D45050',           # Lighter burgundy-red
        # Learned TTA — blues (tighter range)
        'V_ATTA': '#1A5276',        # Dark blue
        'AugTTA': '#2874A6',        # Medium blue
        'DUAL': '#3498DB',          # Lighter blue
    }

    method_markers = {
        'V_ATTA': 'D',
        'DUAL': 'p',
        'GPS': 'h',
        'AugTTA': 'v',
        'Equal': 's',
        'Baseline': 'o',
        'Max': '^',
    }

    # Display names for legend (map internal keys to paper-friendly names)
    method_display_names = {
        'Baseline': 'No TTA',
        'V_ATTA': 'V-ATTA',
        'DUAL': 'DualTTA',
        'GPS': 'GPS',
        'AugTTA': 'AugTTA',
        'Equal': 'Equal',
        'Max': 'Max',
    }

    # Fixed legend order: No TTA, then Simple Aggregation (reds), then Learned TTA (blues)
    legend_order = ['Baseline', 'Equal', 'Max', 'GPS', 'V_ATTA', 'AugTTA', 'DUAL']

    def plot_panel(ax, per_model_data, title, panel_label, show_legend=True):
        """Plot one panel using adaptive binning with inter-model variance for CI bands."""
        # Plot perfect calibration line
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.7, label='Perfect')

        # Use fixed legend order, filtering to methods present in this panel
        sorted_methods = [m for m in legend_order if m in per_model_data]

        # Plot each method in sorted order
        for method_name in sorted_methods:
            model_list = per_model_data[method_name]
            if not model_list:
                continue

            color = method_colors.get(method_name, '#333333')
            marker = method_markers.get(method_name, 'o')
            display_name = method_display_names.get(method_name, method_name)

            # Compute inter-model calibration curve with adaptive binning
            bin_edges, mean_frac, lower, upper, mean_pred_avg = \
                intermodel_calibration_adaptive(model_list, n_bins=n_bins)

            # Compute AUC per model for legend
            aucs = [roc_auc_score(labels, probs)
                    for probs, labels in model_list]
            auc_mean = np.mean(aucs)
            auc_std = np.std(aucs)

            # Mask NaN values for plotting
            valid = ~np.isnan(mean_frac)
            if not np.any(valid):
                continue

            x_valid = mean_pred_avg[valid]
            y_valid = mean_frac[valid]
            lower_valid = lower[valid]
            upper_valid = upper[valid]

            # Sort by x for proper line plotting
            sort_idx = np.argsort(x_valid)
            x_valid = x_valid[sort_idx]
            y_valid = y_valid[sort_idx]
            lower_valid = lower_valid[sort_idx]
            upper_valid = upper_valid[sort_idx]

            # Plot inter-model variance band
            ax.fill_between(x_valid, lower_valid, upper_valid, color=color, alpha=0.15)

            # Legend with mean ± std AUC
            label = f'{display_name} (AUC={auc_mean:.3f}\u00B1{auc_std:.3f})'

            # Plot mean line
            ax.plot(x_valid, y_valid,
                    marker=marker, markersize=7, linewidth=2,
                    label=label, color=color)

        ax.set_xlabel('Mean Predicted Probability', fontsize=16)
        ax.set_ylabel('Fraction of Positives', fontsize=16)
        ax.set_title(title, fontsize=18, fontweight='bold')
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

        # Add panel label (A, B)
        ax.text(-0.12, 1.05, panel_label, transform=ax.transAxes,
                fontsize=20, fontweight='bold', va='top')

        if show_legend:
            ax.legend(loc='upper left', framealpha=0.0, edgecolor='none', fontsize=10)

    # Plot PE (left panel)
    plot_panel(axes[0], pe_per_model, 'PE Model', 'A', show_legend=True)

    # Plot ICH (right panel)
    plot_panel(axes[1], ich_per_model, 'ICH Model', 'B', show_legend=True)

    # Reduce spacing between panels
    plt.subplots_adjust(wspace=0.05)
    plt.savefig(output_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved paper figure: {output_path}")

    # Reset to default settings
    plt.rcParams.update(plt.rcParamsDefault)
    return fig


def main():
    # Paths. Defaults sit next to this file; override with OUTPUT_ROOT / PLOTS_DIR.
    # OUTPUT_ROOT must match the one used by run_paper_results.sh.
    repo_dir = Path(__file__).resolve().parent
    base_results = Path(os.environ.get("OUTPUT_ROOT", repo_dir / "final_results"))
    run_name = os.environ.get("RUN_NAME", "no_pixelize_translation_0.01_50_nn")
    pe_predictions_dir = str(base_results / "pe" / run_name)
    ich_predictions_dir = str(base_results / "ich" / run_name)
    output_dir = Path(os.environ.get("PLOTS_DIR", repo_dir / "plots"))
    output_dir.mkdir(parents=True, exist_ok=True)

    n_bins = 10

    # Helper to load and print per-model data
    def load_and_report(per_model, method):
        n_models = len(per_model)
        n_samples = len(per_model[0][0])
        eces = [compute_ece_fixed_bins(l, p, n_bins=n_bins) for p, l in per_model]
        print(f"  {method}: {n_models} models, {n_samples} samples, "
              f"ECE={np.mean(eces):.4f}\u00B1{np.std(eces):.4f}")

    # =========================================================================
    # LOAD PE PER-MODEL DATA (all 7 methods × 3 seeds)
    # =========================================================================
    all_methods = ['Baseline', 'Equal', 'Max', 'V_ATTA', 'AugTTA', 'DUAL', 'GPS']

    print("Loading PE per-model predictions...")
    pe_per_model = {}
    for method in all_methods:
        per_model = load_pe_per_model(pe_predictions_dir, method)
        if per_model:
            pe_per_model[method] = per_model
            load_and_report(per_model, method)
        else:
            print(f"  {method}: No data found")

    # =========================================================================
    # LOAD ICH PER-MODEL DATA (all 7 methods × 3 seeds from same directory)
    # =========================================================================
    print("\nLoading ICH per-model predictions...")
    ich_per_model = {}

    for method in all_methods:
        per_model = load_pe_per_model(ich_predictions_dir, method)
        if per_model:
            ich_per_model[method] = per_model
            load_and_report(per_model, method)
        else:
            print(f"  {method}: No data found")

    # =========================================================================
    # METRICS TABLES (inter-model mean ± std)
    # =========================================================================
    pe_table = None
    if pe_per_model:
        pe_metrics = {}
        for method, per_model in pe_per_model.items():
            pe_metrics[method] = compute_all_intermodel_metrics(per_model, n_bins=n_bins)
        pe_table = print_metrics_table("PE", pe_metrics)
        pe_table.to_csv(str(output_dir / "pe_intermodel_metrics.csv"), index=False)
        print(f"Saved: {output_dir / 'pe_intermodel_metrics.csv'}")

    ich_table = None
    if ich_per_model:
        ich_metrics = {}
        for method, per_model in ich_per_model.items():
            ich_metrics[method] = compute_all_intermodel_metrics(per_model, n_bins=n_bins)
        ich_table = print_metrics_table("ICH", ich_metrics)
        ich_table.to_csv(str(output_dir / "ich_intermodel_metrics.csv"), index=False)
        print(f"Saved: {output_dir / 'ich_intermodel_metrics.csv'}")

    # =========================================================================
    # PAPER FIGURE (inter-model variance bands)
    # =========================================================================
    if pe_per_model and ich_per_model:
        print("\nGenerating paper figure with inter-model variance bands...")
        create_paper_figure(
            pe_per_model, ich_per_model,
            output_path=str(output_dir / "calibration_paper_figure.png"),
            n_bins=n_bins,
        )
        print(f"Paper figure saved to: {output_dir / 'calibration_paper_figure.png'}")

    # =========================================================================
    # INDIVIDUAL CALIBRATION PLOTS (still using averaged predictions)
    # =========================================================================
    # Build averaged data for backward-compatible individual plots
    pe_data = {}
    for method, per_model in pe_per_model.items():
        # Average predictions across models (join on index, since same images)
        avg_probs = np.mean([p for p, l in per_model], axis=0)
        labels = per_model[0][1]
        pe_data[method] = (avg_probs, labels)

    ich_data = {}
    for method, per_model in ich_per_model.items():
        avg_probs = np.mean([p for p, l in per_model], axis=0)
        labels = per_model[0][1]
        ich_data[method] = (avg_probs, labels)

    if pe_data:
        create_calibration_plot(
            pe_data,
            title="PE Model: Calibration by TTA Strategy",
            output_path=str(output_dir / "calibration_pe.png"),
            n_bins=n_bins
        )

    if ich_data:
        create_calibration_plot(
            ich_data,
            title="ICH Model: Calibration by TTA Strategy",
            output_path=str(output_dir / "calibration_ich.png"),
            n_bins=n_bins
        )

    print("\nDone!")


if __name__ == "__main__":
    main()
