#!/usr/bin/env python3
"""
Train and evaluate test-time augmentation (TTA) aggregation strategies for
black-box calibration.

Accompanies "Improving Calibration of Black-Box Radiology AI Using Test-Time
Augmentation" (UNSURE workshop @ MICCAI 2026).

Everything here works on the probability outputs of a frozen classifier, read from
CSV files; no model or image data is loaded. Weights are fitted on the validation
split and evaluated on the test split, optionally averaged over several model seeds.

Methods (selected with --methods):
- Baseline  No TTA: the unaugmented prediction p0
- Equal     Mean over the original and all augmented predictions
- Max       Element-wise maximum across augmentations, per class
- GPS       Greedy Policy Search: up to 3 augmentations minimising validation NLL
- V_ATTA    One weight per augmentation type, blended with p0 via a learned omega
            that is reduced per case to preserve the baseline argmax
- AugTTA    One non-negative weight per individual augmentation, including the
            original; no grouping and no blending
- DUAL      DualTTA, the method proposed in the paper: per-augmentation weights
            combined with omega blending. The baseline enters only through the
            blend. Training preserves the baseline argmax; at inference the full
            omega is used when the aggregated prediction is more confident than
            the baseline by more than tau = 0.10.

Note: the ECE reported here uses 15 bins. The paper reports ECE with 10 bins,
computed by calibration_plots.py.

Attribution: V_ATTA, the omega-blending inside DUAL, the Calibration training loop
and the calibration metrics are derived from the M/V-ATTA reference implementation
(https://github.com/pedrormconde/MV-ATTA, Conde et al., arXiv:2304.05104), adapted
from logits to probabilities. The GPS selection procedure is derived from
https://github.com/alexlyzhov/gps-augment-uai-reupload (Lyzhov et al., UAI 2020),
used under the BSD 2-Clause License. See NOTICE for full details.
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, precision_score, recall_score, confusion_matrix
from scipy import stats
import argparse
import pickle
import hashlib
import wandb
import matplotlib.pyplot as plt
import pandas as pd

# NOTE: sys.path modifications and project-specific imports are moved to main()
# after wandb.init() to avoid wandb seeing broken distributions in custom paths


def group_augmentations_by_type(predictions_dict, selected_augmentations=None):
    """
    Group augmentations by type and average probabilities within each group.
    
    Args:
        predictions_dict: Dictionary mapping image_id to dict of augmentation predictions
        selected_augmentations: List of (aug_type, levels) tuples, or None for all standard levels (1-3 for ICH)
    
    Returns:
        grouped_dict: {image_id: {
            'original': prob,  # Keep as probability
            'translation': averaged_prob_vector,  # Shape: (2,) [prob_no_ICH, prob_ICH]
            'rotation': averaged_prob_vector,
            'scaling': averaged_prob_vector,
            'noise': averaged_prob_vector,
            'pixelize': averaged_prob_vector
        }}
    """
    # Get augmentation types dynamically from selected_augmentations
    # If selected_augmentations is provided, extract types from it
    # Otherwise, use all standard types
    if selected_augmentations is not None:
        aug_types = [aug_type for aug_type, _ in selected_augmentations]
    else:
        # Default to standard augmentation types for ICH
        aug_types = ['translation', 'rotation', 'scaling', 'noise', 'pixelize']
    
    grouped_dict = {}
    
    # Build mapping of augmentation type to selected levels
    aug_type_to_levels = {}
    if selected_augmentations is not None:
        for aug_type, levels in selected_augmentations:
            aug_type_to_levels[aug_type] = levels
    else:
        # Default: use all levels 1-3 for standard augmentation types (ICH uses 1-3, not 1-6)
        for aug_type in aug_types:
            aug_type_to_levels[aug_type] = list(range(1, 4))
    
    for image_id, preds in predictions_dict.items():
        grouped_preds = {}
        
        # Keep original as probability
        if 'original' in preds:
            grouped_preds['original'] = preds['original']
        
        # Group by type and average probabilities (only for selected levels)
        for aug_type in aug_types:
            aug_probs = []
            levels_to_use = aug_type_to_levels.get(aug_type, [])
            
            for level in levels_to_use:
                aug_key = f'{aug_type}_level_{level}'
                if aug_key in preds:
                    prob = preds[aug_key]
                    # Keep as probability: [prob_no_ICH, prob_ICH]
                    prob_clamped = np.clip(prob, 1e-8, 1.0 - 1e-8)
                    prob_no_ich = 1.0 - prob_clamped
                    prob_vector = np.array([prob_no_ich, prob_clamped])
                    aug_probs.append(prob_vector)
            
            if aug_probs:
                # Average probabilities within this augmentation type
                averaged_prob = np.mean(aug_probs, axis=0)
                grouped_preds[aug_type] = averaged_prob
        
        if grouped_preds:
            grouped_dict[image_id] = grouped_preds
    
    return grouped_dict

# V_ATTA model class - Exact implementation from M-ATTA repository
class V_ATTA(torch.nn.Module):
    """
    Derived from V_ATTA in https://github.com/pedrormconde/MV-ATTA (Conde et al.),
    adapted from logits to probabilities. See NOTICE.

    V_ATTA: One weight per augmentation type + global mixing weight ω.
    
    Modified to work with probabilities instead of logits.
    
    Learns:
    - W ∈ R^(1×M): one scalar weight per augmentation type (after grouping)
    - ω: global mixing weight between original and TTA prediction
    
    Forward pass (working with probabilities):
    1. P contains PROBABILITIES for each augmentation type (shape: n_classes × n_aug_types)
    2. wp = W * P (multiply probabilities by learned scalars)
    3. pp = wp @ op (sum weighted probabilities over augmentation dimension)
    4. WP_nom = normalize(pp) (normalize aggregated probabilities to sum to 1)
    5. p = (1-ω) * p0 + ω * WP_nom (blend with original probabilities using omega)
    6. Preserve argmax: reduce ω if argmax(p) != argmax(p0)
    """
    def __init__(self, n_classes, n_augms, random_init=False, seed=None):
        super(V_ATTA, self).__init__()
        self.n_classes = n_classes
        self.n_augms = n_augms  # Number of augmentation types (after grouping)
        
        if random_init:
            if seed is not None:
                torch.manual_seed(seed)
            self.W = torch.nn.Parameter(torch.rand((1, n_augms)))
        else:
            # Uniform initialization (matching original: (1/n_classes) * ones)
            self.W = torch.nn.Parameter((1.0 / n_classes) * torch.ones((1, n_augms)))
        
        self.norm = torch.nn.Softmax(dim=0)  # Softmax over classes dimension
        self.omega = torch.nn.Parameter(torch.ones(1))
        self.register_buffer('op', torch.ones([n_augms, 1]))  # Ones vector - registered as buffer to move with model to GPU

    def forward(self, p0, P):
        """
        V_ATTA forward pass - working with probabilities.
        
        Args:
            p0: Original probability (n_classes, 1) - probabilities
            P: Augmentation PROBABILITIES (n_classes, n_augms) - probabilities, not logits!
        
        Returns:
            Aggregated predictions (1, n_classes) - swapped axes, probabilities
        """
        omega_ = torch.clamp(self.omega, min=0, max=1)
        p0_c = torch.argmax(p0, dim=0)  # Shape: (1,) - class index
        
        for i in range(int(1001)):
            aug_W = self.W
            # Elementwise multiplication: wp = W * P (multiply probabilities by learned scalars)
            wp = torch.mul(aug_W, P)  # Shape: (n_classes, n_augms) - weighted probabilities
            # Matrix multiply with ones: pp = wp @ op (sum weighted probabilities over augmentation dimension)
            pp = torch.matmul(wp, self.op)  # Shape: (n_classes, 1) - aggregated probabilities
            # Normalize over classes: WP_nom = normalize(pp) (normalize to sum to 1)
            WP_nom = pp / (pp.sum() + 1e-12)  # Shape: (n_classes, 1) - normalized probabilities
            
            # Blend with original probabilities: p = (1-omega) * p0 + omega * WP_nom
            p = (1 - omega_) * p0 + omega_ * WP_nom
            p_c = torch.argmax(p, dim=0)  # Shape: (1,) - class index
        
            # Compare argmax values (handle tensor comparison correctly)
            if p_c.item() == p0_c.item():
                break
            omega_ = omega_ - 0.01 
            if omega_ < 0.001: 
                omega_ = 0
                # When omega_ = 0, p = p0 exactly, so argmax must match
                # Recompute p with omega_ = 0 to ensure exact match
                p = (1 - omega_) * p0 + omega_ * WP_nom  # This equals p0 when omega_ = 0
                break
        
        # Return with swapped axes: (1, n_classes)
        return torch.swapaxes(p, axis0=1, axis1=0)

# AugTTA model class - V_ATTA without grouping and without omega blending
class AugTTA(torch.nn.Module):
    """
    AugTTA: One weight per augmentation (not grouped) + non-negative constraint.
    
    This is V_ATTA but:
    - Without grouping (works on individual augmentations, not grouped types)
    - Without omega blending (no mixing with p0, just weighted aggregation)
    - With non-negative constraint on weights (W >= 0)
    
    Learns:
    - W ∈ R^(1×M): one scalar weight per augmentation (M = total augmentations, not types)
    
    Forward pass (working with probabilities):
    1. probs contains PROBABILITIES for each individual augmentation (N, M, C)
    2. For each sample: multiply probabilities by learned scalars (W * P)
    3. Sum weighted probabilities over augmentation dimension
    4. Normalize aggregated probabilities to sum to 1
    5. Return probabilities directly (no omega blending)
    """
    def __init__(self, num_aug, num_classes):
        super().__init__()
        self.num_aug = num_aug  # Number of individual augmentations (not grouped)
        self.num_classes = num_classes
        
        # Initialize weights uniformly (matching V_ATTA: (1/n_classes) * ones)
        self.W = torch.nn.Parameter((1.0 / num_classes) * torch.ones((1, num_aug)))
        self.norm = torch.nn.Softmax(dim=0)  # Softmax over classes dimension
        self.register_buffer('op', torch.ones([num_aug, 1]))  # Ones vector - registered as buffer to move with model to GPU

    def forward(self, probs):
        """
        AugTTA aggregation: multiply probabilities by learned scalars, sum, normalize.
        
        Same structure as V_ATTA but:
        - Works on individual augmentations (not grouped)
        - No omega blending (returns WP_nom directly)
        - Non-negative weights enforced
        
        Args:
            probs: (N, M, C) - PROBABILITIES for each augmentation
                   N = batch size, M = num augmentations, C = num classes
        
        Returns:
            Aggregated probabilities (N, C)
        """
        # Process each sample (matching V_ATTA structure)
        aggregated_probs = []
        for i in range(probs.shape[0]):
            P = probs[i].transpose(0, 1)  # (C, M) - transpose to match V_ATTA format, these are PROBABILITIES
            
            # Enforce non-negativity (key difference from V_ATTA)
            aug_W = torch.clamp(self.W, min=0.0)  # (1, M)
            
            # Elementwise multiplication: wp = W * P (multiply probabilities by learned scalars)
            wp = torch.mul(aug_W, P)  # Shape: (C, M) - weighted probabilities
            # Matrix multiply with ones: pp = wp @ op (sum weighted probabilities over augmentation dimension)
            pp = torch.matmul(wp, self.op)  # Shape: (C, 1) - aggregated probabilities
            # Normalize over classes: p = normalize(pp) (normalize to sum to 1)
            p = pp / (pp.sum() + 1e-12)  # Shape: (C, 1) - normalized probabilities
            
            # No omega blending - return WP_nom directly (difference from V_ATTA)
            aggregated_probs.append(p.squeeze(1))  # (C,)
        
        return torch.stack(aggregated_probs, dim=0)  # (N, C)
    
    @torch.no_grad()
    def project_nonnegative(self):
        """Enforce W ≥ 0."""
        self.W.data.clamp_(min=0.0)

# DUAL: Exactly like V_ATTA but with individual augmentation weights and allows argmax to change during inference
class DUAL(torch.nn.Module):
    """
    The omega-blending mechanism is derived from V_ATTA in
    https://github.com/pedrormconde/MV-ATTA (Conde et al.); the confidence gate
    (tau = 0.10) is our contribution. See NOTICE.

    DUAL: Identical to V_ATTA but without grouping and with modified inference behavior.
    
    Same as V_ATTA:
    - Uses omega blending (mixes original with TTA prediction)
    - Enforces argmax preservation during training
    - Learns global omega parameter
    
    Differences from V_ATTA:
    - V_ATTA: Groups augmentations by type, one weight per group
    - DUAL: No grouping, one weight per individual augmentation
    - DUAL: During inference/test time, allows argmax to change if weighted probability 
            is significantly better (max probability difference > 0.10) than original,
            but only if combining them actually changes the argmax.
    
    Learns:
    - W ∈ R^(1×M): one scalar weight per individual augmentation (M = total augmentations)
    - ω: global mixing weight between original and TTA prediction
    
    Works with probabilities instead of logits.
    """
    def __init__(self, n_classes, n_augms, random_init=False, seed=None):
        super(DUAL, self).__init__()
        self.n_classes = n_classes
        self.n_augms = n_augms  # Number of individual augmentations (not grouped)
        
        if random_init:
            if seed is not None:
                torch.manual_seed(seed)
            self.W = torch.nn.Parameter(torch.rand((1, n_augms)))
        else:
            # Uniform initialization (matching V_ATTA: (1/n_classes) * ones)
            self.W = torch.nn.Parameter((1.0 / n_classes) * torch.ones((1, n_augms)))
        
        self.norm = torch.nn.Softmax(dim=0)  # Softmax over classes dimension
        self.omega = torch.nn.Parameter(torch.ones(1))
        self.register_buffer('op', torch.ones([n_augms, 1]))  # Ones vector - registered as buffer to move with model to GPU

    def forward(self, p0, P):
        """
        DUAL forward pass - identical to V_ATTA but with modified inference behavior.
        
        During training: Enforces argmax preservation (like V_ATTA)
        During inference: Allows argmax to change if weighted probability is significantly 
                         better (max probability difference > 0.10) than original,
                         but only if combining them actually changes the argmax.
        
        Args:
            p0: Original probability (n_classes, 1) - probabilities
            P: Individual augmentation PROBABILITIES (n_classes, n_augms) - probabilities, not logits!
               Unlike V_ATTA, these are NOT grouped - each column is one augmentation
        
        Returns:
            Aggregated predictions (1, n_classes) - swapped axes, probabilities
        """
        omega_ = torch.clamp(self.omega, min=0, max=1)
        p0_c = torch.argmax(p0, dim=0)  # Shape: (1,) - class index
        p0_max_prob = torch.max(p0, dim=0)[0]  # Maximum probability of original prediction
        
        # Compute weighted averaged augmented predictions (WP_nom)
        aug_W = torch.clamp(self.W, min=0.0)  # Enforce non-negativity
        # Elementwise multiplication: wp = W * P (multiply probabilities by learned scalars)
        wp = torch.mul(aug_W, P)  # Shape: (n_classes, n_augms) - weighted probabilities
        # Matrix multiply with ones: pp = wp @ op (sum weighted probabilities over augmentation dimension)
        pp = torch.matmul(wp, self.op)  # Shape: (n_classes, 1) - aggregated probabilities
        # Normalize over classes: WP_nom = normalize(pp) (normalize to sum to 1)
        WP_nom = pp / (pp.sum() + 1e-12)  # Shape: (n_classes, 1) - normalized probabilities
        WP_nom_c = torch.argmax(WP_nom, dim=0)  # Argmax of weighted averaged predictions
        WP_nom_max_prob = torch.max(WP_nom, dim=0)[0]  # Maximum probability of weighted averaged predictions
        
        # Blend with original probabilities: p = (1-omega) * p0 + omega * WP_nom
        p = (1 - omega_) * p0 + omega_ * WP_nom
        p_c = torch.argmax(p, dim=0)  # Shape: (1,) - class index
        
        # Check if we're in training or inference mode
        if self.training:
            # During training: enforce argmax preservation (like V_ATTA)
            for i in range(int(1001)):
                if p_c.item() == p0_c.item():
                    break
                omega_ = omega_ - 0.01 
                if omega_ < 0.001: 
                    omega_ = 0
                    # When omega_ = 0, p = p0 exactly, so argmax must match
                    p = (1 - omega_) * p0 + omega_ * WP_nom  # This equals p0 when omega_ = 0
                    break
                # Recompute p with reduced omega
                p = (1 - omega_) * p0 + omega_ * WP_nom
                p_c = torch.argmax(p, dim=0)
        else:
            # During inference/test: allow argmax to change if weighted averaged predictions are significantly better
            # Only check threshold if argmax actually changed when blending
            if p_c.item() != p0_c.item():
                # Argmax changed when blending - check if weighted averaged predictions (WP_nom) are significantly more confident
                # Allow change if WP_nom max prob > original max prob + 0.10
                prob_diff = WP_nom_max_prob - p0_max_prob
                
                if prob_diff.item() > 0.10:
                    # Significant improvement in weighted averaged predictions - allow the change (keep p as is)
                    pass
                else:
                    # Not significant enough - enforce argmax preservation
                    for i in range(int(1001)):
                        if p_c.item() == p0_c.item():
                            break
                        omega_ = omega_ - 0.01 
                        if omega_ < 0.001: 
                            omega_ = 0
                            p = (1 - omega_) * p0 + omega_ * WP_nom
                            break
                        # Recompute p with reduced omega
                        p = (1 - omega_) * p0 + omega_ * WP_nom
                        p_c = torch.argmax(p, dim=0)
            # If argmax didn't change, no action needed - keep p as is
        
        # Return with swapped axes: (1, n_classes)
        return torch.swapaxes(p, axis0=1, axis1=0)

    @torch.no_grad()
    def project_nonnegative(self):
        """Enforce W >= 0."""
        self.W.data.clamp_(min=0.0)




# Utility functions
def to_format(in_v):
    if not torch.is_tensor(in_v):
        in_v = torch.tensor(in_v)
    in_v = in_v.type(torch.float32)
    return in_v

def to_format_dict(data):
    samples = len(data['labels'])
    data['labels'] = np.resize(data['labels'], (samples, 1))
    data['labels'] = to_format(data['labels'])
    data['p'] = to_format(data['p'])
    data['p0'] = to_format(data['p0'])
    return data

def shuffle_dataset(data):
    train_samples = data['labels'].shape[0]
    idx = torch.randperm(train_samples)
    data['labels'] = data['labels'][idx].clone()
    data['p0'] = data['p0'][idx].clone()
    data['p'] = data['p'][idx].clone()
    return data

def brier_score(pred_in, gt_in):
    """
    Binary Brier Score: (p - y)^2
    Uses probability of positive class (class 1).
    
    Brier = (1/N) * sum((p_i - y_i)^2)
    where p_i is probability of positive class, y_i is label (0 or 1)
    """
    if torch.is_tensor(pred_in):
        pred_in = pred_in.detach().numpy()
    
    if torch.is_tensor(gt_in):
        gt_in = gt_in.detach().numpy().astype(np.float32)
    else:
        gt_in = gt_in.astype(np.float32)
    
    # Extract probability of positive class (class 1)
    if len(pred_in.shape) > 1 and pred_in.shape[1] == 2:
        p_1 = pred_in[:, 1]  # Probability of positive class
    else:
        # If single value, assume it's probability of positive class
        p_1 = pred_in.flatten()
    
    # y is the true label (0 or 1)
    y = gt_in.flatten()
    
    # Brier score: mean((p - y)^2)
    brier_scores = (p_1 - y) ** 2
    
    return np.mean(brier_scores)


def ece(pred_in, gt_in, List_bins=[15]):
    """
    Binary Expected Calibration Error (ECE)
    Uses probability of positive class (class 1).
    
    ECE = sum_m (|B_m|/N) * |acc(B_m) - conf(B_m)|
    where:
    - conf(B_m) = mean predicted probability in bin m
    - acc(B_m) = fraction of positives (y==1) in bin m
    """
    if torch.is_tensor(pred_in):
        pred_in = pred_in.detach().numpy()
    
    if torch.is_tensor(gt_in):
        gt_in = gt_in.detach().numpy().astype(np.float32)
    else:
        gt_in = gt_in.astype(np.float32)
    
    # Extract probability of positive class (class 1)
    if len(pred_in.shape) > 1 and pred_in.shape[1] == 2:
        probs = pred_in[:, 1]  # Probability of positive class
    else:
        # If single value, assume it's probability of positive class
        probs = pred_in.flatten()
    
    # y is the true label (0 or 1)
    labels = gt_in.flatten()
    
    List_ECE = []
    for num_bins in List_bins:
        # Create bins from 0 to 1
        bins = np.linspace(0.0, 1.0, num_bins + 1)
        bin_ids = np.digitize(probs, bins) - 1  # bin_ids in [0, num_bins-1]
        
        ece = 0.0
        N = len(probs)
        
        for b in range(num_bins):
            mask = bin_ids == b
            if np.sum(mask) == 0:
                continue
            
            bin_probs = probs[mask]
            bin_labels = labels[mask]
            
            # Accuracy = fraction of positives in this bin
            acc = np.mean(bin_labels)
            
            # Confidence = mean predicted probability in this bin
            conf = np.mean(bin_probs)
            
            # Weighted by bin size
            ece += (len(bin_probs) / N) * abs(acc - conf)
        
        List_ECE.append(ece)
    
    return sum(List_ECE) / len(List_ECE)

def neg_ll(pred_in, gt_in):
    """
    Binary Negative Log Likelihood (NLL)
    Uses probability of positive class (class 1).
    
    NLL = -(1/N) * sum[y_i*log(p_i) + (1-y_i)*log(1-p_i)]
    where p_i is probability of positive class, y_i is label (0 or 1)
    """
    gt_in = np.squeeze(gt_in)
    
    if not torch.is_tensor(pred_in):
        pred_in = torch.from_numpy(pred_in)
    
    if not torch.is_tensor(gt_in):
        gt_in = torch.from_numpy(gt_in)
    
    gt_in = gt_in.type(torch.float32)
    pred_in = pred_in.type(torch.float32)
    
    # Extract probability of positive class (class 1)
    if len(pred_in.shape) > 1 and pred_in.shape[1] == 2:
        p_1 = pred_in[:, 1]  # Probability of positive class
    else:
        # If single value, assume it's probability of positive class
        p_1 = pred_in.flatten()
    
    # Clip probabilities to avoid log(0) - use 1e-7 for numerical safety
    eps = 1e-7
    p_1 = torch.clamp(p_1, eps, 1.0 - eps)
    
    # NLL = -[y*log(p_1) + (1-y)*log(1-p_1)]
    y = gt_in.flatten()
    nll = -y * torch.log(p_1) - (1.0 - y) * torch.log(1.0 - p_1)
    
    return nll.mean().item()

# ----------------------------------------------------------------------
# GPS (Greedy Policy Search) helpers
# ----------------------------------------------------------------------

def _probs1_to_two_class(p1):
    """Convert p(y=1) to [p0, p1] array."""
    p1 = np.clip(p1, 1e-8, 1.0 - 1e-8)
    p0 = 1.0 - p1
    return np.stack([p0, p1], axis=1)


def compute_nll(pred_probs, labels):
    """Compute negative log-likelihood."""
    pred_probs = np.asarray(pred_probs)
    labels = np.asarray(labels).astype(int)
    
    # Ensure pred_probs has shape (n_samples, n_classes)
    if len(pred_probs.shape) == 1:
        # If 1D, assume it's probabilities for class 1, convert to 2D
        pred_probs = _probs1_to_two_class(pred_probs)
    elif len(pred_probs.shape) == 2:
        # Check if we need to transpose (n_classes, n_samples) -> (n_samples, n_classes)
        n_samples = len(labels)
        if pred_probs.shape[0] != n_samples and pred_probs.shape[1] == n_samples:
            pred_probs = pred_probs.T
    
    pred_probs = np.clip(pred_probs, 1e-8, 1.0 - 1e-8)
    
    # Ensure labels are in valid range
    n_samples = len(labels)
    n_classes = pred_probs.shape[1]
    
    # Validate shapes match
    if pred_probs.shape[0] != n_samples:
        raise ValueError(f"Shape mismatch: pred_probs has {pred_probs.shape[0]} samples but labels has {n_samples}")
    
    # Ensure labels are valid class indices
    if np.any(labels < 0) or np.any(labels >= n_classes):
        # Clip invalid labels
        labels = np.clip(labels, 0, n_classes - 1)
    
    # Compute NLL: -mean(log(p(y_true | x)))
    # Index: pred_probs[i, labels[i]] for each sample i
    row_indices = np.arange(n_samples)
    selected_probs = pred_probs[row_indices, labels]
    nll = -np.mean(np.log(selected_probs))
    return nll

def select_greedily_on_ens(val_preds, val_labels, select_num=None, select_by='nll'):
    """
    Derived from select_greedily_on_ens in
    https://github.com/alexlyzhov/gps-augment-uai-reupload (Lyzhov et al., UAI 2020),
    BSD 2-Clause, adapted to probabilities. See NOTICE.

    Greedily select augmentations for ensemble.
    
    Args:
        val_preds: Validation predictions, shape (n_augms, n_samples, n_classes) - PROBABILITIES!
        val_labels: Validation labels, shape (n_samples,)
        select_num: Number of augmentations to select (default: 3 for GPS)
        select_by: Metric to optimize ('nll' or 'auc')
    
    Returns:
        Selected augmentation indices
    """
    n_augms, n_samples, n_classes = val_preds.shape
    
    if select_num is None:
        select_num = min(3, n_augms)  # GPS: max 3 augmentations
    
    # Ensure probabilities are normalized (they should already be, but check)
    val_probs = []
    for i in range(n_augms):
        probs = val_preds[i, :, :]  # (n_samples, n_classes) - PROBABILITIES
        # Normalize to ensure they sum to 1
        probs = probs / (probs.sum(axis=1, keepdims=True) + 1e-12)
        val_probs.append(probs)
    val_probs = np.stack(val_probs, axis=0)  # (n_augms, n_samples, n_classes)
    
    group_indices = []
    group_preds = None
    
    for new_member_i in range(select_num):
        best_metric = None
        best_i = None
        best_ens_probs = None
        
        for new_i in range(n_augms):
            if new_i in group_indices:
                continue
            
            # Combine current ensemble with new member (simple average of probabilities)
            if group_preds is None:
                cur_ens_probs = val_probs[new_i, :, :]
            else:
                # Stack: (n_samples, n_classes, n_members)
                dstacked = np.dstack([group_preds, val_probs[new_i, :, :]])
                # Average probabilities over members
                cur_ens_probs = np.mean(dstacked, axis=2)
                # Normalize to ensure they sum to 1
                cur_ens_probs = cur_ens_probs / (cur_ens_probs.sum(axis=1, keepdims=True) + 1e-12)
            
            # Use probabilities directly for metric computation
            cur_ens_preds = cur_ens_probs
            
            # Compute metric (NLL without temperature scaling)
            if select_by == 'nll':
                cur_metric = compute_nll(cur_ens_preds, val_labels)
                # Lower is better for NLL
                if best_i is None or cur_metric < best_metric:
                    best_i = new_i
                    best_metric = cur_metric
                    best_ens_probs = cur_ens_probs
            elif select_by == 'auc':
                try:
                    cur_metric = roc_auc_score(val_labels, cur_ens_preds[:, 1])
                    # Higher is better for AUC
                    if best_i is None or cur_metric > best_metric:
                        best_i = new_i
                        best_metric = cur_metric
                        best_ens_probs = cur_ens_probs
                except ValueError:
                    continue
        
        if best_i is not None:
            group_indices.append(best_i)
            # Store probabilities for next iteration (simple averaging)
            group_preds = cur_ens_probs
            print(f"  GPS step {new_member_i+1}/{select_num}: Selected augmentation {best_i} (NLL: {best_metric:.4f})")
    
    return np.array(group_indices)

def apply_gps_policy(test_preds, selected_indices):
    """
    Apply GPS policy to test predictions.
    
    Args:
        test_preds: Test predictions, shape (n_samples, n_classes, n_augms) - PROBABILITIES!
        selected_indices: Indices of selected augmentations
    
    Returns:
        Ensemble predictions, shape (n_samples, n_classes) - probabilities
    """
    # Select only chosen augmentations
    selected_preds = test_preds[:, :, selected_indices]  # (n_samples, n_classes, n_selected) - PROBABILITIES!
    
    # Normalize probabilities to ensure they sum to 1
    eps = 1e-12
    for i in range(selected_preds.shape[2]):
        probs = selected_preds[:, :, i]  # (n_samples, n_classes) - PROBABILITIES
        selected_preds[:, :, i] = probs / (probs.sum(axis=1, keepdims=True) + eps)
    
    # Average probabilities over selected augmentations
    ens_preds = np.mean(selected_preds, axis=2)  # (n_samples, n_classes)
    
    # Normalize to ensure they sum to 1
    ens_preds = ens_preds / (ens_preds.sum(axis=1, keepdims=True) + eps)
    
    return ens_preds


# Training function for AugTTA
def train_tta_model(model, train_data, epochs=100, lr=0.01, batch_size=500, device='cpu', wandb_prefix=None, test_data=None, test_period=10, val_data=None, patience=None, early_stop_metric='ece'):
    """
    Train AugTTA model.
    
    Args:
        model: AugTTA model
        train_data: Dictionary with 'p' (n_samples, n_classes, n_augms) and 'labels'
        epochs: Maximum number of training epochs
        lr: Learning rate
        batch_size: Batch size
        device: torch device
        wandb_prefix: Prefix for wandb logging (e.g., 'AugTTA')
        test_data: Optional test data for evaluation during training
        test_period: How often to evaluate on test set
        val_data: Optional validation data for early stopping
        patience: Number of epochs to wait before early stopping (None to disable)
        early_stop_metric: Metric to monitor for early stopping ('ece', 'brier', 'nll')
    
    Returns:
        Trained model
    """
    model = model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    # For binary classification, BCELoss expects probabilities directly
    criterion = torch.nn.BCELoss()
    
    # Handle both V_ATTA format (probabilities) and AugTTA format (probabilities)
    if 'probs' in train_data:
        # AugTTA format: probabilities already provided (n_samples, n_augms, n_classes)
        probs_tensor = torch.FloatTensor(train_data['probs']).to(device)  # (n_samples, n_augms, n_classes)
        labels = train_data['labels']
    else:
        # V_ATTA format: probabilities in 'p' (n_samples, n_classes, n_augms)
        p = train_data['p']  # (n_samples, n_classes, n_augms)
        labels = train_data['labels']  # (n_samples,)
        
        # Reshape to (n_samples, n_augms, n_classes) for model input
        probs_tensor = torch.FloatTensor(np.swapaxes(p, 1, 2)).to(device)  # (n_samples, n_augms, n_classes)
    
    labels_tensor = torch.LongTensor(labels).to(device)
    
    # Prepare validation data for early stopping if provided
    val_probs_tensor = None
    val_labels_tensor = None
    if val_data is not None:
        if 'probs' in val_data:
            # AugTTA format
            val_probs_tensor = torch.FloatTensor(val_data['probs']).to(device)
            val_labels = val_data['labels']
        else:
            # V_ATTA format
            val_p = val_data['p']
            val_labels = val_data['labels']
            val_probs_tensor = torch.FloatTensor(np.swapaxes(val_p, 1, 2)).to(device)
        val_labels_tensor = torch.LongTensor(val_labels).to(device)
    
    n_samples = probs_tensor.shape[0]
    
    model.train()
    use_wandb = wandb_prefix is not None and wandb.run is not None
    
    # Early stopping variables
    use_early_stopping = val_data is not None and patience is not None
    best_metric = float('inf')  # Lower is better for ECE, Brier, NLL
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        
        for i in range(0, n_samples, batch_size):
            end_idx = min(i + batch_size, n_samples)
            batch_probs = probs_tensor[i:end_idx]  # (batch_size, n_augms, n_classes)
            batch_labels = labels_tensor[i:end_idx]  # (batch_size,)
            
            optimizer.zero_grad()
            agg_probs = model(batch_probs)  # (batch_size, n_classes) - probabilities
            
            # BCELoss expects the positive-class probability and float labels
            prob_class1 = agg_probs[:, 1]  # (batch_size,) - probability of positive class
            labels_float = batch_labels.float()
            loss_result = criterion(prob_class1, labels_float)
            
            if isinstance(loss_result, tuple):
                loss, loss_dict = loss_result
            else:
                loss = loss_result
            loss.backward()
            optimizer.step()
            
            # Enforce Θ ≥ 0 (projected gradient descent)
            model.project_nonnegative()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        avg_loss = epoch_loss / n_batches if n_batches > 0 else 0.0
        
        # Evaluate on validation set for early stopping
        val_metric = None
        if use_early_stopping:
            model.eval()
            with torch.no_grad():
                val_agg_probs = model(val_probs_tensor)  # (n_val, n_classes) - probabilities
                val_probs_np = val_agg_probs.cpu().numpy()
                val_probs_2d = _probs1_to_two_class(val_probs_np[:, 1])
                val_labels_np = val_labels_tensor.cpu().numpy()
                
                # Compute metric based on early_stop_metric
                if early_stop_metric == 'ece':
                    val_metric = ece(val_probs_2d, val_labels_np, List_bins=[15])
                elif early_stop_metric == 'brier':
                    val_metric = brier_score(val_probs_2d, val_labels_np)
                elif early_stop_metric == 'nll':
                    val_metric = neg_ll(torch.from_numpy(val_probs_2d), torch.from_numpy(val_labels_np)).item()
                else:
                    raise ValueError(f"Unknown early_stop_metric: {early_stop_metric}")
                
                # Check for improvement (lower is better)
                if val_metric < best_metric:
                    best_metric = val_metric
                    patience_counter = 0
                    # Save best model state
                    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1
            
            model.train()
        
        # Log to wandb every epoch
        if use_wandb:
            try:
                log_dict = {
                    'epoch': epoch
                }
                if wandb_prefix:
                    log_dict[f'{wandb_prefix}/train_loss'] = avg_loss
                    log_dict[f'{wandb_prefix}/epoch'] = epoch
                    if val_metric is not None:
                        log_dict[f'{wandb_prefix}/val_{early_stop_metric}'] = val_metric
                wandb.log(log_dict)
            except Exception as e:
                print(f"Warning: Wandb logging failed: {e}")
        
        # Evaluate on test set only at the final epoch
        if test_data is not None and epoch == epochs - 1:
            model.eval()
            test_pred, test_results = evaluate_tta_model(model, test_data, device=device)
            model.train()
            
            if use_wandb:
                try:
                    log_dict = {
                        'epoch': epoch
                    }
                    if wandb_prefix:
                        log_dict[f'{wandb_prefix}/test_brier'] = test_results[0]
                        log_dict[f'{wandb_prefix}/test_ece'] = test_results[1]
                        log_dict[f'{wandb_prefix}/test_auc'] = test_results[3]
                        log_dict[f'{wandb_prefix}/epoch'] = epoch
                    wandb.log(log_dict)
                except Exception as e:
                    print(f"Warning: Failed to log test metrics to wandb: {e}")
        
        # Print progress
        if (epoch + 1) % 50 == 0 or epoch == epochs - 1:
            if use_early_stopping and val_metric is not None:
                print(f"  Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Val {early_stop_metric.upper()}: {val_metric:.4f} (best: {best_metric:.4f}, patience: {patience_counter}/{patience})")
            else:
                print(f"  Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        
        # Early stopping
        if use_early_stopping and patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch+1} (patience={patience}, best {early_stop_metric.upper()}: {best_metric:.4f})")
            if best_model_state is not None:
                model.load_state_dict(best_model_state)
            break
    
    model.eval()
    return model

def evaluate_tta_model(model, test_data, device='cpu'):
    """
    Evaluate AugTTA model on test data.
    
    Args:
        model: Trained AugTTA model
        test_data: Dictionary with 'p' (n_samples, n_classes, n_augms) and 'labels'
        device: torch device
    
    Returns:
        predictions: (n_samples, n_classes) probabilities
        results: [brier, ece, nll, auc]
    """
    model.eval()
    
    # Handle both V_ATTA format (probabilities) and AugTTA format (probabilities)
    if 'probs' in test_data:
        # AugTTA format: probabilities already provided (n_samples, n_augms, n_classes)
        probs_tensor = torch.FloatTensor(test_data['probs']).to(device)  # (n_samples, n_augms, n_classes)
        labels = test_data['labels']
    else:
        # V_ATTA format: probabilities in 'p' (n_samples, n_classes, n_augms)
        p = test_data['p']  # (n_samples, n_classes, n_augms)
        labels = test_data['labels']  # (n_samples,)
        
        # Reshape to (n_samples, n_augms, n_classes) for model input
        probs_tensor = torch.FloatTensor(np.swapaxes(p, 1, 2)).to(device)  # (n_samples, n_augms, n_classes)
    
    labels_tensor = torch.LongTensor(labels).to(device)
    
    predictions = []
    with torch.no_grad():
        # AugTTA returns probabilities directly
        agg_output = model(probs_tensor)  # (n_samples, n_classes) probabilities
        
        # AugTTA returns probabilities directly
        probs = agg_output  # (n_samples, n_classes)
        
        predictions = probs.cpu().numpy()  # (n_samples, n_classes)
    
    predictions = np.array(predictions)  # (n_samples, n_classes)
    
    # Compute metrics
    brier = brier_score(predictions, labels)
    ece_val = ece(predictions, labels, List_bins=[15])
    nll_val = neg_ll(predictions, labels)
    
    try:
        auc_val = roc_auc_score(labels, predictions[:, 1])
    except:
        auc_val = 0.0
    
    results = np.array([brier, ece_val, nll_val, auc_val])
    return predictions, results

# Loss class
class nll_loss:
    def __init__(self, **argv):
        self.argv = argv
    
    def __call__(self, input, target):
        eps = 1e-8  # Prevent log(0)
        input = torch.clamp(input, eps, 1.0 - eps)
        return F.nll_loss(torch.log(input), target)

# Calibration class
class Calibration:
    """
    Training and evaluation loop for the learned aggregation models.

    Derived from the Calibration class in https://github.com/pedrormconde/MV-ATTA
    (Conde et al.), adapted to probability outputs and multi-seed evaluation.
    See NOTICE.
    """
    def __init__(self, model, checkpoints=None, use_wandb=False, aug_names=None):
        self.model = model
        self.checkpoint_dir = 'checkpoints'
        if not os.path.isdir(self.checkpoint_dir):
            os.makedirs(self.checkpoint_dir)
    
        if checkpoints is not None:
            resume_path = os.path.join(self.checkpoint_dir, checkpoints + '.pth')
            if os.path.isfile(resume_path):
                self._resume_checkpoint(resume_path)
                print(f"[INF] Loading checkpoints: {resume_path}")
        
        self.plot_dir = 'prediction'
        if not os.path.isdir(self.plot_dir):
            os.makedirs(self.plot_dir)
        
        self.logged_param = {}
        self.use_wandb = use_wandb
        self.aug_names = aug_names if aug_names else []
        
        # Store initial weights for visualization (normalized to sum to 1)
        if hasattr(self.model, 'W'):
            raw_weights = self.model.W.clone().detach().cpu().numpy()
            # Normalize weights to sum to 1 for visualization
            if len(raw_weights.shape) == 2:
                # Per-class weights (not used, but kept for compatibility)
                exp_weights = np.exp(raw_weights)
                self.initial_weights = exp_weights / np.sum(exp_weights, axis=1, keepdims=True)
            else:
                # V_ATTA/AugTTA: normalize shared weights
                weights_flat = raw_weights.flatten()
                exp_weights = np.exp(weights_flat)
                normalized = exp_weights / np.sum(exp_weights)
                self.initial_weights = normalized.reshape(raw_weights.shape)
    
    def Train(self, trainingset, testset, loss='nll_loss', epochs=100, lr=0.001, batch_size=1, test_period=10, plot=False):
        # Verify loss exists
        loss_dict = {'nll_loss': nll_loss}
        assert loss in loss_dict, f'Loss does not exist: {loss}'
        self.loss = loss_dict[loss]()
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=0.00001)
        self.batch_size = batch_size
        self.test_period = test_period
        
        # Log initial weights to wandb at the start of training
        if self.use_wandb and wandb.run is not None and hasattr(self, 'initial_weights'):
            self._log_weights(epoch=-1, is_initial=True)
        
        loss_array = []
        trainingset_torch = to_format_dict(trainingset.copy())
        testset_torch = to_format_dict(testset.copy())
        
        for epoch in range(epochs):
            trainingset_torch_random = shuffle_dataset(trainingset_torch)
            loss_val = self._train_epoch(epoch, trainingset_torch_random)
            loss_array.append(loss_val)
            
            if self.use_wandb and wandb.run is not None:
                # Only log train loss per epoch
                try:
                    prefix = getattr(self, 'wandb_prefix', '')
                    log_dict = {
                        'train_loss': loss_val,
                        'epoch': epoch
                    }
                    if prefix:
                        # Add prefixed version for method-specific tracking
                        log_dict[f'{prefix}/train_loss'] = loss_val
                        log_dict[f'{prefix}/epoch'] = epoch
                    wandb.log(log_dict)
                except Exception as e:
                    # If logging fails, disable wandb for future epochs
                    print(f"Warning: Wandb logging failed: {e}")
                    self.use_wandb = False
            
            # Test only at the final epoch
            if epoch == epochs - 1:
                print("="*80)
                prediction, results_array = self._test_epoch(epoch, testset_torch)
                print("="*80)
                
                # Log test metrics to wandb
                if self.use_wandb and wandb.run is not None:
                    try:
                        # results_array: [brier, ece, nll, auc]
                        prefix = getattr(self, 'wandb_prefix', '')
                        log_dict = {
                            'brier': results_array[0],
                            'ece': results_array[1],
                            'auc': results_array[3] if len(results_array) > 3 else 0.0,
                            'epoch': epoch
                        }
                        if prefix:
                            # Add prefixed version for method-specific tracking
                            log_dict[f'{prefix}/brier'] = results_array[0]
                            log_dict[f'{prefix}/ece'] = results_array[1]
                            log_dict[f'{prefix}/auc'] = results_array[3] if len(results_array) > 3 else 0.0
                            log_dict[f'{prefix}/epoch'] = epoch
                        wandb.log(log_dict)
                    except Exception as e:
                        print(f"Warning: Failed to log test metrics to wandb: {e}")
                
                self._save_checkpoint(epoch)
            
            # Log weights only at the end (not every 50 epochs to reduce overhead)
            if self.use_wandb and wandb.run is not None and epoch == epochs - 1:
                self._log_weights(epoch)
        
        return {'loss': loss_array, 'results_test': results_array, 'prediction': prediction}
    
    def _log_weights(self, epoch, is_initial=False):
        """Log weight visualizations to wandb."""
        if not hasattr(self.model, 'W'):
            return
        
        # Get raw weights
        raw_weights = self.model.W.clone().detach().cpu().numpy()
        
        # Normalize weights to sum to 1 (matching how they're used in forward pass)
        # Apply softmax along the augmentation dimension to normalize
        if len(raw_weights.shape) == 2:
                # Per-class weights normalization (not used, kept for compatibility)
            # Apply softmax along dim=1 (augmentation dimension)
            current_weights = np.exp(raw_weights) / np.sum(np.exp(raw_weights), axis=1, keepdims=True)
        else:
            # V_ATTA/AugTTA: shared weights
            # Flatten, apply softmax, reshape back
            weights_flat = raw_weights.flatten()
            exp_weights = np.exp(weights_flat)
            normalized = exp_weights / np.sum(exp_weights)
            current_weights = normalized.reshape(raw_weights.shape)
        
        # If logging initial weights, just show them without comparison
        if is_initial:
            # V_ATTA/AugTTA: show initial shared weights
            if True:  # Always use shared weights (V_ATTA/AugTTA)
                # V_ATTA: show initial shared weights
                n_augms = current_weights.shape[1] if len(current_weights.shape) > 1 else len(current_weights)
                weights_flat = current_weights.flatten() if len(current_weights.shape) > 1 else current_weights
                
                fig, ax = plt.subplots(1, 1, figsize=(12, 6))
                x = np.arange(n_augms)
                ax.bar(x, weights_flat, alpha=0.7, color='steelblue')
                ax.set_xlabel('Augmentation')
                ax.set_ylabel('Weight')
                ax.set_title('Initial Weights (V_ATTA)')
                ax.set_xticks(x)
                if self.aug_names and len(self.aug_names) == n_augms:
                    ax.set_xticklabels(self.aug_names, rotation=45, ha='right')
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            if self.use_wandb and wandb.run is not None:
                wandb.log({'initial_weights': wandb.Image(fig)})
            plt.close(fig)
            return
        
        # Create bar graph comparing initial vs final weights
        # V_ATTA/AugTTA: shared weights
        if True:  # Always use shared weights (V_ATTA/AugTTA)
            # V_ATTA: shared weights
            fig, axes = plt.subplots(1, 2, figsize=(20, 6))
            
            n_augms = current_weights.shape[1] if len(current_weights.shape) > 1 else len(current_weights)
            weights_flat = current_weights.flatten() if len(current_weights.shape) > 1 else current_weights
            initial_flat = self.initial_weights.flatten() if len(self.initial_weights.shape) > 1 else self.initial_weights
            
            x = np.arange(n_augms)
            width = 0.35
            
            axes[0].bar(x - width/2, initial_flat, width, label='Initial', alpha=0.7, color='steelblue')
            axes[0].bar(x + width/2, weights_flat, width, label='Final', alpha=0.7, color='coral')
            axes[0].set_xlabel('Augmentation Index')
            axes[0].set_ylabel('Weight')
            axes[0].set_title('Initial vs Final Weights (V_ATTA)')
            axes[0].set_xticks(x)
            if self.aug_names and len(self.aug_names) == n_augms:
                axes[0].set_xticklabels(self.aug_names, rotation=45, ha='right')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Final weights bar chart
            axes[1].bar(x, weights_flat, alpha=0.7, color='steelblue')
            axes[1].set_xlabel('Augmentation Index')
            axes[1].set_ylabel('Weight')
            axes[1].set_title('Final Weights (V_ATTA)')
            axes[1].set_xticks(x)
            if self.aug_names and len(self.aug_names) == n_augms:
                axes[1].set_xticklabels(self.aug_names, rotation=45, ha='right')
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if self.use_wandb and wandb.run is not None:
            wandb.log({f'final_weights_comparison': wandb.Image(fig)})
        
        plt.close(fig)
    
    def _train_epoch(self, epoch, dataset):
        self.model.train()
        pgt_data = dataset['labels']
        p0_data = dataset['p0']
        p_data = dataset['p']
        n_samples = pgt_data.shape[0]
        
        tbar = tqdm(range(0, n_samples, self.batch_size), ncols=80)
        prediction = []
        epoch_loss = []
        gt = []
        
        for i in range(0, n_samples, self.batch_size):
            self.optimizer.zero_grad()
            batch_idx_ = np.array(range(i, min(i+self.batch_size, n_samples)))
            batch_loss = 0
            
            for j in batch_idx_:
                pgt = pgt_data[j].type(torch.long)
                p = p_data[j]
                p0 = p0_data[j]
                
                pred = self.model(p0, p)
                loss_val = self.loss(pred, pgt)
                loss_val = loss_val / self.batch_size
                loss_val.backward()
                
                prediction.extend(pred)
                gt.extend(pgt)
                batch_loss += loss_val.detach().cpu().numpy().item()
            
            epoch_loss.append(batch_loss)
            self.optimizer.step()

            # Project weights to non-negative (for DUAL and AugTTA)
            if hasattr(self.model, 'project_nonnegative'):
                self.model.project_nonnegative()

            prediction_ = torch.stack(prediction)
            gt_ = torch.stack(gt)
            epoch_brier_score = brier_score(prediction_, gt_)

            tbar.set_description(f'Train ({epoch}) | Brier {epoch_brier_score:.4f} Loss {np.mean(epoch_loss):.4f}')
            tbar.update()

        return np.mean(epoch_loss)

    def _test_epoch(self, epoch, dataset):
        self.model.eval()
        pgt_data = dataset['labels']
        p0_data = dataset['p0']
        p_data = dataset['p']
        prediction = []
        n_samples = pgt_data.shape[0]
        
        # Verify argmax preservation for V_ATTA
        argmax_mismatches = 0
        
        tbar = tqdm(range(0, n_samples, 1), ncols=80)
        with torch.no_grad():
            for idx, (p0, p) in enumerate(zip(p0_data, p_data)):
                pred = self.model(p0, p)
                pred_np = pred.squeeze().detach().cpu().numpy()
                prediction.append(pred_np)
                
                # Verify argmax preservation for V_ATTA
                if isinstance(self.model, V_ATTA):
                    p0_argmax = np.argmax(p0.squeeze().cpu().numpy())
                    pred_argmax = np.argmax(pred_np)
                    if p0_argmax != pred_argmax:
                        argmax_mismatches += 1
                
                tbar.update()
        
        prediction = np.stack(prediction, axis=0)
        
        # Report argmax preservation status
        if isinstance(self.model, V_ATTA) and argmax_mismatches > 0:
            print(f"WARNING: {argmax_mismatches}/{n_samples} samples have argmax mismatch (argmax preservation failed)")
        elif isinstance(self.model, V_ATTA):
            print(f"✓ Argmax preservation verified: all {n_samples} samples preserve original argmax")
        
        # Compute metrics
        epoch_brier_score = brier_score(prediction, pgt_data)
        epoch_ece = ece(prediction, pgt_data, List_bins=[15])
        epoch_neg_ll = neg_ll(prediction, pgt_data)
        
        # Compute AUC
        # prediction shape: (n_samples, n_classes) - use probability of positive class
        if prediction.shape[1] == 2:
            # Binary classification: use probability of class 1
            pred_probs = prediction[:, 1]
        else:
            # If single class output, use it directly
            pred_probs = prediction.flatten() if len(prediction.shape) > 1 else prediction
        
        labels = pgt_data.flatten() if len(pgt_data.shape) > 1 else pgt_data
        
        try:
            epoch_auc = roc_auc_score(labels, pred_probs)
        except ValueError:
            # Handle case where only one class is present
            epoch_auc = 0.0
        
        results_array = np.array([epoch_brier_score, epoch_ece, epoch_neg_ll, epoch_auc])
        
        tbar.set_description(f'Results ({epoch}) | Brier: {epoch_brier_score:.4f}, ECE: {epoch_ece:.4f}, NLL: {epoch_neg_ll:.4f}, AUC: {epoch_auc:.4f}')
        tbar.update()
        
        return prediction, results_array
    
    def _save_checkpoint(self, epoch):
        filename = os.path.join(self.checkpoint_dir, 'checkpoint.pth')
        state = {
            'epoch': epoch,
            'state_dict': self.model.state_dict()
        }
        torch.save(state, filename)
    
    def _resume_checkpoint(self, resume_path):
        checkpoint = torch.load(resume_path)
        weights_to_load = checkpoint['state_dict']
        self.model.load_state_dict(weights_to_load)


def load_predictions_from_csvs(csv_dir, prefix='val_predictions', selected_augmentations=None, baseline_aug='original'):
    """
    Load predictions directly from CSV files.
    
    Args:
        csv_dir: Directory containing CSV files
        prefix: Prefix of CSV files (e.g., 'val_predictions' or 'test_predictions')
        selected_augmentations: List of (aug_type, levels) tuples, or None for all
        baseline_aug: Augmentation to use as baseline (e.g., 'original', 'shearing_level_3')
    
    Returns:
        predictions_dict: {image_id: {'original': prob, 'translation_level_1': prob, ...}}
        labels_dict: {image_id: label}
    """
    print(f"\nLoading predictions from CSV files in {csv_dir}...")
    print(f"  Prefix: {prefix}")
    print(f"  Baseline augmentation: {baseline_aug}")
    
    # Parse baseline_aug to extract type and level if needed
    baseline_aug_type = None
    baseline_aug_level = None
    if baseline_aug != 'original':
        if '_level_' in baseline_aug:
            parts = baseline_aug.split('_level_')
            if len(parts) == 2:
                baseline_aug_type = parts[0]
                try:
                    baseline_aug_level = int(parts[1])
                except ValueError:
                    print(f"  Warning: Could not parse baseline_aug level from '{baseline_aug}'")
    
    # Determine which CSV files to load
    if selected_augmentations is None:
        # Load all standard augmentations
        csv_files_to_load = []
        csv_files_to_load.append(os.path.join(csv_dir, f'{prefix}_original.csv'))
        for aug_type in ['translation', 'rotation', 'scaling', 'noise', 'pixelize']:
            for level in range(1, 4):
                csv_files_to_load.append(os.path.join(csv_dir, f'{prefix}_{aug_type}_level_{level}.csv'))
    else:
        # Load only selected augmentations
        csv_files_to_load = []
        
        # Track which augmentations are being loaded
        loaded_augs = set()
        
        # Always load "original" CSV for matching/filtering images (even if not used as baseline)
        csv_files_to_load.append(os.path.join(csv_dir, f'{prefix}_original.csv'))
        loaded_augs.add('original')
        
        # Load selected augmentations
        for aug_type, levels in selected_augmentations:
            for level in levels:
                aug_key = f'{aug_type}_level_{level}'
                csv_files_to_load.append(os.path.join(csv_dir, f'{prefix}_{aug_type}_level_{level}.csv'))
                loaded_augs.add(aug_key)
        
        # Ensure baseline augmentation CSV is loaded if it's not "original"
        if baseline_aug != 'original' and baseline_aug not in loaded_augs:
            if baseline_aug_type and baseline_aug_level:
                baseline_csv = os.path.join(csv_dir, f'{prefix}_{baseline_aug_type}_level_{baseline_aug_level}.csv')
                csv_files_to_load.append(baseline_csv)
                loaded_augs.add(baseline_aug)
                print(f"  Note: Adding baseline augmentation '{baseline_aug}' CSV to load list")
            else:
                print(f"  Warning: Could not determine CSV file for baseline augmentation '{baseline_aug}'")
    
    predictions_dict = {}
    labels_dict = {}
    
    # Load each CSV file
    for csv_file in csv_files_to_load:
        if not os.path.exists(csv_file):
            print(f"  Warning: {os.path.basename(csv_file)} not found, skipping")
            continue
        
        try:
            df = pd.read_csv(csv_file)
            
            # Determine augmentation key from filename
            filename = os.path.basename(csv_file)
            if 'original' in filename:
                aug_key = 'original'
            else:
                # Extract: <prefix>_translation_level_1.csv
                base_name = filename.replace(f'{prefix}_', '').replace('.csv', '')
                parts = base_name.split('_level_')
                if len(parts) == 2:
                    aug_type = parts[0]
                    level = int(parts[1])
                    aug_key = f'{aug_type}_level_{level}'
                else:
                    print(f"  Warning: Could not parse {filename}, skipping")
                    continue
            
            # Process each row
            for _, row in df.iterrows():
                image_id = row['image_id']
                probability = row['probability']
                label = row.get('label', None)
                
                if image_id not in predictions_dict:
                    predictions_dict[image_id] = {}
                
                predictions_dict[image_id][aug_key] = probability
                
                # Store label (only once per image)
                if image_id not in labels_dict and label is not None:
                    labels_dict[image_id] = label
                elif image_id in labels_dict and label is not None and labels_dict[image_id] is None:
                    labels_dict[image_id] = label
            
            print(f"  Loaded {len(df)} predictions from {os.path.basename(csv_file)}")
            
        except Exception as e:
            print(f"  Error loading {csv_file}: {e}")
            continue
    
    print(f"\n  Total images loaded: {len(predictions_dict)}")
    if predictions_dict:
        print(f"  Augmentations per image: {len(list(predictions_dict.values())[0])}")
    
    return predictions_dict, labels_dict

def load_predictions_from_multiple_models(base_csv_dir, prefix='val_predictions', selected_augmentations=None, baseline_aug='original', model_indices=[0, 1, 2]):
    """
    Load predictions from multiple model directories (for computing mean ± std across seeds).
    
    Args:
        base_csv_dir: Base directory containing model subdirectories (e.g., '/path/to/inference_csvs_model_')
        prefix: Prefix of CSV files (e.g., 'val_predictions' or 'test_predictions')
        selected_augmentations: List of (aug_type, levels) tuples, or None for all
        baseline_aug: Augmentation to use as baseline
        model_indices: List of model indices (e.g., [0, 1, 2] for model_0, model_1, model_2)
    
    Returns:
        List of (predictions_dict, labels_dict) tuples, one per model
    """
    all_predictions = []
    all_labels = []
    
    for model_idx in model_indices:
        csv_dir = f"{base_csv_dir}{model_idx}"
        print(f"\nLoading predictions from model {model_idx}: {csv_dir}")
        predictions_dict, labels_dict = load_predictions_from_csvs(
            csv_dir, prefix=prefix, 
            selected_augmentations=selected_augmentations,
            baseline_aug=baseline_aug
        )
        all_predictions.append(predictions_dict)
        all_labels.append(labels_dict)
    
    return all_predictions, all_labels

def compute_metrics_mean_std(metrics_list):
    """
    Compute mean ± std across multiple runs (seeds).
    
    Args:
        metrics_list: List of metric values (one per seed)
    
    Returns:
        mean, std tuple
    """
    if not metrics_list or all(m is None for m in metrics_list):
        return None, None
    # Filter out None values
    valid_metrics = [m for m in metrics_list if m is not None]
    if not valid_metrics:
        return None, None
    mean_val = np.mean(valid_metrics)
    std_val = np.std(valid_metrics)
    return mean_val, std_val


def baseline_ttest(metrics_dict, metric_name, baseline_name='Baseline', alpha=0.05, bonferroni_correction=True):
    """
    Perform t-tests comparing each method against Baseline.
    
    Args:
        metrics_dict: Dictionary mapping method names to lists of metric values (one per seed)
        metric_name: Name of the metric (for display purposes)
        baseline_name: Name of the baseline method (default: 'Baseline')
        alpha: Significance level (default: 0.05)
        bonferroni_correction: Whether to apply Bonferroni correction for multiple comparisons
    
    Returns:
        Dictionary mapping method names to (t-statistic, p-value, significant, better_than_baseline) tuples
        better_than_baseline: True if method is better than baseline (higher for AUC/Accuracy, lower for Brier/ECE/NLL)
    """
    # Filter out methods with None or empty metric lists
    valid_methods = {k: v for k, v in metrics_dict.items() 
                    if v is not None and len(v) > 0 and not all(m is None for m in v)}
    
    if baseline_name not in valid_methods:
        return {}
    
    # Filter out None values from each method's metrics
    cleaned_metrics = {}
    for method, values in valid_methods.items():
        cleaned = [v for v in values if v is not None]
        if len(cleaned) >= 2:  # Need at least 2 samples for t-test
            cleaned_metrics[method] = cleaned
    
    if baseline_name not in cleaned_metrics:
        return {}
    
    baseline_values = cleaned_metrics[baseline_name]
    results = {}
    
    # Determine if higher or lower is better based on metric name
    higher_is_better = metric_name in ['AUC', 'Accuracy', 'Precision', 'Recall', 'Specificity']
    
    # Count comparisons for Bonferroni correction
    other_methods = [m for m in cleaned_metrics.keys() if m != baseline_name]
    n_comparisons = len(other_methods)
    corrected_alpha = alpha / n_comparisons if bonferroni_correction and n_comparisons > 0 else alpha
    
    for method in other_methods:
        method_values = cleaned_metrics[method]
        
        # Perform paired t-test (since metrics come from same seeds)
        # Use paired t-test if same number of samples, otherwise independent
        if len(baseline_values) == len(method_values):
            t_stat, p_value = stats.ttest_rel(method_values, baseline_values)
        else:
            # Independent t-test if different number of samples
            t_stat, p_value = stats.ttest_ind(method_values, baseline_values)
        
        significant = p_value < corrected_alpha
        
        # Determine if method is better than baseline
        method_mean = np.mean(method_values)
        baseline_mean = np.mean(baseline_values)
        
        if higher_is_better:
            better_than_baseline = method_mean > baseline_mean
        else:
            better_than_baseline = method_mean < baseline_mean
        
        results[method] = (t_stat, p_value, significant, better_than_baseline)
    
    return results


def format_for_vatta(predictions_dict, labels_dict, selected_augmentations=None, baseline_aug='original'):
    """
    Format predictions for V_ATTA training.
    
    V_ATTA needs:
    - p0: Original probability (n_samples, n_classes, 1) - probabilities (for omega blending)
    - P: Augmentation PROBABILITIES grouped by type (n_samples, n_classes, n_aug_types) - PROBABILITIES!
    
    This function:
    1. Groups augmentations by type and averages probabilities within each group
    2. Keeps averaged probabilities as PROBABILITIES (V_ATTA multiplies probabilities by learned scalars)
    3. Keeps original as probability (for omega blending at the end)
    
    Args:
        predictions_dict: Dictionary mapping image_id to dict of augmentation predictions (probabilities)
        labels_dict: Dictionary mapping image_id to label
        selected_augmentations: List of (aug_type, levels) tuples, or None for all
        baseline_aug: Augmentation to use as baseline (p0). Default: 'original'
    """
    # First group augmentations by type and average probabilities
    grouped_preds = group_augmentations_by_type(predictions_dict, selected_augmentations)
    
    # Get augmentation types dynamically from selected_augmentations
    # If selected_augmentations is provided, extract types from it
    # Otherwise, use all standard types
    if selected_augmentations is not None:
        aug_types = [aug_type for aug_type, _ in selected_augmentations]
    else:
        # Default to standard augmentation types for ICH
        aug_types = ['translation', 'rotation', 'scaling', 'noise', 'pixelize']
    
    # Filter to only include images with baseline_aug + all augmentation types + valid labels
    valid_ids = []
    for image_id, preds in grouped_preds.items():
        if image_id in labels_dict:
            # Check that label is valid (not NaN, not None)
            label = labels_dict[image_id]
            if label is None or (isinstance(label, (float, np.floating)) and np.isnan(label)):
                continue
            
            # Check for baseline_aug (either 'original' or specific augmentation like 'shearing_level_3')
            has_baseline = False
            if baseline_aug == 'original':
                has_baseline = 'original' in preds
            else:
                # Check if baseline_aug exists in original predictions_dict
                has_baseline = (image_id in predictions_dict and baseline_aug in predictions_dict[image_id])
            
            if has_baseline and all(aug_type in preds for aug_type in aug_types):
                valid_ids.append(image_id)
    
    # Count actual levels used per type
    aug_type_to_levels = {}
    if selected_augmentations is not None:
        for aug_type, levels in selected_augmentations:
            aug_type_to_levels[aug_type] = levels
        else:
            for aug_type in aug_types:
                aug_type_to_levels[aug_type] = list(range(1, 4))
    
    levels_info = []
    for aug_type in aug_types:
        if aug_type in aug_type_to_levels:
            n_levels = len(aug_type_to_levels[aug_type])
            levels_info.append(f"{aug_type}({n_levels} levels)")
    
    # Filter out invalid labels before building arrays
    final_valid_ids = []
    for image_id in valid_ids:
        label = labels_dict[image_id]
        if label is None:
            continue
        if isinstance(label, (float, np.floating)) and np.isnan(label):
            continue
        try:
            int(label)  # Test conversion
            final_valid_ids.append(image_id)
        except (ValueError, TypeError):
            continue
    
    print(f"Found {len(final_valid_ids)} images with complete augmentations and valid labels")
    print(f"  - Augmentation types: {len(aug_types)} ({', '.join(aug_types)})")
    print(f"  - Levels per type: {', '.join(levels_info)}")
    print(f"  - Baseline augmentation (for p0): {baseline_aug}")
    
    n_samples = len(final_valid_ids)
    n_aug_types = len(aug_types)
    n_classes = 2  # Binary classification
    
    # p0: Original probability (n_samples, n_classes, 1) - probabilities (for omega blending)
    # P: Augmentation PROBABILITIES grouped by type (n_samples, n_classes, n_aug_types) - PROBABILITIES!
    p0 = np.zeros((n_samples, n_classes, 1))
    P = np.zeros((n_samples, n_classes, n_aug_types))
    labels = np.zeros(n_samples, dtype=np.int64)
    
    for i, image_id in enumerate(final_valid_ids):
        preds = grouped_preds[image_id]
        label = labels_dict[image_id]
        
        # Convert label to int (already validated above)
        label = int(label)
        
        # Baseline probability: [prob_no_ICH, prob_ICH] - keep as probability for omega blending
        # Use baseline_aug (e.g., 'noise_level_3' or 'original') as the non-augmented version
        if baseline_aug == 'original':
            prob_baseline = preds.get('original', 0.0)
        else:
            # baseline_aug is a specific augmentation (e.g., 'noise_level_3')
            # Get it from the original predictions_dict, not grouped_preds
            if image_id in predictions_dict and baseline_aug in predictions_dict[image_id]:
                prob_baseline = predictions_dict[image_id][baseline_aug]
            else:
                # Fallback to original if baseline_aug not found
                prob_baseline = preds.get('original', 0.0)
        
        p0[i, 0, 0] = 1.0 - prob_baseline  # No ICH
        p0[i, 1, 0] = prob_baseline  # ICH
        
        # Augmentation PROBABILITIES: each type has averaged probability vector - keep as PROBABILITIES!
        for j, aug_type in enumerate(aug_types):
            prob_vector = preds[aug_type]  # Shape: (2,) [prob_no_ICH, prob_ICH] - these are PROBABILITIES
            P[i, :, j] = prob_vector  # Store as PROBABILITIES, not logits!
        
        labels[i] = label
    
    return {
        'p0': p0,
        'p': P,  # PROBABILITIES, not logits!
        'labels': labels,
        'aug_order': aug_types  # Return augmentation types (not individual levels)
    }

def format_for_augtta(predictions_dict, labels_dict, selected_augmentations=None, baseline_aug='original'):
    """
    Format predictions for AugTTA training.
    
    AugTTA needs:
    - Individual augmentations (not grouped)
    - Probabilities (kept as probabilities, no conversion)
    - No omega blending (no p0 needed)
    
    Args:
        predictions_dict: Dictionary mapping image_id to dict of augmentation predictions (probabilities)
        labels_dict: Dictionary mapping image_id to label
        selected_augmentations: List of (aug_type, levels) tuples, or None for all
        baseline_aug: Baseline augmentation to include as first augmentation (e.g., 'original' or 'noise_level_3')
    """
    # Get augmentation types dynamically from selected_augmentations
    # If selected_augmentations is provided, extract types from it
    # Otherwise, use all standard types
    if selected_augmentations is not None:
        standard_aug_types = [aug_type for aug_type, _ in selected_augmentations]
    else:
        # Default to standard augmentation types for ICH
        standard_aug_types = ['translation', 'rotation', 'scaling', 'noise', 'pixelize']
    
    standard_levels = list(range(1, 4))  # ICH uses levels 1-3
    
    # Determine the full list of individual augmentation keys to look for
    # Include baseline_aug as the first augmentation for AugTTA
    all_individual_aug_keys = [baseline_aug]
    if selected_augmentations is None:
        for aug_type in standard_aug_types:
            for level in standard_levels:
                aug_key = f'{aug_type}_level_{level}'
                # Don't add baseline_aug twice if it's already in the list
                if aug_key != baseline_aug:
                    all_individual_aug_keys.append(aug_key)
    else:
        for aug_type, levels in selected_augmentations:
            for level in levels:
                aug_key = f'{aug_type}_level_{level}'
                # Don't add baseline_aug twice if it's already in the list
                if aug_key != baseline_aug:
                    all_individual_aug_keys.append(aug_key)
    
    # Filter to only include images with all required individual augmentations
    valid_ids = []
    required_individual_augs = set(all_individual_aug_keys)
    
    for image_id, preds in predictions_dict.items():
        if image_id in labels_dict:
            if all(aug_key in preds for aug_key in required_individual_augs):
                valid_ids.append(image_id)
    
    print(f"Found {len(valid_ids)} images with all required individual augmentations (including baseline: {baseline_aug}).")
    
    # Determine augmentation order (including baseline_aug as first for AugTTA)
    aug_order = [baseline_aug]
    if selected_augmentations is None:
        for aug_type in standard_aug_types:
            for level in standard_levels:
                aug_key = f'{aug_type}_level_{level}'
                # Don't add baseline_aug twice if it's already in the list
                if aug_key != baseline_aug:
                    aug_order.append(aug_key)
    else:
        for aug_type, levels in selected_augmentations:
            for level in levels:
                aug_key = f'{aug_type}_level_{level}'
                # Don't add baseline_aug twice if it's already in the list
                if aug_key != baseline_aug:
                    aug_order.append(aug_key)
    
    print(f"  Individual augmentations (for AugTTA): {len(aug_order)} augmentations (including baseline: {baseline_aug})")
    
    n_classes = 2
    n_augms = len(aug_order)
    
    # Filter out invalid labels before building arrays
    final_valid_ids = []
    for image_id in valid_ids:
        label = labels_dict[image_id]
        if label is None:
            continue
        if isinstance(label, (float, np.floating)) and np.isnan(label):
            continue
        try:
            int(label)  # Test conversion
            final_valid_ids.append(image_id)
        except (ValueError, TypeError):
            continue
    
    # Update n_samples to match final_valid_ids
    n_samples = len(final_valid_ids)
    
    # AugTTA expects probabilities: (N, M, C) where N=batch, M=augmentations, C=classes
    # Keep probabilities as probabilities
    probs_out = np.zeros((n_samples, n_augms, n_classes))
    labels_out = np.zeros(n_samples, dtype=np.int64)
    
    eps = 1e-8
    
    for i, image_id in enumerate(final_valid_ids):
        preds = predictions_dict[image_id]
        label = labels_dict[image_id]
        
        # Ensure label is valid (convert to int, handle NaN/None)
        if label is None:
            print(f"Warning: Skipping {image_id} - label is None")
            continue
        if isinstance(label, (float, np.floating)) and np.isnan(label):
            print(f"Warning: Skipping {image_id} - label is NaN")
            continue
        
        try:
            label = int(label)  # Ensure it's an integer
        except (ValueError, TypeError):
            print(f"Warning: Skipping {image_id} - cannot convert label to int: {label}")
            continue
        
        # Process each individual augmentation
        for j, aug_key in enumerate(aug_order):
            prob = preds[aug_key]
            # Keep as probability: [prob_no_ICH, prob_ICH]
            prob_clamped = np.clip(prob, eps, 1.0 - eps)
            prob_no_ich = 1.0 - prob_clamped
            probs_out[i, j, 0] = prob_no_ich
            probs_out[i, j, 1] = prob_clamped
        
        labels_out[i] = label
    
    return {
        'probs': probs_out,  # (N, M, C) - probabilities for AugTTA
        'labels': labels_out,
        'aug_order': aug_order  # Return individual augmentation names
    }

def format_for_dual(predictions_dict, labels_dict, selected_augmentations=None, baseline_aug='original'):
    """
    Format predictions for DUAL training.
    
    DUAL needs:
    - Individual augmentations (not grouped) - like AugTTA
    - But with omega blending (needs p0) - like V_ATTA
    - P contains PROBABILITIES for individual augmentations (n_samples, n_classes, n_augms)
    - p0 contains probabilities for baseline (n_samples, n_classes, 1)
    
    Args:
        predictions_dict: Dictionary mapping image_id to dict of augmentation predictions (probabilities)
        labels_dict: Dictionary mapping image_id to label
        selected_augmentations: List of (aug_type, levels) tuples, or None for all
        baseline_aug: Baseline augmentation to use for p0 (e.g., 'original' or 'shearing_level_3')
    """
    # Get augmentation types dynamically from selected_augmentations
    if selected_augmentations is not None:
        standard_aug_types = [aug_type for aug_type, _ in selected_augmentations]
    else:
        standard_aug_types = ['translation', 'rotation', 'scaling', 'noise', 'pixelize']
    
    standard_levels = list(range(1, 4))  # ICH uses levels 1-3
    
    # Determine the full list of individual augmentation keys to look for
    # Include baseline_aug in the required list
    all_individual_aug_keys = [baseline_aug]
    if selected_augmentations is None:
        for aug_type in standard_aug_types:
            for level in standard_levels:
                aug_key = f'{aug_type}_level_{level}'
                # Don't add baseline_aug twice if it's already in the list
                if aug_key != baseline_aug:
                    all_individual_aug_keys.append(aug_key)
    else:
        for aug_type, levels in selected_augmentations:
            for level in levels:
                aug_key = f'{aug_type}_level_{level}'
                # Don't add baseline_aug twice if it's already in the list
                if aug_key != baseline_aug:
                    all_individual_aug_keys.append(aug_key)
    
    # Filter to only include images with all required individual augmentations
    valid_ids = []
    required_individual_augs = set(all_individual_aug_keys)
    
    for image_id, preds in predictions_dict.items():
        if image_id in labels_dict:
            if all(aug_key in preds for aug_key in required_individual_augs):
                valid_ids.append(image_id)
    
    print(f"Found {len(valid_ids)} images with all required individual augmentations.")
    
    # Determine augmentation order (excluding baseline_aug, as it's used for p0)
    aug_order = []
    if selected_augmentations is None:
        for aug_type in standard_aug_types:
            for level in standard_levels:
                aug_key = f'{aug_type}_level_{level}'
                if aug_key != baseline_aug:  # Don't include baseline_aug in P
                    aug_order.append(aug_key)
    else:
        for aug_type, levels in selected_augmentations:
            for level in levels:
                aug_key = f'{aug_type}_level_{level}'
                if aug_key != baseline_aug:  # Don't include baseline_aug in P
                    aug_order.append(aug_key)
    
    print(f"  Individual augmentations (for DUAL): {len(aug_order)} augmentations")
    print(f"  Baseline augmentation (for p0): {baseline_aug}")
    
    n_classes = 2
    n_augms = len(aug_order)
    
    # Filter out invalid labels before building arrays
    final_valid_ids = []
    for image_id in valid_ids:
        label = labels_dict[image_id]
        if label is None:
            continue
        if isinstance(label, (float, np.floating)) and np.isnan(label):
            continue
        try:
            int(label)  # Test conversion
            final_valid_ids.append(image_id)
        except (ValueError, TypeError):
            continue
    
    n_samples = len(final_valid_ids)
    
    # p0: Original probability (n_samples, n_classes, 1) - probabilities (for omega blending)
    # P: Individual augmentation PROBABILITIES (n_samples, n_classes, n_augms) - PROBABILITIES!
    p0 = np.zeros((n_samples, n_classes, 1))
    P = np.zeros((n_samples, n_classes, n_augms))
    labels = np.zeros(n_samples, dtype=np.int64)
    
    eps = 1e-8
    
    for i, image_id in enumerate(final_valid_ids):
        preds = predictions_dict[image_id]
        label = labels_dict[image_id]
        
        # p0: Baseline probability (keep as probability for omega blending)
        if baseline_aug in preds:
            baseline_prob = preds[baseline_aug]
            p0[i, 0, 0] = 1.0 - baseline_prob  # prob_no_ich
            p0[i, 1, 0] = baseline_prob  # prob_ich
        else:
            raise ValueError(f"Baseline augmentation '{baseline_aug}' not found for {image_id}")
        
        # P: Individual augmentation probabilities (keep as probabilities)
        for j, aug_key in enumerate(aug_order):
            if aug_key in preds:
                prob = preds[aug_key]
                # Keep as probability: [prob_no_ICH, prob_ICH]
                prob_clamped = np.clip(prob, eps, 1.0 - eps)
                prob_no_ich = 1.0 - prob_clamped
                P[i, 0, j] = prob_no_ich
                P[i, 1, j] = prob_clamped
            else:
                raise ValueError(f"Augmentation '{aug_key}' not found for {image_id}")
        
        # Labels
        labels[i] = int(label)
    
    return {
        'p0': p0,  # (n_samples, n_classes, 1) - probabilities
        'p': P,    # (n_samples, n_classes, n_augms) - PROBABILITIES!
        'labels': labels
    }

# Keep format_for_tta for backward compatibility (maps to format_for_vatta)
def format_for_tta(predictions_dict, labels_dict, selected_augmentations=None, baseline_aug='original'):
    """Backward compatibility wrapper - calls format_for_vatta."""
    return format_for_vatta(predictions_dict, labels_dict, selected_augmentations, baseline_aug)

def format_for_gps_max(predictions_dict, labels_dict, selected_augmentations=None, baseline_aug='original'):
    """
    Format predictions for GPS and Max (individual augmentations, not grouped).
    Includes baseline_aug in candidates for GPS.
    
    Returns:
        Dictionary with:
        - 'p': (n_samples, n_classes, n_augms) - PROBABILITIES for individual augmentations (including baseline_aug)
        - 'labels': (n_samples,) - labels
        - 'aug_order': list of augmentation keys (including baseline_aug as first)
    """
    # Get augmentation types dynamically from selected_augmentations
    if selected_augmentations is not None:
        standard_aug_types = [aug_type for aug_type, _ in selected_augmentations]
    else:
        standard_aug_types = ['translation', 'rotation', 'scaling', 'noise', 'pixelize']
    
    standard_levels = list(range(1, 4))  # ICH uses levels 1-3
    
    # Determine the full list of individual augmentation keys to look for (including baseline_aug)
    all_individual_aug_keys = [baseline_aug]  # GPS includes baseline_aug
    if selected_augmentations is None:
        for aug_type in standard_aug_types:
            for level in standard_levels:
                aug_key = f'{aug_type}_level_{level}'
                # Don't add baseline_aug twice if it's already in the list
                if aug_key != baseline_aug:
                    all_individual_aug_keys.append(aug_key)
    else:
        for aug_type, levels in selected_augmentations:
            for level in levels:
                aug_key = f'{aug_type}_level_{level}'
                # Don't add baseline_aug twice if it's already in the list
                if aug_key != baseline_aug:
                    all_individual_aug_keys.append(aug_key)
    
    # Filter to only include images with all required individual augmentations
    valid_ids = []
    required_individual_augs = set(all_individual_aug_keys)
    
    for image_id, preds in predictions_dict.items():
        if image_id in labels_dict:
            if all(aug_key in preds for aug_key in required_individual_augs):
                valid_ids.append(image_id)
    
    print(f"Found {len(valid_ids)} images with all required individual augmentations (including baseline: {baseline_aug}).")
    
    # Determine augmentation order (including baseline_aug as first for GPS)
    aug_order = [baseline_aug]  # GPS includes baseline_aug as first candidate
    if selected_augmentations is None:
        for aug_type in standard_aug_types:
            for level in standard_levels:
                aug_key = f'{aug_type}_level_{level}'
                # Don't add baseline_aug twice if it's already in the list
                if aug_key != baseline_aug:
                    aug_order.append(aug_key)
    else:
        for aug_type, levels in selected_augmentations:
            for level in levels:
                aug_key = f'{aug_type}_level_{level}'
                # Don't add baseline_aug twice if it's already in the list
                if aug_key != baseline_aug:
                    aug_order.append(aug_key)
    
    print(f"  Individual augmentations (for GPS/Max): {len(aug_order)} augmentations (including baseline: {baseline_aug})")
    
    n_classes = 2
    n_augms = len(aug_order)
    
    # Filter out invalid labels before building arrays
    final_valid_ids = []
    for image_id in valid_ids:
        label = labels_dict[image_id]
        if label is None:
            continue
        if isinstance(label, (float, np.floating)) and np.isnan(label):
            continue
        try:
            int(label)  # Test conversion
            final_valid_ids.append(image_id)
        except (ValueError, TypeError):
            continue
    
    n_samples = len(final_valid_ids)
    
    # GPS expects probabilities: (N, C, M) where N=batch, C=classes, M=augmentations (including baseline_aug)
    probs_out = np.zeros((n_samples, n_classes, n_augms))
    labels_out = np.zeros(n_samples, dtype=np.int64)
    
    eps = 1e-8
    
    for i, image_id in enumerate(final_valid_ids):
        preds = predictions_dict[image_id]
        label = labels_dict[image_id]
        
        # Ensure label is valid
        if label is None:
            continue
        if isinstance(label, (float, np.floating)) and np.isnan(label):
            continue
        try:
            label = int(label)
        except (ValueError, TypeError):
            continue
        
        # Process each individual augmentation (including baseline_aug)
        for j, aug_key in enumerate(aug_order):
            prob = preds[aug_key]
            # Keep as probability: [prob_no_ICH, prob_ICH]
            prob_clamped = np.clip(prob, eps, 1.0 - eps)
            prob_no_ich = 1.0 - prob_clamped
            probs_out[i, 0, j] = prob_no_ich
            probs_out[i, 1, j] = prob_clamped
        
        labels_out[i] = label
    
    return {
        'p': probs_out,  # (N, C, M) - PROBABILITIES for GPS/Max (including baseline_aug)
        'labels': labels_out,
        'aug_order': aug_order  # Return individual augmentation names (including baseline_aug)
    }

def parse_augmentation_selection(aug_str):
    """Parse augmentation selection string.
    
    Format: "type1:level1,level2;type2:level1,level2;..."
    Example: "translation:1,2,3;rotation:1,2,3;noise:1,2,3"
    """
    if not aug_str:
        return None
    
    selected = []
    for aug_spec in aug_str.split(';'):
        if ':' not in aug_spec:
            continue
        aug_type, levels_str = aug_spec.split(':', 1)
        levels = [int(l.strip()) for l in levels_str.split(',')]
        selected.append((aug_type.strip(), levels))
    
    return selected

def sample_unique_scans(predictions_dict, labels_dict, fraction=0.5, random_state=42):
    """
    Sample a fraction of unique scans (image_ids) from predictions.
    
    Args:
        predictions_dict: Dictionary mapping image_id to dict of augmentation predictions
        labels_dict: Dictionary mapping image_id to label
        fraction: Fraction of unique scans to keep (default: 0.5 for half)
        random_state: Random seed for reproducibility
    
    Returns:
        Filtered predictions_dict and labels_dict containing only sampled scans
    """
    if fraction >= 1.0:
        return predictions_dict, labels_dict
    
    # Get all unique image IDs
    unique_image_ids = list(predictions_dict.keys())
    n_total = len(unique_image_ids)
    n_sample = int(n_total * fraction)
    
    if n_sample == 0:
        print(f"Warning: Fraction {fraction} results in 0 samples. Using all {n_total} scans.")
        return predictions_dict, labels_dict
    
    # Sample randomly
    np.random.seed(random_state)
    sampled_ids = set(np.random.choice(unique_image_ids, size=n_sample, replace=False))
    
    # Filter predictions and labels
    filtered_predictions = {img_id: preds for img_id, preds in predictions_dict.items() 
                          if img_id in sampled_ids}
    filtered_labels = {img_id: label for img_id, label in labels_dict.items() 
                      if img_id in sampled_ids}
    
    print(f"\nSampled {len(sampled_ids)} / {n_total} unique scans ({fraction*100:.1f}%)")
    print(f"  Before: {n_total} scans")
    print(f"  After: {len(sampled_ids)} scans")
    
    return filtered_predictions, filtered_labels

def main():
    parser = argparse.ArgumentParser(description='Train augmentation weights with AugTTA (V-ATTA)')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for trained weights, predictions and metrics')
    parser.add_argument('--model_type', type=str, choices=['V_ATTA'], default='V_ATTA',
                       help='Model type: V_ATTA/AugTTA (shared weights)')
    parser.add_argument('--augmentations', type=str, default=None,
                       help='Selected augmentations. Format: "type1:level1,level2;type2:level1,level2". '
                            'Example: "translation:1,2,3;rotation:1,2,3;noise:1,2,3". '
                            'If not specified, uses all standard augmentations (translation, rotation, scaling, shearing, levels 1-6)')
    parser.add_argument('--epochs', type=int, default=500,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=500,
                       help='Batch size')
    parser.add_argument('--test_period', type=int, default=10,
                       help='Deprecated: Test evaluation now only runs at the final epoch. This parameter is kept for compatibility but has no effect.')
    parser.add_argument('--random_init', action='store_true',
                       help='Initialize weights randomly instead of uniformly')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for weight initialization (only used if --random_init is set)')
    parser.add_argument('--use_wandb', action='store_true',
                       help='Use wandb for logging')
    parser.add_argument('--wandb_entity', type=str, default=os.environ.get('WANDB_ENTITY'),
                       help='Weights & Biases entity (team or user). Defaults to $WANDB_ENTITY, '
                            'or to your configured default entity when unset.')
    parser.add_argument('--wandb_project', type=str, default='augmentation-weights',
                       help='Wandb project name')
    parser.add_argument('--wandb_name', type=str, default=None,
                       help='Wandb run name')
    parser.add_argument('--val_csv_dir', type=str, required=True,
                       help='Base path of the validation prediction CSVs. With --use_multiple_seeds the '
                            'model index is appended, so "/data/inference_csvs_model_" reads '
                            'inference_csvs_model_0, _1, _2.')
    parser.add_argument('--test_csv_dir', type=str, required=True,
                       help='Base path of the test prediction CSVs, in the same layout as --val_csv_dir.')
    parser.add_argument('--use_multiple_seeds', action='store_true',
                       help='Load predictions from multiple model seeds (model_0, model_1, model_2) and compute mean ± std')
    parser.add_argument('--model_indices', type=str, default='0,1,2',
                       help='Comma-separated list of model indices for multi-seed evaluation (default: 0,1,2)')
    parser.add_argument('--val_csv_prefix', type=str, default='val_predictions',
                       help='Prefix for validation CSV files')
    parser.add_argument('--test_csv_prefix', type=str, default='test_predictions',
                       help='Prefix for test CSV files')
    parser.add_argument('--sample_fraction', type=float, default=1.0,
                       help='Fraction of unique scans to use for training (default: 1.0 = all scans, 0.5 = half)')
    parser.add_argument('--sample_seed', type=int, default=42,
                       help='Random seed for sampling scans (default: 42)')
    parser.add_argument('--methods', type=str, default='all',
                       help='Comma-separated list of methods to train. Options: V_ATTA, AugTTA, Max, DUAL, GPS. '
                            'Use "all" to train all methods (default: all). Example: "V_ATTA,AugTTA,DUAL,GPS". '
                            'Max uses max pooling over augmentations. GPS uses greedy policy search (max 3 augmentations).')
    parser.add_argument('--baseline_aug', type=str, default='original',
                       help='Augmentation to use as baseline. Default: "original". '
                            'Examples: "original", "shearing_level_3", "noise_level_2", etc.')
    
    args = parser.parse_args()
    
    # Set random seeds for reproducibility
    # This ensures AugTTA and other methods produce consistent results regardless of which methods are trained
    import random
    random_seed = 42
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)
        # Enable deterministic CUDA operations (may be slower but ensures reproducibility)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Parse methods selection
    valid_methods = {'V_ATTA', 'AugTTA', 'Max', 'DUAL', 'GPS'}
    if args.methods.lower() == 'all':
        methods_to_train = valid_methods.copy()
    else:
        methods_list = [m.strip() for m in args.methods.split(',')]
        methods_to_train = set()
        for m in methods_list:
            if m in valid_methods:
                methods_to_train.add(m)
            else:
                print(f"Warning: Unknown method '{m}', skipping. Valid methods: {', '.join(sorted(valid_methods))}")
        if not methods_to_train:
            print(f"Error: No valid methods selected. Using all methods.")
            methods_to_train = valid_methods.copy()
    
    print(f"\nMethods to train: {', '.join(sorted(methods_to_train))}")
    print(f"Baseline augmentation: {args.baseline_aug}")
    
    # Parse augmentation selection
    selected_augmentations = parse_augmentation_selection(args.augmentations)
    
    # Initialize wandb if requested (matching train.py exactly)
    if args.use_wandb:
        try:
            wandb.init(
                entity=args.wandb_entity,
                project=args.wandb_project,
                name=args.wandb_name or f"{args.model_type}_{args.epochs}epochs",
                config={
                    'model_type': args.model_type,
                    'epochs': args.epochs,
                    'lr': args.lr,
                    'batch_size': args.batch_size,
                    'selected_augmentations': str(selected_augmentations) if selected_augmentations else None,
                    'sample_fraction': args.sample_fraction,
                    'sample_seed': args.sample_seed,
                },
                settings=wandb.Settings(_disable_stats=True, _disable_meta=True)
            )
            print(f"✓ Wandb initialized successfully!")
            print(f"  Project: {args.wandb_project}")
            print(f"  Run name: {args.wandb_name or f'{args.model_type}_{args.epochs}epochs'}")
            print(f"  Mode: {os.environ.get('WANDB_MODE', 'online')} (run 'wandb sync' later to upload)")
        except Exception as e:
            # Catch the package metadata collection error and continue
            # The run is actually created (we can see it in the error log), so wandb is partially working
            if "'NoneType' object is not subscriptable" in str(e) or "publish_python_packages" in str(e):
                # Check if wandb.run exists despite the error
                if hasattr(wandb, 'run') and wandb.run is not None:
                    print(f"Warning: Wandb package metadata collection failed, but run was created.")
                    print(f"  Run ID: {wandb.run.id}")
                    print(f"  Continuing with training - wandb logging should work.")
                else:
                    print(f"Warning: Wandb package metadata collection failed.")
                    print(f"  Continuing without wandb logging...")
                    args.use_wandb = False
            else:
                print(f"Warning: Failed to initialize wandb: {e}")
                print("Continuing without wandb logging...")
                args.use_wandb = False
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Device for the small weight-optimisation tensors. The aggregation weights are a
    # handful of scalars, so CPU is fine; CUDA is used when available.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Identifier for the cached arrays and result files written to --output_dir.
    # Built with hashlib rather than hash(), whose string salt varies per process and
    # would give the same configuration a different id on every run. The input CSV
    # directories are part of the key so that two datasets written to one output
    # directory cannot pick up each other's cached arrays.
    hash_input = str(selected_augmentations) if selected_augmentations else 'all'
    hash_input += f"_sample{args.sample_fraction}_seed{args.sample_seed}"
    hash_input += f"_val{args.val_csv_dir}_test{args.test_csv_dir}"
    aug_hash = hashlib.md5(hash_input.encode()).hexdigest()[:16]
    
    # Initialize for multiple seeds support
    all_val_predictions = None
    all_val_labels = None
    
    if args.val_csv_dir:
        # Load directly from CSV files (single seed or multiple seeds)
        print("\n" + "="*80)
        print("STEP 1: Loading validation predictions from CSV files")
        print("="*80)
        if args.use_multiple_seeds:
            # Load from multiple model directories
            model_indices = [int(x.strip()) for x in args.model_indices.split(',')]
            print(f"Loading predictions from {len(model_indices)} model seeds: {model_indices}")
            all_val_predictions, all_val_labels = load_predictions_from_multiple_models(
                args.val_csv_dir,
                prefix=args.val_csv_prefix,
                selected_augmentations=selected_augmentations,
                baseline_aug=args.baseline_aug,
                model_indices=model_indices
            )
            # Use first model's predictions for training (all should have same labels)
            val_predictions = all_val_predictions[0]
            val_labels = all_val_labels[0]
            print(f"Using first model's predictions for training. Will compute mean ± std across {len(model_indices)} seeds for evaluation.")
        else:
            # Single seed loading
            val_predictions, val_labels = load_predictions_from_csvs(
                args.val_csv_dir, 
                prefix=args.val_csv_prefix,
                selected_augmentations=selected_augmentations,
                baseline_aug=args.baseline_aug
            )
        if not val_predictions:
            print("Error: Failed to load predictions from CSV files")
            return
    
    # Sample fraction of unique scans if requested
    if args.sample_fraction < 1.0:
        print("\n" + "="*80)
        print(f"Sampling {args.sample_fraction*100:.1f}% of unique scans")
        print("="*80)
        val_predictions, val_labels = sample_unique_scans(
            val_predictions, val_labels, 
            fraction=args.sample_fraction, 
            random_state=args.sample_seed
        )
    
    # Format for AugTTA/V-ATTA
    # Build augmentation order list for formatting
    aug_order_list = None
    if selected_augmentations:
        aug_order_list = ['original']
        for aug_type, levels in selected_augmentations:
            for level in levels:
                aug_order_list.append(f'{aug_type}_level_{level}')
    
    train_p0_file = os.path.join(args.output_dir, f'train_p0_{aug_hash}.npy')
    train_p_file = os.path.join(args.output_dir, f'train_p_{aug_hash}.npy')
    train_labels_file = os.path.join(args.output_dir, f'train_labels_{aug_hash}.npy')
    
    if os.path.exists(train_p0_file) and os.path.exists(train_p_file) and os.path.exists(train_labels_file):
        print("\n" + "="*80)
        print("STEP 2: Loading saved formatted training data")
        print("="*80)
        train_data = {
            'p0': np.load(train_p0_file),
            'p': np.load(train_p_file),
            'labels': np.load(train_labels_file)
        }
        # Try to load aug_order if it exists
        aug_order_file = os.path.join(args.output_dir, f'aug_order_{aug_hash}.pkl')
        if os.path.exists(aug_order_file):
            with open(aug_order_file, 'rb') as f:
                train_data['aug_order'] = pickle.load(f)
        print(f"Loaded training data:")
        print(f"  p0: {train_data['p0'].shape}")
        print(f"  p: {train_data['p'].shape}")
        print(f"  labels: {train_data['labels'].shape}")
    else:
        print("\n" + "="*80)
        print(f"STEP 2: Formatting data for {args.model_type}")
        print("="*80)
        train_data = format_for_tta(val_predictions, val_labels, selected_augmentations, baseline_aug=args.baseline_aug)
        
        print(f"\nTraining data shape:")
        print(f"  p0: {train_data['p0'].shape}")
        print(f"  p: {train_data['p'].shape}")
        print(f"  labels: {train_data['labels'].shape}")
        
        # Save formatted data
        np.save(train_p0_file, train_data['p0'])
        np.save(train_p_file, train_data['p'])
        np.save(train_labels_file, train_data['labels'])
        # Save augmentation order
        aug_order_file = os.path.join(args.output_dir, f'aug_order_{aug_hash}.pkl')
        with open(aug_order_file, 'wb') as f:
            pickle.dump(train_data['aug_order'], f)
        print(f"\nSaved training data to {args.output_dir}")
    
    # Train V_ATTA (AugTTA)
    print("\n" + "="*80)
    print(f"STEP 3: Training V_ATTA (AugTTA) model")
    print("="*80)
    n_classes = 2
    n_augms = train_data['p'].shape[2]
    
    if args.random_init:
        init_msg = "Random initialization"
        if args.seed is not None:
            init_msg += f" (seed={args.seed})"
        print(f"Weight initialization: {init_msg}")
    else:
        print("Weight initialization: Uniform (default)")
    
    aug_names = train_data.get('aug_order', [f'aug_{i}' for i in range(n_augms)])
    
    # Train V_ATTA
    vatta_model = None
    vatta_calib = None
    vatta_models_all_seeds = []  # Store models from all seeds for weight aggregation
    if 'V_ATTA' in methods_to_train:
        print("\n" + "="*80)
        print("Training V_ATTA model...")
        print("="*80)
        
        # If using multiple seeds, train a model for each seed
        if args.use_multiple_seeds and args.val_csv_dir and all_val_predictions is not None and len(all_val_predictions) > 1:
            model_indices = [int(x.strip()) for x in args.model_indices.split(',')]
            print(f"Training {len(model_indices)} V_ATTA models (one per seed) for weight statistics...")
            
            for seed_idx, seed_val_preds in enumerate(all_val_predictions):
                seed_val_labels = all_val_labels[seed_idx]
                print(f"\nTraining V_ATTA model {seed_idx+1}/{len(model_indices)} (seed {model_indices[seed_idx]})...")
                
                # Format training data for this seed
                seed_train_data = format_for_tta(seed_val_preds, seed_val_labels, selected_augmentations, baseline_aug=args.baseline_aug)
                seed_aug_names = seed_train_data.get('aug_order', [f'aug_{i}' for i in range(n_augms)])
                seed_n_augms = seed_train_data['p'].shape[2]
                
                # Train model for this seed
                seed_vatta_model = V_ATTA(n_classes, seed_n_augms, random_init=args.random_init, seed=args.seed)
                seed_vatta_calib = Calibration(seed_vatta_model, checkpoints=None, use_wandb=False, aug_names=seed_aug_names)
                
                # Use seed_train_data for evaluation during training (test data not loaded yet)
                seed_test_data_for_eval = seed_train_data
                
                seed_vatta_calib.Train(
                    seed_train_data, seed_test_data_for_eval,
                    loss='nll_loss',
                    epochs=args.epochs,
                    lr=args.lr,
                    batch_size=args.batch_size,
                    test_period=args.test_period,
                    plot=False
                )
                
                vatta_models_all_seeds.append(seed_vatta_model)
            
            # Use first model as the main model (for evaluation)
            vatta_model = vatta_models_all_seeds[0]
            vatta_calib = Calibration(vatta_model, checkpoints=None, use_wandb=args.use_wandb, aug_names=aug_names)
            if args.use_wandb:
                vatta_calib.wandb_prefix = 'V_ATTA'
        else:
            # Single model training (original behavior)
            vatta_model = V_ATTA(n_classes, n_augms, random_init=args.random_init, seed=args.seed)
            vatta_calib = Calibration(vatta_model, checkpoints=None, use_wandb=args.use_wandb, aug_names=aug_names)
            if args.use_wandb:
                vatta_calib.wandb_prefix = 'V_ATTA'  # Add prefix for wandb logging
    
    # Keep reference to main model for compatibility (for weight logging)
    calib = vatta_calib if vatta_calib is not None else None
    
    # Load test data for evaluation during training
    print("\n" + "="*80)
    print("STEP 3a: Loading test data for evaluation during training")
    print("="*80)
    
    test_predictions = None
    test_labels = None
    test_formatted = None
    
    if args.test_csv_dir:
        # Load directly from CSV files (single seed or multiple seeds)
        if args.use_multiple_seeds:
            # Load from multiple model directories
            model_indices = [int(x.strip()) for x in args.model_indices.split(',')]
            print(f"Loading test predictions from {len(model_indices)} model seeds: {model_indices}")
            all_test_predictions, all_test_labels = load_predictions_from_multiple_models(
                args.test_csv_dir,
                prefix=args.test_csv_prefix,
                selected_augmentations=selected_augmentations,
                baseline_aug=args.baseline_aug,
                model_indices=model_indices
            )
            # Use first model's predictions for training evaluation (all should have same labels)
            test_predictions = all_test_predictions[0]
            test_labels = all_test_labels[0]
            print(f"Using first model's test predictions for training evaluation. Will compute mean ± std across {len(model_indices)} seeds for final evaluation.")
        else:
            # Single seed loading
            test_predictions, test_labels = load_predictions_from_csvs(
                args.test_csv_dir,
                prefix=args.test_csv_prefix,
                selected_augmentations=selected_augmentations,
                baseline_aug=args.baseline_aug
            )
        if not test_predictions:
            print("Warning: Failed to load test predictions from CSV files. Using validation data for evaluation.")
            test_data_for_eval = train_data
        else:
            print(f"Loaded {len(test_predictions)} test predictions for evaluation during training")
            # Format test data (will reuse in STEP 4)
            test_formatted = format_for_tta(test_predictions, test_labels, selected_augmentations, baseline_aug=args.baseline_aug)
            test_data_for_eval = test_formatted
            # Save formatted test data for reuse
            test_p0_file = os.path.join(args.output_dir, f'test_p0_{aug_hash}.npy')
            test_p_file = os.path.join(args.output_dir, f'test_p_{aug_hash}.npy')
            test_labels_formatted_file = os.path.join(args.output_dir, f'test_labels_formatted_{aug_hash}.npy')
            np.save(test_p0_file, test_formatted['p0'])
            np.save(test_p_file, test_formatted['p'])
            np.save(test_labels_formatted_file, test_formatted['labels'])
            aug_order_file = os.path.join(args.output_dir, f'aug_order_{aug_hash}.pkl')
            with open(aug_order_file, 'wb') as f:
                pickle.dump(test_formatted['aug_order'], f)
    else:
        print("Warning: No test CSV directory provided. Using validation data for evaluation.")
        test_data_for_eval = train_data
    
    # Train V_ATTA on validation data, evaluate on test data during training
    vatta_results = None
    if 'V_ATTA' in methods_to_train and vatta_calib is not None:
        print("\nTraining V_ATTA...")
        vatta_results = vatta_calib.Train(
            train_data, test_data_for_eval,
            loss='nll_loss',
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            test_period=args.test_period,
            plot=False
        )
    
    print("\n" + "="*80)
    print("V_ATTA training complete!")
    print("="*80)
    
    # Train DUAL (V_ATTA without grouping, with inference argmax change allowance)
    dual_model = None
    dual_calib = None
    dual_models_all_seeds = []  # Store models from all seeds for weight aggregation
    if 'DUAL' in methods_to_train:
        print("\n" + "="*80)
        print("STEP 3a-3: Training DUAL model")
        print("="*80)
        print("DUAL: V_ATTA with individual augmentation weights (no grouping) + inference argmax change allowance")
        
        # If using multiple seeds, train a model for each seed
        if args.use_multiple_seeds and args.val_csv_dir and all_val_predictions is not None and len(all_val_predictions) > 1:
            model_indices = [int(x.strip()) for x in args.model_indices.split(',')]
            print(f"Training {len(model_indices)} DUAL models (one per seed) for weight statistics...")
            
            for seed_idx, seed_val_preds in enumerate(all_val_predictions):
                seed_val_labels = all_val_labels[seed_idx]
                print(f"\nTraining DUAL model {seed_idx+1}/{len(model_indices)} (seed {model_indices[seed_idx]})...")
                
                # Format data for DUAL (individual augmentations with p0)
                seed_dual_train_data = format_for_dual(seed_val_preds, seed_val_labels, selected_augmentations, baseline_aug=args.baseline_aug)
                seed_n_augms_dual = seed_dual_train_data['p'].shape[2]
                
                # Train model for this seed
                seed_dual_model = DUAL(n_classes, seed_n_augms_dual, random_init=args.random_init, seed=args.seed)
                seed_dual_calib = Calibration(seed_dual_model, checkpoints=None, use_wandb=False, aug_names=None)
                
                # Format test data for DUAL evaluation during training
                seed_test_data_dual = None
                if test_formatted is not None:
                    seed_test_formatted_dual = format_for_dual(test_predictions, test_labels, selected_augmentations, baseline_aug=args.baseline_aug)
                    seed_test_data_dual = {
                        'p0': torch.FloatTensor(seed_test_formatted_dual['p0']),
                        'p': torch.FloatTensor(seed_test_formatted_dual['p']),
                        'labels': torch.LongTensor(seed_test_formatted_dual['labels'])
                    }
                
                # Train DUAL
                seed_train_data_dual = {
                    'p0': torch.FloatTensor(seed_dual_train_data['p0']),
                    'p': torch.FloatTensor(seed_dual_train_data['p']),
                    'labels': torch.LongTensor(seed_dual_train_data['labels'])
                }
                
                seed_dual_calib.Train(
                    seed_train_data_dual, seed_test_data_dual,
                    loss='nll_loss', epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                    test_period=args.test_period
                )
                
                dual_models_all_seeds.append(seed_dual_model)
            
            # Use first model as the main model (for evaluation)
            dual_model = dual_models_all_seeds[0]
            dual_calib = Calibration(dual_model, checkpoints=None, use_wandb=args.use_wandb, aug_names=None)
            if args.use_wandb:
                dual_calib.wandb_prefix = 'DUAL'
        else:
            # Single model training (original behavior)
            # Format data for DUAL (individual augmentations with p0)
            print("Formatting data for DUAL (individual augmentations, not grouped)...")
            dual_train_data = format_for_dual(val_predictions, val_labels, selected_augmentations, baseline_aug=args.baseline_aug)
            n_augms_dual = dual_train_data['p'].shape[2]  # Number of individual augmentations
            print(f"DUAL data shape: p0={dual_train_data['p0'].shape}, p={dual_train_data['p'].shape}, labels={dual_train_data['labels'].shape}")
            
            dual_model = DUAL(n_classes, n_augms_dual, random_init=args.random_init, seed=args.seed)
            dual_calib = Calibration(dual_model, checkpoints=None, use_wandb=args.use_wandb, aug_names=None)
            if args.use_wandb:
                dual_calib.wandb_prefix = 'DUAL'  # Add prefix for wandb logging
            
            # Format test data for DUAL evaluation during training
            test_data_dual = None
            if test_formatted is not None:
                # Format test data for DUAL
                test_formatted_dual = format_for_dual(test_predictions, test_labels, selected_augmentations, baseline_aug=args.baseline_aug)
                test_data_dual = {
                    'p0': torch.FloatTensor(test_formatted_dual['p0']),
                    'p': torch.FloatTensor(test_formatted_dual['p']),
                    'labels': torch.LongTensor(test_formatted_dual['labels'])
                }
            
            # Train DUAL
            train_data_dual = {
                'p0': torch.FloatTensor(dual_train_data['p0']),
                'p': torch.FloatTensor(dual_train_data['p']),
                'labels': torch.LongTensor(dual_train_data['labels'])
            }
            
            dual_calib.Train(
                train_data_dual, test_data_dual,
                loss='nll_loss', epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                test_period=args.test_period
            )
        
        print("\n" + "="*80)
        print("DUAL training complete!")
        print("="*80)
    
    # Train AugTTA
    augtta_model = None
    augtta_train_data = None
    augtta_models_all_seeds = []  # Store models from all seeds for weight aggregation
    
    methods_to_train_step3b = [m for m in ['AugTTA'] if m in methods_to_train]
    if methods_to_train_step3b:
        print("\n" + "="*80)
        print(f"STEP 3b: Training {', '.join(methods_to_train_step3b)} models")
        print("="*80)
        
        if 'AugTTA' in methods_to_train:
            print("\nTraining AugTTA...")
            
            # If using multiple seeds, train a model for each seed
            if args.use_multiple_seeds and args.val_csv_dir and all_val_predictions is not None and len(all_val_predictions) > 1:
                model_indices = [int(x.strip()) for x in args.model_indices.split(',')]
                print(f"Training {len(model_indices)} AugTTA models (one per seed) for weight statistics...")
                
                for seed_idx, seed_val_preds in enumerate(all_val_predictions):
                    seed_val_labels = all_val_labels[seed_idx]
                    print(f"\nTraining AugTTA model {seed_idx+1}/{len(model_indices)} (seed {model_indices[seed_idx]})...")
                    
                    # Format data specifically for AugTTA (individual augmentations, not grouped)
                    seed_augtta_train_data = format_for_augtta(seed_val_preds, seed_val_labels, selected_augmentations, baseline_aug=args.baseline_aug)
                    seed_n_augms_augtta = seed_augtta_train_data['probs'].shape[1]
                    
                    # Train model for this seed
                    seed_augtta_model = AugTTA(num_aug=seed_n_augms_augtta, num_classes=n_classes)
                    seed_augtta_model = train_tta_model(
                        seed_augtta_model, seed_augtta_train_data, 
                        epochs=args.epochs, lr=0.01, batch_size=args.batch_size, device=device,
                        wandb_prefix=None,  # Don't log each seed separately
                        test_data=None,
                        test_period=args.test_period
                    )
                    
                    augtta_models_all_seeds.append(seed_augtta_model)
                
                # Use first model as the main model (for evaluation)
                augtta_model = augtta_models_all_seeds[0]
                augtta_train_data = format_for_augtta(val_predictions, val_labels, selected_augmentations, baseline_aug=args.baseline_aug)
            else:
                # Single model training (original behavior)
                # Format data specifically for AugTTA (individual augmentations, not grouped)
                print("Formatting data for AugTTA (individual augmentations, not grouped)...")
                augtta_train_data = format_for_augtta(val_predictions, val_labels, selected_augmentations, baseline_aug=args.baseline_aug)
                n_augms_augtta = augtta_train_data['probs'].shape[1]
                print(f"AugTTA data shape: probs={augtta_train_data['probs'].shape}, labels={augtta_train_data['labels'].shape}")
                
                augtta_model = AugTTA(num_aug=n_augms_augtta, num_classes=n_classes)
                augtta_model = train_tta_model(
                    augtta_model, augtta_train_data, 
                    epochs=args.epochs, lr=0.01, batch_size=args.batch_size, device=device,
                    wandb_prefix='AugTTA' if args.use_wandb else None,
                    test_data=None,  # Will format test data separately for AugTTA
                    test_period=args.test_period
                )
        
    
    methods_trained_msg = ', '.join(methods_to_train_step3b)
    print("\n" + "="*80)
    print(f"{methods_trained_msg} training complete!")
    print("="*80)
    
    # Log final weights visualization for the main model (if wandb enabled)
    if args.use_wandb and calib is not None:
        calib._log_weights(args.epochs - 1)
    
    # Now apply to test set (reuse test data loaded during training if available)
    print("\n" + "="*80)
    print("STEP 4: Applying trained weights to test set")
    print("="*80)
    
    # Reuse test data if already loaded, otherwise load it
    if test_formatted is None:
        # Load test predictions from CSV files
        print("\nLoading test predictions from CSV files...")
        test_predictions, test_labels = load_predictions_from_csvs(
            args.test_csv_dir,
            prefix=args.test_csv_prefix,
            selected_augmentations=selected_augmentations
        )
        if not test_predictions:
            print("Error: Failed to load test predictions from CSV files")
            return
        
        # Format test data
        test_p0_file = os.path.join(args.output_dir, f'test_p0_{aug_hash}.npy')
        test_p_file = os.path.join(args.output_dir, f'test_p_{aug_hash}.npy')
        test_labels_formatted_file = os.path.join(args.output_dir, f'test_labels_formatted_{aug_hash}.npy')
        
        if os.path.exists(test_p0_file) and os.path.exists(test_p_file) and os.path.exists(test_labels_formatted_file):
            print(f"Loading saved formatted test data")
            test_formatted = {
                'p0': np.load(test_p0_file),
                'p': np.load(test_p_file),
                'labels': np.load(test_labels_formatted_file)
            }
            # Try to load aug_order
            aug_order_file = os.path.join(args.output_dir, f'aug_order_{aug_hash}.pkl')
            if os.path.exists(aug_order_file):
                with open(aug_order_file, 'rb') as f:
                    test_formatted['aug_order'] = pickle.load(f)
            print(f"Loaded formatted test data:")
            print(f"  p0: {test_formatted['p0'].shape}")
            print(f"  p: {test_formatted['p'].shape}")
            print(f"  labels: {test_formatted['labels'].shape}")
        else:
            # Format test data
            test_formatted = format_for_tta(test_predictions, test_labels, selected_augmentations, baseline_aug=args.baseline_aug)
            # Save formatted test data
            np.save(test_p0_file, test_formatted['p0'])
            np.save(test_p_file, test_formatted['p'])
            np.save(test_labels_formatted_file, test_formatted['labels'])
            print(f"Saved formatted test data to {args.output_dir}")
    else:
        print("Reusing test data loaded during training evaluation")
    
    # Apply V_ATTA trained model to test set
    test_data_torch = to_format_dict(test_formatted.copy())
    
    vatta_test_pred = None
    vatta_test_results = None
    
    if 'V_ATTA' in methods_to_train and vatta_calib is not None:
        print("\nEvaluating V_ATTA on test set...")
        vatta_test_pred, vatta_test_results = vatta_calib._test_epoch(0, test_data_torch)
        np.save(os.path.join(args.output_dir, f'vatta_test_predictions_{aug_hash}.npy'), vatta_test_pred)
    
    # Save test predictions (save the main model's predictions with the original name for compatibility)
    test_pred = None
    test_results = None
    if vatta_test_pred is not None:
        test_pred, test_results = vatta_test_pred, vatta_test_results
    
    if test_pred is not None:
        np.save(os.path.join(args.output_dir, f'test_predictions_{aug_hash}.npy'), test_pred)
        np.save(os.path.join(args.output_dir, f'test_results_{aug_hash}.npy'), test_results)

    print("\n" + "="*80)
    print("STEP 4a: Baseline & Equal-Weighted Metrics")
    print("="*80)

    # ---------------------------------------------------------
    # Compare: Baseline vs Equal-Weight vs M/V-ATTA vs 4 Calibrators
    # ---------------------------------------------------------

    # Helper function to compute precision, recall, and specificity
    def compute_classification_metrics(pred_probs, labels):
        """Compute precision, recall (sensitivity), and specificity from predictions and labels."""
        pred_classes = np.argmax(pred_probs, axis=1)
        
        # Precision: TP / (TP + FP)
        try:
            precision = precision_score(labels, pred_classes, zero_division=0.0)
        except:
            precision = 0.0
        
        # Recall (Sensitivity): TP / (TP + FN)
        try:
            recall = recall_score(labels, pred_classes, zero_division=0.0)
        except:
            recall = 0.0
        
        # Specificity: TN / (TN + FP)
        try:
            cm = confusion_matrix(labels, pred_classes)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            else:
                # Handle case where only one class is present
                specificity = 0.0
        except:
            specificity = 0.0
        
        return precision, recall, specificity

    # Baseline = p0 (from baseline_aug, e.g., 'shearing_level_3' or 'original')
    p0_pred = test_formatted['p0'][:, :, 0]
    test_labels_cal = test_formatted['labels']

    # Convert to probability of class 1
    baseline_probs = p0_pred[:, 1]

    try:
        baseline_auc = roc_auc_score(test_labels_cal, baseline_probs)
    except:
        baseline_auc = 0.0

    baseline_two_class = _probs1_to_two_class(baseline_probs)
    baseline_brier = brier_score(baseline_two_class, test_labels_cal)
    baseline_ece = ece(baseline_two_class, test_labels_cal, List_bins=[15])
    baseline_neg_ll = neg_ll(baseline_two_class, test_labels_cal)
    baseline_accuracy = np.mean(np.argmax(baseline_two_class, axis=1) == test_labels_cal)
    baseline_precision, baseline_recall, baseline_specificity = compute_classification_metrics(baseline_two_class, test_labels_cal)

    print(f"Baseline AUC: {baseline_auc:.4f}")

    # Equal weighted: mean over all augmentations
    # P contains PROBABILITIES, so use them directly
    P = test_formatted['p']          # (N, C, K) - PROBABILITIES!
    
    # Mean over augmentation dimension: mean probability of class 1
    equal_weight_probs1 = np.mean(P[:, 1, :], axis=1)
    equal_two_class = _probs1_to_two_class(equal_weight_probs1)

    try:
        equal_weighted_auc = roc_auc_score(test_labels_cal, equal_weight_probs1)
    except:
        equal_weighted_auc = 0.0

    equal_weighted_brier = brier_score(equal_two_class, test_labels_cal)
    equal_weighted_ece = ece(equal_two_class, test_labels_cal, List_bins=[15])
    equal_weighted_neg_ll = neg_ll(equal_two_class, test_labels_cal)
    equal_weighted_accuracy = np.mean(np.argmax(equal_two_class, axis=1) == test_labels_cal)
    equal_weighted_precision, equal_weighted_recall, equal_weighted_specificity = compute_classification_metrics(equal_two_class, test_labels_cal)

    print(f"Equal-Weighted AUC: {equal_weighted_auc:.4f}")

    # -------------------------------------------------------------
    # Extract metrics for V_ATTA
    # -------------------------------------------------------------
    # Initialize all metrics to None
    baseline_precision = baseline_recall = baseline_specificity = None
    equal_weighted_precision = equal_weighted_recall = equal_weighted_specificity = None
    vatta_test_auc = vatta_brier = vatta_ece = vatta_neg_ll = vatta_accuracy = vatta_precision = vatta_recall = vatta_specificity = None
    augtta_test_auc = augtta_brier = augtta_ece = augtta_neg_ll = augtta_accuracy = augtta_precision = augtta_recall = augtta_specificity = None
    dual_test_auc = dual_brier = dual_ece = dual_neg_ll = dual_accuracy = dual_precision = dual_recall = dual_specificity = None
    max_test_auc = max_brier = max_ece = max_neg_ll = max_accuracy = max_precision = max_recall = max_specificity = None
    gps_test_auc = gps_brier = gps_ece = gps_neg_ll = gps_accuracy = gps_precision = gps_recall = gps_specificity = None
    
    if 'V_ATTA' in methods_to_train:
        print("\n" + "="*80)
        print("STEP 4b: Computing metrics for V_ATTA")
        print("="*80)

    if 'V_ATTA' in methods_to_train and vatta_test_pred is not None and vatta_test_results is not None:
        # V_ATTA metrics
        vatta_test_auc = roc_auc_score(test_labels_cal, vatta_test_pred[:, 1])
        vatta_brier = vatta_test_results[0]
        vatta_ece = vatta_test_results[1]
        vatta_neg_ll = vatta_test_results[2]
        vatta_accuracy = np.mean(np.argmax(vatta_test_pred, axis=1) == test_labels_cal)
        vatta_precision, vatta_recall, vatta_specificity = compute_classification_metrics(vatta_test_pred, test_labels_cal)
        
        print(f"V_ATTA: AUC={vatta_test_auc:.4f}, Brier={vatta_brier:.4f}, ECE={vatta_ece:.4f}, "
              f"NLL={vatta_neg_ll:.4f}, Accuracy={vatta_accuracy:.4f}, Precision={vatta_precision:.4f}, Recall={vatta_recall:.4f}, Specificity={vatta_specificity:.4f}")

    # Evaluate DUAL
    dual_test_pred = None
    dual_test_results = None
    if 'DUAL' in methods_to_train and dual_calib is not None:
        print("\n" + "="*80)
        print("STEP 4b-3: Computing metrics for DUAL")
        print("="*80)
        
        # Format test data for DUAL
        test_formatted_dual = format_for_dual(test_predictions, test_labels, selected_augmentations, baseline_aug=args.baseline_aug)
        test_data_dual = {
            'p0': torch.FloatTensor(test_formatted_dual['p0']),
            'p': torch.FloatTensor(test_formatted_dual['p']),
            'labels': torch.LongTensor(test_formatted_dual['labels'])
        }
        
        # Evaluate DUAL (set to eval mode to enable inference behavior)
        dual_calib.model.eval()
        dual_test_pred, dual_test_results = dual_calib._test_epoch(0, test_data_dual)
        dual_test_pred = np.array(dual_test_pred)  # Convert to numpy array
        
        # Use labels from test_formatted_dual (not test_labels_cal) since DUAL may filter differently
        dual_test_labels = test_formatted_dual['labels']
        
        # Compute metrics
        dual_test_auc = roc_auc_score(dual_test_labels, dual_test_pred[:, 1])
        dual_brier = dual_test_results[0]
        dual_ece = dual_test_results[1]
        dual_neg_ll = dual_test_results[2]
        dual_accuracy = np.mean(np.argmax(dual_test_pred, axis=1) == dual_test_labels)
        dual_precision, dual_recall, dual_specificity = compute_classification_metrics(dual_test_pred, dual_test_labels)
        
        print(f"DUAL: AUC={dual_test_auc:.4f}, Brier={dual_brier:.4f}, ECE={dual_ece:.4f}, "
              f"NLL={dual_neg_ll:.4f}, Accuracy={dual_accuracy:.4f}, Precision={dual_precision:.4f}, Recall={dual_recall:.4f}, Specificity={dual_specificity:.4f}")

        # Save DUAL test predictions
        np.save(os.path.join(args.output_dir, f'dual_test_predictions_{aug_hash}.npy'), dual_test_pred)
        np.save(os.path.join(args.output_dir, f'dual_test_labels_{aug_hash}.npy'), dual_test_labels)
        print(f"  Saved DUAL predictions to dual_test_predictions_{aug_hash}.npy")

    # -------------------------------------------------------------
    # Evaluate AugTTA and Max
    # -------------------------------------------------------------
    augtta_test_pred = None
    augtta_test_results = None
    
    methods_to_eval_step4c = [m for m in ['AugTTA'] if m in methods_to_train]
    # Always evaluate Max (it's a baseline method, no training needed)
    if methods_to_eval_step4c or True:
        print("\n" + "="*80)
        eval_methods = methods_to_eval_step4c + ['Max']
        print(f"STEP 4c: Evaluating {', '.join(eval_methods)}")
        print("="*80)
        
        if 'AugTTA' in methods_to_train and augtta_model is not None:
            print("\nEvaluating AugTTA on test set...")
            # Format test data for AugTTA (individual augmentations, not grouped)
            test_formatted_augtta = format_for_augtta(test_predictions, test_labels, selected_augmentations, baseline_aug=args.baseline_aug)
            augtta_test_pred, augtta_test_results = evaluate_tta_model(augtta_model, test_formatted_augtta, device=device)
            
            # Use labels from test_formatted_augtta (not test_labels_cal) since AugTTA may filter differently
            augtta_test_labels = test_formatted_augtta['labels']
            
            augtta_brier = augtta_test_results[0]
            augtta_ece = augtta_test_results[1]
            augtta_neg_ll = augtta_test_results[2]
            augtta_test_auc = augtta_test_results[3]
            augtta_accuracy = np.mean(np.argmax(augtta_test_pred, axis=1) == augtta_test_labels)
            augtta_precision, augtta_recall, augtta_specificity = compute_classification_metrics(augtta_test_pred, augtta_test_labels)
            
            print(f"AugTTA: AUC={augtta_test_auc:.4f}, Brier={augtta_brier:.4f}, ECE={augtta_ece:.4f}, "
                  f"NLL={augtta_neg_ll:.4f}, Accuracy={augtta_accuracy:.4f}, Precision={augtta_precision:.4f}, Recall={augtta_recall:.4f}, Specificity={augtta_specificity:.4f}")

            # Save AugTTA test predictions
            np.save(os.path.join(args.output_dir, f'augtta_test_predictions_{aug_hash}.npy'), augtta_test_pred)
            np.save(os.path.join(args.output_dir, f'augtta_test_labels_{aug_hash}.npy'), augtta_test_labels)
            print(f"  Saved AugTTA predictions to augtta_test_predictions_{aug_hash}.npy")

        # Always evaluate Max (it's a simple baseline method, no training needed)
        print("\nEvaluating Max (max pooling) on test set...")
        # Max pooling: take max probability over individual augmentations (not grouped)
        test_formatted_max = format_for_gps_max(test_predictions, test_labels, selected_augmentations, baseline_aug=args.baseline_aug)
        p = test_formatted_max['p']  # (n_samples, n_classes, n_augms) - PROBABILITIES for individual augmentations
        max_test_labels = test_formatted_max['labels']
        
        # P contains PROBABILITIES, so use them directly
        # Max pooling: max over augmentation dimension for each class
        max_pred = np.max(p, axis=2)  # (n_samples, n_classes)
        
        # Compute metrics
        try:
            max_test_auc = roc_auc_score(max_test_labels, max_pred[:, 1])
        except:
            max_test_auc = 0.0
        
        max_brier = brier_score(max_pred, max_test_labels)
        max_ece = ece(max_pred, max_test_labels, List_bins=[15])
        max_neg_ll = neg_ll(max_pred, max_test_labels)
        max_accuracy = np.mean(np.argmax(max_pred, axis=1) == max_test_labels)
        max_precision, max_recall, max_specificity = compute_classification_metrics(max_pred, max_test_labels)
        
        print(f"Max: AUC={max_test_auc:.4f}, Brier={max_brier:.4f}, ECE={max_ece:.4f}, "
              f"NLL={max_neg_ll:.4f}, Accuracy={max_accuracy:.4f}, Precision={max_precision:.4f}, Recall={max_recall:.4f}, Specificity={max_specificity:.4f}")
        
        # Evaluate GPS (Greedy Policy Search)
        gps_test_pred = None
        gps_test_results = None
        
        if 'GPS' in methods_to_train:
            print("\nEvaluating GPS (Greedy Policy Search) on test set...")
            # Format validation data for GPS (individual augmentations including baseline_aug)
            val_formatted_gps = format_for_gps_max(val_predictions, val_labels, selected_augmentations, baseline_aug=args.baseline_aug)
            val_gps_probs = val_formatted_gps['p']  # (n_samples, n_classes, n_augms) - PROBABILITIES
            val_gps_labels = val_formatted_gps['labels']
            val_gps_aug_order = val_formatted_gps['aug_order']
            
            # Reshape to (n_augms, n_samples, n_classes) for select_greedily_on_ens
            val_gps_probs_reshaped = np.swapaxes(val_gps_probs, 0, 2)  # (n_augms, n_samples, n_classes)
            
            # Run GPS selection on validation set (max 3 augmentations, using NLL)
            print("Running GPS selection on validation set...")
            gps_selected_indices = select_greedily_on_ens(
                val_gps_probs_reshaped, 
                val_gps_labels, 
                select_num=3,  # Max 3 augmentations
                select_by='nll'  # Use NLL without temperature scaling
            )
            
            print(f"GPS selected {len(gps_selected_indices)} augmentations: {[val_gps_aug_order[i] for i in gps_selected_indices]}")
            
            # Format test data for GPS
            test_formatted_gps = format_for_gps_max(test_predictions, test_labels, selected_augmentations, baseline_aug=args.baseline_aug)
            test_gps_probs = test_formatted_gps['p']  # (n_samples, n_classes, n_augms) - PROBABILITIES
            test_gps_labels = test_formatted_gps['labels']
            
            # Apply GPS policy to test set
            gps_test_pred = apply_gps_policy(test_gps_probs, gps_selected_indices)
            
            # Compute metrics
            try:
                gps_test_auc = roc_auc_score(test_gps_labels, gps_test_pred[:, 1])
            except:
                gps_test_auc = 0.0
            
            gps_brier = brier_score(gps_test_pred, test_gps_labels)
            gps_ece = ece(gps_test_pred, test_gps_labels, List_bins=[15])
            gps_neg_ll = neg_ll(gps_test_pred, test_gps_labels)
            gps_accuracy = np.mean(np.argmax(gps_test_pred, axis=1) == test_gps_labels)
            gps_precision, gps_recall, gps_specificity = compute_classification_metrics(gps_test_pred, test_gps_labels)
            
            print(f"GPS: AUC={gps_test_auc:.4f}, Brier={gps_brier:.4f}, ECE={gps_ece:.4f}, "
                  f"NLL={gps_neg_ll:.4f}, Accuracy={gps_accuracy:.4f}, Precision={gps_precision:.4f}, Recall={gps_recall:.4f}, Specificity={gps_specificity:.4f}")

            # Save GPS test predictions
            np.save(os.path.join(args.output_dir, f'gps_test_predictions_{aug_hash}.npy'), gps_test_pred)
            np.save(os.path.join(args.output_dir, f'gps_test_labels_{aug_hash}.npy'), test_gps_labels)
            print(f"  Saved GPS predictions to gps_test_predictions_{aug_hash}.npy")

    # ----------------------------------------------------------
    # Compute mean ± std across seeds if multiple seeds are used
    # ----------------------------------------------------------
    all_ttest_results = {}  # Initialize for t-test results (will be populated if use_multiple_seeds)
    if args.use_multiple_seeds and args.test_csv_dir:
        print("\n" + "="*80)
        print("Computing mean ± std across seeds for all methods")
        print("="*80)
        model_indices = [int(x.strip()) for x in args.model_indices.split(',')]
        
        # Load all seeds' test predictions if not already loaded
        if 'all_test_predictions' not in locals():
            all_test_predictions, all_test_labels = load_predictions_from_multiple_models(
                args.test_csv_dir,
                prefix=args.test_csv_prefix,
                selected_augmentations=selected_augmentations,
                baseline_aug=args.baseline_aug,
                model_indices=model_indices
            )
        
        # Collect metrics for each seed
        baseline_aucs = []
        equal_aucs = []
        max_aucs = []
        vatta_aucs = []
        augtta_aucs = []
        dual_aucs = []
        gps_aucs = []
        
        baseline_briers = []
        equal_briers = []
        max_briers = []
        vatta_briers = []
        augtta_briers = []
        dual_briers = []
        gps_briers = []
        
        baseline_eces = []
        equal_eces = []
        max_eces = []
        vatta_eces = []
        augtta_eces = []
        dual_eces = []
        gps_eces = []
        
        baseline_nlls = []
        equal_nlls = []
        max_nlls = []
        vatta_nlls = []
        augtta_nlls = []
        dual_nlls = []
        gps_nlls = []
        
        baseline_accs = []
        equal_accs = []
        max_accs = []
        vatta_accs = []
        augtta_accs = []
        dual_accs = []
        gps_accs = []
        
        baseline_precisions = []
        equal_precisions = []
        max_precisions = []
        vatta_precisions = []
        augtta_precisions = []
        dual_precisions = []
        gps_precisions = []
        
        baseline_recalls = []
        equal_recalls = []
        max_recalls = []
        vatta_recalls = []
        augtta_recalls = []
        dual_recalls = []
        gps_recalls = []
        
        baseline_specificities = []
        equal_specificities = []
        max_specificities = []
        vatta_specificities = []
        augtta_specificities = []
        dual_specificities = []
        gps_specificities = []
        
        for seed_idx, (seed_test_preds, seed_test_labels) in enumerate(zip(all_test_predictions, all_test_labels)):
            print(f"\nComputing metrics for seed {model_indices[seed_idx]}...")

            # Initialize per-seed prediction variables
            seed_vatta_pred = None
            seed_augtta_pred = None
            seed_dual_pred = None
            seed_gps_pred = None
            seed_dual_test_labels = None
            seed_test_gps_labels = None

            # Format test data for this seed
            seed_test_formatted = format_for_tta(seed_test_preds, seed_test_labels, selected_augmentations, baseline_aug=args.baseline_aug)
            seed_test_labels_cal = seed_test_formatted['labels']
            
            # Baseline metrics
            p0_pred = seed_test_formatted['p0'][:, :, 0]
            baseline_probs = p0_pred[:, 1]
            try:
                seed_baseline_auc = roc_auc_score(seed_test_labels_cal, baseline_probs)
            except:
                seed_baseline_auc = 0.0
            baseline_two_class = _probs1_to_two_class(baseline_probs)
            seed_baseline_brier = brier_score(baseline_two_class, seed_test_labels_cal)
            seed_baseline_ece = ece(baseline_two_class, seed_test_labels_cal, List_bins=[15])
            seed_baseline_nll = neg_ll(baseline_two_class, seed_test_labels_cal)
            seed_baseline_acc = np.mean(np.argmax(baseline_two_class, axis=1) == seed_test_labels_cal)
            seed_baseline_precision, seed_baseline_recall, seed_baseline_specificity = compute_classification_metrics(baseline_two_class, seed_test_labels_cal)
            
            baseline_aucs.append(seed_baseline_auc)
            baseline_briers.append(seed_baseline_brier)
            baseline_eces.append(seed_baseline_ece)
            baseline_nlls.append(seed_baseline_nll)
            baseline_accs.append(seed_baseline_acc)
            baseline_precisions.append(seed_baseline_precision)
            baseline_recalls.append(seed_baseline_recall)
            baseline_specificities.append(seed_baseline_specificity)
            
            # Equal weighted metrics
            P = seed_test_formatted['p']  # (N, C, K) - PROBABILITIES!
            equal_weight_probs1 = np.mean(P[:, 1, :], axis=1)
            equal_two_class = _probs1_to_two_class(equal_weight_probs1)
            try:
                seed_equal_auc = roc_auc_score(seed_test_labels_cal, equal_weight_probs1)
            except:
                seed_equal_auc = 0.0
            seed_equal_brier = brier_score(equal_two_class, seed_test_labels_cal)
            seed_equal_ece = ece(equal_two_class, seed_test_labels_cal, List_bins=[15])
            seed_equal_nll = neg_ll(equal_two_class, seed_test_labels_cal)
            seed_equal_acc = np.mean(np.argmax(equal_two_class, axis=1) == seed_test_labels_cal)
            seed_equal_precision, seed_equal_recall, seed_equal_specificity = compute_classification_metrics(equal_two_class, seed_test_labels_cal)
            
            equal_aucs.append(seed_equal_auc)
            equal_briers.append(seed_equal_brier)
            equal_eces.append(seed_equal_ece)
            equal_nlls.append(seed_equal_nll)
            equal_accs.append(seed_equal_acc)
            equal_precisions.append(seed_equal_precision)
            equal_recalls.append(seed_equal_recall)
            equal_specificities.append(seed_equal_specificity)
            
            # Max metrics (using individual augmentations, not grouped) - Always evaluate Max
            seed_test_formatted_max = format_for_gps_max(seed_test_preds, seed_test_labels, selected_augmentations, baseline_aug=args.baseline_aug)
            seed_max_probs = seed_test_formatted_max['p']  # (n_samples, n_classes, n_augms) - PROBABILITIES
            seed_max_test_labels = seed_test_formatted_max['labels']
            
            # Max pooling: max over augmentation dimension
            seed_max_pred = np.max(seed_max_probs, axis=2)
            try:
                seed_max_auc = roc_auc_score(seed_max_test_labels, seed_max_pred[:, 1])
            except:
                seed_max_auc = 0.0
            seed_max_brier = brier_score(seed_max_pred, seed_max_test_labels)
            seed_max_ece = ece(seed_max_pred, seed_max_test_labels, List_bins=[15])
            seed_max_nll = neg_ll(seed_max_pred, seed_max_test_labels)
            seed_max_acc = np.mean(np.argmax(seed_max_pred, axis=1) == seed_max_test_labels)
            seed_max_precision, seed_max_recall, seed_max_specificity = compute_classification_metrics(seed_max_pred, seed_max_test_labels)
            
            max_aucs.append(seed_max_auc)
            max_briers.append(seed_max_brier)
            max_eces.append(seed_max_ece)
            max_nlls.append(seed_max_nll)
            max_accs.append(seed_max_acc)
            max_precisions.append(seed_max_precision)
            max_recalls.append(seed_max_recall)
            max_specificities.append(seed_max_specificity)
            
            # V_ATTA metrics (evaluate trained model on this seed's test data)
            if 'V_ATTA' in methods_to_train:
                # Use seed-specific model if available, otherwise use the main model
                if args.use_multiple_seeds and vatta_models_all_seeds and len(vatta_models_all_seeds) > seed_idx:
                    seed_vatta_model = vatta_models_all_seeds[seed_idx]
                    seed_vatta_calib = Calibration(seed_vatta_model, checkpoints=None, use_wandb=False, aug_names=None)
                elif vatta_calib is not None:
                    seed_vatta_calib = vatta_calib
                else:
                    seed_vatta_calib = None
                
                if seed_vatta_calib is not None:
                    seed_test_data_torch = to_format_dict(seed_test_formatted.copy())
                    seed_vatta_pred, seed_vatta_results = seed_vatta_calib._test_epoch(0, seed_test_data_torch)
                    seed_vatta_pred = np.array(seed_vatta_pred)
                    try:
                        seed_vatta_auc = roc_auc_score(seed_test_labels_cal, seed_vatta_pred[:, 1])
                    except:
                        seed_vatta_auc = 0.0
                    seed_vatta_brier = seed_vatta_results[0]
                    seed_vatta_ece = seed_vatta_results[1]
                    seed_vatta_nll = seed_vatta_results[2]
                    seed_vatta_acc = np.mean(np.argmax(seed_vatta_pred, axis=1) == seed_test_labels_cal)
                    seed_vatta_precision, seed_vatta_recall, seed_vatta_specificity = compute_classification_metrics(seed_vatta_pred, seed_test_labels_cal)
                    
                    vatta_aucs.append(seed_vatta_auc)
                    vatta_briers.append(seed_vatta_brier)
                    vatta_eces.append(seed_vatta_ece)
                    vatta_nlls.append(seed_vatta_nll)
                    vatta_accs.append(seed_vatta_acc)
                    vatta_precisions.append(seed_vatta_precision)
                    vatta_recalls.append(seed_vatta_recall)
                    vatta_specificities.append(seed_vatta_specificity)
            
            # AugTTA metrics
            if 'AugTTA' in methods_to_train:
                # Use seed-specific model if available, otherwise use the main model
                if args.use_multiple_seeds and augtta_models_all_seeds and len(augtta_models_all_seeds) > seed_idx:
                    seed_augtta_model = augtta_models_all_seeds[seed_idx]
                elif augtta_model is not None:
                    seed_augtta_model = augtta_model
                else:
                    seed_augtta_model = None
                
                if seed_augtta_model is not None:
                    seed_test_formatted_augtta = format_for_augtta(seed_test_preds, seed_test_labels, selected_augmentations, baseline_aug=args.baseline_aug)
                    seed_augtta_pred, seed_augtta_results = evaluate_tta_model(seed_augtta_model, seed_test_formatted_augtta, device=device)
                    
                    # Use labels from seed_test_formatted_augtta (not seed_test_labels_cal) since AugTTA may filter differently
                    seed_augtta_test_labels = seed_test_formatted_augtta['labels']
                    
                    seed_augtta_auc = seed_augtta_results[3]
                    seed_augtta_brier = seed_augtta_results[0]
                    seed_augtta_ece = seed_augtta_results[1]
                    seed_augtta_nll = seed_augtta_results[2]
                    seed_augtta_acc = np.mean(np.argmax(seed_augtta_pred, axis=1) == seed_augtta_test_labels)
                    seed_augtta_precision, seed_augtta_recall, seed_augtta_specificity = compute_classification_metrics(seed_augtta_pred, seed_augtta_test_labels)
                    
                    augtta_aucs.append(seed_augtta_auc)
                    augtta_briers.append(seed_augtta_brier)
                    augtta_eces.append(seed_augtta_ece)
                    augtta_nlls.append(seed_augtta_nll)
                    augtta_accs.append(seed_augtta_acc)
                    augtta_precisions.append(seed_augtta_precision)
                    augtta_recalls.append(seed_augtta_recall)
                    augtta_specificities.append(seed_augtta_specificity)
            
            # DUAL metrics
            if 'DUAL' in methods_to_train:
                # Use seed-specific model if available, otherwise use the main model
                if args.use_multiple_seeds and dual_models_all_seeds and len(dual_models_all_seeds) > seed_idx:
                    seed_dual_model = dual_models_all_seeds[seed_idx]
                    seed_dual_calib = Calibration(seed_dual_model, checkpoints=None, use_wandb=False, aug_names=None)
                elif dual_calib is not None:
                    seed_dual_calib = dual_calib
                else:
                    seed_dual_calib = None
                
                if seed_dual_calib is not None:
                    seed_test_formatted_dual = format_for_dual(seed_test_preds, seed_test_labels, selected_augmentations, baseline_aug=args.baseline_aug)
                    seed_test_data_dual = {
                        'p0': torch.FloatTensor(seed_test_formatted_dual['p0']),
                        'p': torch.FloatTensor(seed_test_formatted_dual['p']),
                        'labels': torch.LongTensor(seed_test_formatted_dual['labels'])
                    }
                    seed_dual_test_labels = seed_test_formatted_dual['labels']
                    seed_dual_calib.model.eval()
                    seed_dual_pred, seed_dual_results = seed_dual_calib._test_epoch(0, seed_test_data_dual)
                    seed_dual_pred = np.array(seed_dual_pred)
                    
                    try:
                        seed_dual_auc = roc_auc_score(seed_dual_test_labels, seed_dual_pred[:, 1])
                    except:
                        seed_dual_auc = 0.0
                    seed_dual_brier = seed_dual_results[0]
                    seed_dual_ece = seed_dual_results[1]
                    seed_dual_nll = seed_dual_results[2]
                    seed_dual_acc = np.mean(np.argmax(seed_dual_pred, axis=1) == seed_dual_test_labels)
                    seed_dual_precision, seed_dual_recall, seed_dual_specificity = compute_classification_metrics(seed_dual_pred, seed_dual_test_labels)
                    
                    dual_aucs.append(seed_dual_auc)
                    dual_briers.append(seed_dual_brier)
                    dual_eces.append(seed_dual_ece)
                    dual_nlls.append(seed_dual_nll)
                    dual_accs.append(seed_dual_acc)
                    dual_precisions.append(seed_dual_precision)
                    dual_recalls.append(seed_dual_recall)
                    dual_specificities.append(seed_dual_specificity)
            
            # GPS metrics
            if 'GPS' in methods_to_train:
                # Format validation data for GPS selection (use first seed's validation data for consistency)
                if seed_idx == 0:
                    # Use validation data from first seed for GPS selection
                    seed_val_formatted_gps = format_for_gps_max(all_val_predictions[0], all_val_labels[0], selected_augmentations, baseline_aug=args.baseline_aug)
                    seed_val_gps_probs = seed_val_formatted_gps['p']  # (n_samples, n_classes, n_augms) - PROBABILITIES
                    seed_val_gps_labels = seed_val_formatted_gps['labels']
                    seed_val_gps_aug_order = seed_val_formatted_gps['aug_order']
                    
                    # Reshape to (n_augms, n_samples, n_classes) for select_greedily_on_ens
                    seed_val_gps_probs_reshaped = np.swapaxes(seed_val_gps_probs, 0, 2)  # (n_augms, n_samples, n_classes)
                    
                    # Run GPS selection on validation set (max 3 augmentations, using NLL)
                    gps_selected_indices = select_greedily_on_ens(
                        seed_val_gps_probs_reshaped, 
                        seed_val_gps_labels, 
                        select_num=3,  # Max 3 augmentations
                        select_by='nll'  # Use NLL without temperature scaling
                    )
                
                # Format test data for GPS
                seed_test_formatted_gps = format_for_gps_max(seed_test_preds, seed_test_labels, selected_augmentations, baseline_aug=args.baseline_aug)
                seed_test_gps_probs = seed_test_formatted_gps['p']  # (n_samples, n_classes, n_augms) - PROBABILITIES
                seed_test_gps_labels = seed_test_formatted_gps['labels']
                
                # Apply GPS policy to test set
                seed_gps_pred = apply_gps_policy(seed_test_gps_probs, gps_selected_indices)
                
                # Compute metrics (use seed_test_gps_labels, not seed_test_labels_cal, since GPS filters differently)
                try:
                    seed_gps_auc = roc_auc_score(seed_test_gps_labels, seed_gps_pred[:, 1])
                except:
                    seed_gps_auc = 0.0
                seed_gps_brier = brier_score(seed_gps_pred, seed_test_gps_labels)
                seed_gps_ece = ece(seed_gps_pred, seed_test_gps_labels, List_bins=[15])
                seed_gps_nll = neg_ll(seed_gps_pred, seed_test_gps_labels)
                seed_gps_acc = np.mean(np.argmax(seed_gps_pred, axis=1) == seed_test_gps_labels)
                seed_gps_precision, seed_gps_recall, seed_gps_specificity = compute_classification_metrics(seed_gps_pred, seed_test_gps_labels)
                
                gps_aucs.append(seed_gps_auc)
                gps_briers.append(seed_gps_brier)
                gps_eces.append(seed_gps_ece)
                gps_nlls.append(seed_gps_nll)
                gps_accs.append(seed_gps_acc)
                gps_precisions.append(seed_gps_precision)
                gps_recalls.append(seed_gps_recall)
                gps_specificities.append(seed_gps_specificity)

            # =================================================================
            # Save per-model prediction CSVs (test set)
            # =================================================================
            model_idx = model_indices[seed_idx]
            # Reconstruct image_ids in the same order as formatted arrays
            test_image_ids = list(seed_test_preds.keys())
            # Filter to valid IDs (same filtering as format_for_tta)
            test_valid_ids = [iid for iid in test_image_ids
                              if iid in seed_test_labels and seed_test_labels[iid] is not None]

            def _save_method_csv(image_ids, probs_col1, labels_arr, method_name, model_idx, split='test'):
                """Save per-model prediction CSV in standard format."""
                import pandas as pd
                rows = []
                for i, iid in enumerate(image_ids):
                    if i < len(probs_col1):
                        rows.append({
                            'image_id': iid,
                            'augmentation_type': method_name.lower(),
                            'level': 0,
                            'probability': float(probs_col1[i]),
                            'label': int(labels_arr[i])
                        })
                df = pd.DataFrame(rows)
                fname = f'method_{method_name}_model_{model_idx}_predictions.csv'
                if split == 'val':
                    fname = f'val_method_{method_name}_model_{model_idx}_predictions.csv'
                fpath = os.path.join(args.output_dir, fname)
                df.to_csv(fpath, index=False)
                return fpath

            # Baseline
            _save_method_csv(test_valid_ids, baseline_probs, seed_test_labels_cal,
                           'Baseline', model_idx)
            # Equal
            _save_method_csv(test_valid_ids, equal_weight_probs1, seed_test_labels_cal,
                           'Equal', model_idx)
            # Max
            _save_method_csv(test_valid_ids, seed_max_pred[:, 1], seed_max_test_labels,
                           'Max', model_idx)
            # V_ATTA
            if 'V_ATTA' in methods_to_train and seed_vatta_pred is not None:
                _save_method_csv(test_valid_ids, seed_vatta_pred[:, 1], seed_test_labels_cal,
                               'V_ATTA', model_idx)
            # AugTTA
            if 'AugTTA' in methods_to_train and seed_augtta_pred is not None:
                _save_method_csv(test_valid_ids, seed_augtta_pred[:, 1], seed_test_labels_cal,
                               'AugTTA', model_idx)
            # DUAL
            if 'DUAL' in methods_to_train and seed_dual_pred is not None:
                _save_method_csv(test_valid_ids, seed_dual_pred[:, 1], seed_dual_test_labels,
                               'DUAL', model_idx)
            # GPS
            if 'GPS' in methods_to_train and seed_gps_pred is not None:
                _save_method_csv(test_valid_ids, seed_gps_pred[:, 1], seed_test_gps_labels,
                               'GPS', model_idx)

            print(f"  Saved per-model test prediction CSVs for model {model_idx}")

            # =================================================================
            # Save per-model prediction CSVs (validation set)
            # =================================================================
            seed_val_preds = all_val_predictions[seed_idx]
            seed_val_labels_dict = all_val_labels[seed_idx]
            seed_val_formatted = format_for_tta(seed_val_preds, seed_val_labels_dict, selected_augmentations, baseline_aug=args.baseline_aug)
            seed_val_labels_cal = seed_val_formatted['labels']

            val_valid_ids = [iid for iid in seed_val_preds.keys()
                            if iid in seed_val_labels_dict and seed_val_labels_dict[iid] is not None]

            # Baseline (val)
            val_p0_pred = seed_val_formatted['p0'][:, :, 0]
            val_baseline_probs = val_p0_pred[:, 1]
            _save_method_csv(val_valid_ids, val_baseline_probs, seed_val_labels_cal,
                           'Baseline', model_idx, split='val')

            # Equal (val)
            val_P = seed_val_formatted['p']
            val_equal_probs1 = np.mean(val_P[:, 1, :], axis=1)
            _save_method_csv(val_valid_ids, val_equal_probs1, seed_val_labels_cal,
                           'Equal', model_idx, split='val')

            # Max (val)
            seed_val_formatted_max = format_for_gps_max(seed_val_preds, seed_val_labels_dict, selected_augmentations, baseline_aug=args.baseline_aug)
            val_max_pred = np.max(seed_val_formatted_max['p'], axis=2)
            _save_method_csv(val_valid_ids, val_max_pred[:, 1], seed_val_formatted_max['labels'],
                           'Max', model_idx, split='val')

            # V_ATTA (val)
            if 'V_ATTA' in methods_to_train and vatta_models_all_seeds and len(vatta_models_all_seeds) > seed_idx:
                seed_vatta_model_val = vatta_models_all_seeds[seed_idx]
                seed_vatta_calib_val = Calibration(seed_vatta_model_val, checkpoints=None, use_wandb=False, aug_names=None)
                seed_val_data_torch = {
                    'p0': torch.FloatTensor(seed_val_formatted['p0']),
                    'p': torch.FloatTensor(seed_val_formatted['p']),
                    'labels': torch.LongTensor(seed_val_formatted['labels'])
                }
                seed_vatta_model_val.eval()
                seed_vatta_val_pred, _ = seed_vatta_calib_val._test_epoch(0, seed_val_data_torch)
                seed_vatta_val_pred = np.array(seed_vatta_val_pred)
                _save_method_csv(val_valid_ids, seed_vatta_val_pred[:, 1], seed_val_labels_cal,
                               'V_ATTA', model_idx, split='val')

            # AugTTA (val)
            if 'AugTTA' in methods_to_train and augtta_models_all_seeds and len(augtta_models_all_seeds) > seed_idx:
                seed_augtta_model_val = augtta_models_all_seeds[seed_idx]
                seed_val_formatted_augtta = format_for_augtta(seed_val_preds, seed_val_labels_dict, selected_augmentations, baseline_aug=args.baseline_aug)
                augtta_device = next(seed_augtta_model_val.parameters()).device
                val_augtta_probs = torch.FloatTensor(seed_val_formatted_augtta['probs']).to(augtta_device)
                seed_augtta_model_val.eval()
                with torch.no_grad():
                    val_augtta_pred = seed_augtta_model_val(val_augtta_probs).cpu().numpy()
                _save_method_csv(val_valid_ids, val_augtta_pred[:, 1], seed_val_labels_cal,
                               'AugTTA', model_idx, split='val')

            # DUAL (val)
            if 'DUAL' in methods_to_train and dual_models_all_seeds and len(dual_models_all_seeds) > seed_idx:
                seed_dual_model_val = dual_models_all_seeds[seed_idx]
                seed_dual_calib_val = Calibration(seed_dual_model_val, checkpoints=None, use_wandb=False, aug_names=None)
                seed_val_formatted_dual = format_for_dual(seed_val_preds, seed_val_labels_dict, selected_augmentations, baseline_aug=args.baseline_aug)
                seed_val_data_dual = {
                    'p0': torch.FloatTensor(seed_val_formatted_dual['p0']),
                    'p': torch.FloatTensor(seed_val_formatted_dual['p']),
                    'labels': torch.LongTensor(seed_val_formatted_dual['labels'])
                }
                seed_dual_model_val.eval()
                seed_dual_val_pred, _ = seed_dual_calib_val._test_epoch(0, seed_val_data_dual)
                seed_dual_val_pred = np.array(seed_dual_val_pred)
                _save_method_csv(val_valid_ids, seed_dual_val_pred[:, 1], seed_val_labels_cal,
                               'DUAL', model_idx, split='val')

            # GPS (val)
            if 'GPS' in methods_to_train and seed_gps_pred is not None:
                seed_val_formatted_gps = format_for_gps_max(seed_val_preds, seed_val_labels_dict, selected_augmentations, baseline_aug=args.baseline_aug)
                val_gps_pred = apply_gps_policy(seed_val_formatted_gps['p'], gps_selected_indices)
                _save_method_csv(val_valid_ids, val_gps_pred[:, 1], seed_val_formatted_gps['labels'],
                               'GPS', model_idx, split='val')

            print(f"  Saved per-model validation prediction CSVs for model {model_idx}")

        # Compute mean ± std for all metrics
        baseline_auc = compute_metrics_mean_std(baseline_aucs)
        equal_weighted_auc = compute_metrics_mean_std(equal_aucs)
        max_test_auc = compute_metrics_mean_std(max_aucs)
        vatta_test_auc = compute_metrics_mean_std(vatta_aucs) if vatta_aucs else (None, None)
        augtta_test_auc = compute_metrics_mean_std(augtta_aucs) if augtta_aucs else (None, None)
        dual_test_auc = compute_metrics_mean_std(dual_aucs) if dual_aucs else (None, None)
        gps_test_auc = compute_metrics_mean_std(gps_aucs) if gps_aucs else (None, None)
        
        baseline_brier = compute_metrics_mean_std(baseline_briers)
        equal_weighted_brier = compute_metrics_mean_std(equal_briers)
        max_brier = compute_metrics_mean_std(max_briers)
        vatta_brier = compute_metrics_mean_std(vatta_briers) if vatta_briers else (None, None)
        augtta_brier = compute_metrics_mean_std(augtta_briers) if augtta_briers else (None, None)
        dual_brier = compute_metrics_mean_std(dual_briers) if dual_briers else (None, None)
        gps_brier = compute_metrics_mean_std(gps_briers) if gps_briers else (None, None)
        
        baseline_ece = compute_metrics_mean_std(baseline_eces)
        equal_weighted_ece = compute_metrics_mean_std(equal_eces)
        max_ece = compute_metrics_mean_std(max_eces)
        vatta_ece = compute_metrics_mean_std(vatta_eces) if vatta_eces else (None, None)
        augtta_ece = compute_metrics_mean_std(augtta_eces) if augtta_eces else (None, None)
        dual_ece = compute_metrics_mean_std(dual_eces) if dual_eces else (None, None)
        gps_ece = compute_metrics_mean_std(gps_eces) if gps_eces else (None, None)
        
        baseline_neg_ll = compute_metrics_mean_std(baseline_nlls)
        equal_weighted_neg_ll = compute_metrics_mean_std(equal_nlls)
        max_neg_ll = compute_metrics_mean_std(max_nlls)
        vatta_neg_ll = compute_metrics_mean_std(vatta_nlls) if vatta_nlls else (None, None)
        augtta_neg_ll = compute_metrics_mean_std(augtta_nlls) if augtta_nlls else (None, None)
        dual_neg_ll = compute_metrics_mean_std(dual_nlls) if dual_nlls else (None, None)
        gps_neg_ll = compute_metrics_mean_std(gps_nlls) if gps_nlls else (None, None)
        
        baseline_accuracy = compute_metrics_mean_std(baseline_accs)
        equal_weighted_accuracy = compute_metrics_mean_std(equal_accs)
        max_accuracy = compute_metrics_mean_std(max_accs)
        vatta_accuracy = compute_metrics_mean_std(vatta_accs) if vatta_accs else (None, None)
        augtta_accuracy = compute_metrics_mean_std(augtta_accs) if augtta_accs else (None, None)
        dual_accuracy = compute_metrics_mean_std(dual_accs) if dual_accs else (None, None)
        gps_accuracy = compute_metrics_mean_std(gps_accs) if gps_accs else (None, None)
        
        baseline_precision = compute_metrics_mean_std(baseline_precisions)
        equal_weighted_precision = compute_metrics_mean_std(equal_precisions)
        max_precision = compute_metrics_mean_std(max_precisions)
        vatta_precision = compute_metrics_mean_std(vatta_precisions) if vatta_precisions else (None, None)
        augtta_precision = compute_metrics_mean_std(augtta_precisions) if augtta_precisions else (None, None)
        dual_precision = compute_metrics_mean_std(dual_precisions) if dual_precisions else (None, None)
        gps_precision = compute_metrics_mean_std(gps_precisions) if gps_precisions else (None, None)
        
        baseline_recall = compute_metrics_mean_std(baseline_recalls)
        equal_weighted_recall = compute_metrics_mean_std(equal_recalls)
        max_recall = compute_metrics_mean_std(max_recalls)
        vatta_recall = compute_metrics_mean_std(vatta_recalls) if vatta_recalls else (None, None)
        augtta_recall = compute_metrics_mean_std(augtta_recalls) if augtta_recalls else (None, None)
        dual_recall = compute_metrics_mean_std(dual_recalls) if dual_recalls else (None, None)
        gps_recall = compute_metrics_mean_std(gps_recalls) if gps_recalls else (None, None)
        
        baseline_specificity = compute_metrics_mean_std(baseline_specificities)
        equal_weighted_specificity = compute_metrics_mean_std(equal_specificities)
        max_specificity = compute_metrics_mean_std(max_specificities)
        vatta_specificity = compute_metrics_mean_std(vatta_specificities) if vatta_specificities else (None, None)
        augtta_specificity = compute_metrics_mean_std(augtta_specificities) if augtta_specificities else (None, None)
        dual_specificity = compute_metrics_mean_std(dual_specificities) if dual_specificities else (None, None)
        gps_specificity = compute_metrics_mean_std(gps_specificities) if gps_specificities else (None, None)
        
        print(f"\nComputed mean ± std across {len(model_indices)} seeds")
        
        # ----------------------------------------------------------
        # Perform t-tests comparing each method against Baseline
        # NOTE: Each metric (AUC, Brier, ECE, NLL, Accuracy) is tested SEPARATELY
        # Bonferroni correction is applied per metric (for multiple methods within that metric)
        # ----------------------------------------------------------
        print("\n" + "="*220)
        print("T-TEST RESULTS: Each Method vs Baseline (Statistical Significance)")
        print("NOTE: Each metric is tested independently (separate t-tests per metric)")
        print("="*220)
        
        # Prepare metrics dictionaries for t-tests
        # Each metric will be tested separately
        metrics_for_ttest = {
            'AUC': {
                'Baseline': baseline_aucs,
                'Equal': equal_aucs,
                'Max': max_aucs,
                'V_ATTA': vatta_aucs if vatta_aucs else None,
                'AugTTA': augtta_aucs if augtta_aucs else None,
                'DUAL': dual_aucs if dual_aucs else None,
                'GPS': gps_aucs if gps_aucs else None
            },
            'Brier': {
                'Baseline': baseline_briers,
                'Equal': equal_briers,
                'Max': max_briers,
                'V_ATTA': vatta_briers if vatta_briers else None,
                'AugTTA': augtta_briers if augtta_briers else None,
                'DUAL': dual_briers if dual_briers else None,
                'GPS': gps_briers if gps_briers else None
            },
            'ECE': {
                'Baseline': baseline_eces,
                'Equal': equal_eces,
                'Max': max_eces,
                'V_ATTA': vatta_eces if vatta_eces else None,
                'AugTTA': augtta_eces if augtta_eces else None,
                'DUAL': dual_eces if dual_eces else None,
                'GPS': gps_eces if gps_eces else None
            },
            'NLL': {
                'Baseline': baseline_nlls,
                'Equal': equal_nlls,
                'Max': max_nlls,
                'V_ATTA': vatta_nlls if vatta_nlls else None,
                'AugTTA': augtta_nlls if augtta_nlls else None,
                'DUAL': dual_nlls if dual_nlls else None,
                'GPS': gps_nlls if gps_nlls else None
            },
            'Accuracy': {
                'Baseline': baseline_accs,
                'Equal': equal_accs,
                'Max': max_accs,
                'V_ATTA': vatta_accs if vatta_accs else None,
                'AugTTA': augtta_accs if augtta_accs else None,
                'DUAL': dual_accs if dual_accs else None,
                'GPS': gps_accs if gps_accs else None
            }
        }
        
        # Perform t-tests for each metric (comparing each method vs Baseline)
        all_ttest_results = {}
        for metric_name, method_metrics in metrics_for_ttest.items():
            ttest_results = baseline_ttest(method_metrics, metric_name, baseline_name='Baseline', alpha=0.05, bonferroni_correction=True)
            if ttest_results:
                all_ttest_results[metric_name] = ttest_results
        
        # Display t-test results
        # Each metric is displayed separately with its own t-test results
        if all_ttest_results:
            for metric_name, ttest_results in all_ttest_results.items():
                n_methods = len(ttest_results)
                corrected_alpha = 0.05 / n_methods if n_methods > 0 else 0.05
                print(f"\n{metric_name} vs Baseline - T-Tests (α=0.05, Bonferroni corrected to {corrected_alpha:.6f} for {n_methods} comparisons):")
                print("-" * 220)
                print(f"{'Method':<15} {'t-statistic':<15} {'p-value':<15} {'Better':<15} {'Significant':<15}")
                print("-" * 220)
                
                for method, (t_stat, p_value, significant, better_than_baseline) in sorted(ttest_results.items()):
                    sig_marker = "***" if significant else ""
                    better_marker = "Yes" if better_than_baseline else "No"
                    print(f"{method:<15} {t_stat:>14.4f} {p_value:>14.6f} {better_marker:<15} {sig_marker:<15}")
                
                # Count significant improvements
                n_sig_better = sum(1 for _, _, sig, better in ttest_results.values() if sig and better)
                n_sig_worse = sum(1 for _, _, sig, better in ttest_results.values() if sig and not better)
                n_total = len(ttest_results)
                print(f"\n  Significantly better than Baseline: {n_sig_better}/{n_total}")
                print(f"  Significantly worse than Baseline: {n_sig_worse}/{n_total}")
        else:
            print("\n  Not enough data for t-tests (need at least Baseline + 1 method with 2+ samples each)")
        
        print("="*220)
    
    # ----------------------------------------------------------
    # Print Large Comparison Table
    # ----------------------------------------------------------
    # Helper function to format metrics (show "NA" if None or mean ± std format)
    def fmt_metric(val):
        if val is None:
            return "NA"
        if isinstance(val, tuple):
            # val is (mean, std) tuple
            mean_val, std_val = val
            if mean_val is None or std_val is None:
                return "NA"
            return f"{mean_val:.4f} ± {std_val:.4f}"
        return f"{val:.4f}"
    
    print("\n" + "="*220)
    print(f"FINAL COMPARISON TABLE — Baseline vs Equal vs Max vs V_ATTA vs AugTTA vs DUAL vs GPS")
    if args.use_multiple_seeds:
        print(f"(Mean ± Std across {len(model_indices) if 'model_indices' in locals() else 3} seeds)")
    print("="*220)
    print(f"{'Metric':<15} {'Baseline':<20} {'Equal':<20} {'Max':<20} {'V_ATTA':<20} {'AugTTA':<20} {'DUAL':<20} {'GPS':<20}")
    print("-" * 220)

    print(f"{'AUC':<15} {fmt_metric(baseline_auc):<20} {fmt_metric(equal_weighted_auc):<20} {fmt_metric(max_test_auc):<20} {fmt_metric(vatta_test_auc):<20} {fmt_metric(augtta_test_auc):<20} {fmt_metric(dual_test_auc):<20} {fmt_metric(gps_test_auc):<20}")
    print(f"{'Brier':<15} {fmt_metric(baseline_brier):<20} {fmt_metric(equal_weighted_brier):<20} {fmt_metric(max_brier):<20} {fmt_metric(vatta_brier):<20} {fmt_metric(augtta_brier):<20} {fmt_metric(dual_brier):<20} {fmt_metric(gps_brier):<20}")
    print(f"{'ECE':<15} {fmt_metric(baseline_ece):<20} {fmt_metric(equal_weighted_ece):<20} {fmt_metric(max_ece):<20} {fmt_metric(vatta_ece):<20} {fmt_metric(augtta_ece):<20} {fmt_metric(dual_ece):<20} {fmt_metric(gps_ece):<20}")
    print(f"{'NLL':<15} {fmt_metric(baseline_neg_ll):<20} {fmt_metric(equal_weighted_neg_ll):<20} {fmt_metric(max_neg_ll):<20} {fmt_metric(vatta_neg_ll):<20} {fmt_metric(augtta_neg_ll):<20} {fmt_metric(dual_neg_ll):<20} {fmt_metric(gps_neg_ll):<20}")
    print(f"{'Accuracy':<15} {fmt_metric(baseline_accuracy):<20} {fmt_metric(equal_weighted_accuracy):<20} {fmt_metric(max_accuracy):<20} {fmt_metric(vatta_accuracy):<20} {fmt_metric(augtta_accuracy):<20} {fmt_metric(dual_accuracy):<20} {fmt_metric(gps_accuracy):<20}")
    print(f"{'Precision':<15} {fmt_metric(baseline_precision):<20} {fmt_metric(equal_weighted_precision):<20} {fmt_metric(max_precision):<20} {fmt_metric(vatta_precision):<20} {fmt_metric(augtta_precision):<20} {fmt_metric(dual_precision):<20} {fmt_metric(gps_precision):<20}")
    print(f"{'Recall':<15} {fmt_metric(baseline_recall):<20} {fmt_metric(equal_weighted_recall):<20} {fmt_metric(max_recall):<20} {fmt_metric(vatta_recall):<20} {fmt_metric(augtta_recall):<20} {fmt_metric(dual_recall):<20} {fmt_metric(gps_recall):<20}")
    print(f"{'Specificity':<15} {fmt_metric(baseline_specificity):<20} {fmt_metric(equal_weighted_specificity):<20} {fmt_metric(max_specificity):<20} {fmt_metric(vatta_specificity):<20} {fmt_metric(augtta_specificity):<20} {fmt_metric(dual_specificity):<20} {fmt_metric(gps_specificity):<20}")
    print("="*220 + "\n")

    # ----------------------------------------------------------
    # Log to wandb
    # ----------------------------------------------------------
    if args.use_wandb and wandb.run is not None:
        wandb.log({
            # AUC
            'final_auc/baseline': baseline_auc,
            'final_auc/equal': equal_weighted_auc,
            'final_auc/max': max_test_auc,
            'final_auc/V_ATTA': vatta_test_auc,
            'final_auc/AugTTA': augtta_test_auc,
            'final_auc/DUAL': dual_test_auc,
            'final_auc/GPS': gps_test_auc,

            # Brier
            'final_brier/baseline': baseline_brier,
            'final_brier/equal': equal_weighted_brier,
            'final_brier/max': max_brier,
            'final_brier/V_ATTA': vatta_brier,
            'final_brier/AugTTA': augtta_brier,
            'final_brier/DUAL': dual_brier,
            'final_brier/GPS': gps_brier,

            # ECE
            'final_ece/baseline': baseline_ece,
            'final_ece/equal': equal_weighted_ece,
            'final_ece/max': max_ece,
            'final_ece/V_ATTA': vatta_ece,
            'final_ece/AugTTA': augtta_ece,
            'final_ece/DUAL': dual_ece,
            'final_ece/GPS': gps_ece,


            # NLL
            'final_nll/baseline': baseline_neg_ll,
            'final_nll/equal': equal_weighted_neg_ll,
            'final_nll/max': max_neg_ll,
            'final_nll/V_ATTA': vatta_neg_ll,
            'final_nll/AugTTA': augtta_neg_ll,
            'final_nll/DUAL': dual_neg_ll,
            'final_nll/GPS': gps_neg_ll,

            # Accuracy
            'final_accuracy/baseline': baseline_accuracy,
            'final_accuracy/equal': equal_weighted_accuracy,
            'final_accuracy/max': max_accuracy,
            'final_accuracy/V_ATTA': vatta_accuracy,
            'final_accuracy/AugTTA': augtta_accuracy,
            'final_accuracy/DUAL': dual_accuracy,
            'final_accuracy/GPS': gps_accuracy,

            # Precision
            'final_precision/baseline': baseline_precision,
            'final_precision/equal': equal_weighted_precision,
            'final_precision/max': max_precision,
            'final_precision/V_ATTA': vatta_precision,
            'final_precision/AugTTA': augtta_precision,
            'final_precision/DUAL': dual_precision,
            'final_precision/GPS': gps_precision,

            # Recall (Sensitivity)
            'final_recall/baseline': baseline_recall,
            'final_recall/equal': equal_weighted_recall,
            'final_recall/max': max_recall,
            'final_recall/V_ATTA': vatta_recall,
            'final_recall/AugTTA': augtta_recall,
            'final_recall/DUAL': dual_recall,
            'final_recall/GPS': gps_recall,

            # Specificity
            'final_specificity/baseline': baseline_specificity,
            'final_specificity/equal': equal_weighted_specificity,
            'final_specificity/max': max_specificity,
            'final_specificity/V_ATTA': vatta_specificity,
            'final_specificity/AugTTA': augtta_specificity,
            'final_specificity/DUAL': dual_specificity,
            'final_specificity/GPS': gps_specificity,
        })

    # ----------------------------------------------------------
    # Export final results to CSV
    # ----------------------------------------------------------
    print("\n" + "="*80)
    print("Exporting results to CSV files")
    print("="*80)
    
    # Helper functions to extract mean and std from tuple (mean, std) or return value directly
    def extract_mean(val):
        if val is None:
            return None
        if isinstance(val, tuple):
            mean_val, std_val = val
            return mean_val if mean_val is not None else None
        return val
    
    def extract_std(val):
        if val is None:
            return None
        if isinstance(val, tuple):
            mean_val, std_val = val
            return std_val if std_val is not None else None
        return None  # Single value has no std
    
    # Export final results CSV
    results_csv_path = os.path.join(args.output_dir, f'final_results_{aug_hash}.csv')
    results_data = {
        'Method': ['Baseline', 'Equal', 'Max', 'V_ATTA', 'AugTTA', 'DUAL', 'GPS'],
        'AUC_mean': [
            extract_mean(baseline_auc),
            extract_mean(equal_weighted_auc),
            extract_mean(max_test_auc),
            extract_mean(vatta_test_auc),
            extract_mean(augtta_test_auc),
            extract_mean(dual_test_auc),
            extract_mean(gps_test_auc)
        ],
        'AUC_std': [
            extract_std(baseline_auc),
            extract_std(equal_weighted_auc),
            extract_std(max_test_auc),
            extract_std(vatta_test_auc),
            extract_std(augtta_test_auc),
            extract_std(dual_test_auc),
            extract_std(gps_test_auc)
        ],
        'Brier_mean': [
            extract_mean(baseline_brier),
            extract_mean(equal_weighted_brier),
            extract_mean(max_brier),
            extract_mean(vatta_brier),
            extract_mean(augtta_brier),
            extract_mean(dual_brier),
            extract_mean(gps_brier)
        ],
        'Brier_std': [
            extract_std(baseline_brier),
            extract_std(equal_weighted_brier),
            extract_std(max_brier),
            extract_std(vatta_brier),
            extract_std(augtta_brier),
            extract_std(dual_brier),
            extract_std(gps_brier)
        ],
        'ECE_mean': [
            extract_mean(baseline_ece),
            extract_mean(equal_weighted_ece),
            extract_mean(max_ece),
            extract_mean(vatta_ece),
            extract_mean(augtta_ece),
            extract_mean(dual_ece),
            extract_mean(gps_ece)
        ],
        'ECE_std': [
            extract_std(baseline_ece),
            extract_std(equal_weighted_ece),
            extract_std(max_ece),
            extract_std(vatta_ece),
            extract_std(augtta_ece),
            extract_std(dual_ece),
            extract_std(gps_ece)
        ],
        'NLL_mean': [
            extract_mean(baseline_neg_ll),
            extract_mean(equal_weighted_neg_ll),
            extract_mean(max_neg_ll),
            extract_mean(vatta_neg_ll),
            extract_mean(augtta_neg_ll),
            extract_mean(dual_neg_ll),
            extract_mean(gps_neg_ll)
        ],
        'NLL_std': [
            extract_std(baseline_neg_ll),
            extract_std(equal_weighted_neg_ll),
            extract_std(max_neg_ll),
            extract_std(vatta_neg_ll),
            extract_std(augtta_neg_ll),
            extract_std(dual_neg_ll),
            extract_std(gps_neg_ll)
        ],
        'Accuracy_mean': [
            extract_mean(baseline_accuracy),
            extract_mean(equal_weighted_accuracy),
            extract_mean(max_accuracy),
            extract_mean(vatta_accuracy),
            extract_mean(augtta_accuracy),
            extract_mean(dual_accuracy),
            extract_mean(gps_accuracy)
        ],
        'Accuracy_std': [
            extract_std(baseline_accuracy),
            extract_std(equal_weighted_accuracy),
            extract_std(max_accuracy),
            extract_std(vatta_accuracy),
            extract_std(augtta_accuracy),
            extract_std(dual_accuracy),
            extract_std(gps_accuracy)
        ],
        'Precision_mean': [
            extract_mean(baseline_precision),
            extract_mean(equal_weighted_precision),
            extract_mean(max_precision),
            extract_mean(vatta_precision),
            extract_mean(augtta_precision),
            extract_mean(dual_precision),
            extract_mean(gps_precision)
        ],
        'Precision_std': [
            extract_std(baseline_precision),
            extract_std(equal_weighted_precision),
            extract_std(max_precision),
            extract_std(vatta_precision),
            extract_std(augtta_precision),
            extract_std(dual_precision),
            extract_std(gps_precision)
        ],
        'Recall_mean': [
            extract_mean(baseline_recall),
            extract_mean(equal_weighted_recall),
            extract_mean(max_recall),
            extract_mean(vatta_recall),
            extract_mean(augtta_recall),
            extract_mean(dual_recall),
            extract_mean(gps_recall)
        ],
        'Recall_std': [
            extract_std(baseline_recall),
            extract_std(equal_weighted_recall),
            extract_std(max_recall),
            extract_std(vatta_recall),
            extract_std(augtta_recall),
            extract_std(dual_recall),
            extract_std(gps_recall)
        ],
        'Specificity_mean': [
            extract_mean(baseline_specificity),
            extract_mean(equal_weighted_specificity),
            extract_mean(max_specificity),
            extract_mean(vatta_specificity),
            extract_mean(augtta_specificity),
            extract_mean(dual_specificity),
            extract_mean(gps_specificity)
        ],
        'Specificity_std': [
            extract_std(baseline_specificity),
            extract_std(equal_weighted_specificity),
            extract_std(max_specificity),
            extract_std(vatta_specificity),
            extract_std(augtta_specificity),
            extract_std(dual_specificity),
            extract_std(gps_specificity)
        ]
    }
    
    results_df = pd.DataFrame(results_data)
    results_df.to_csv(results_csv_path, index=False)
    print(f"✓ Exported final results to {results_csv_path}")

    # Export t-test results to CSV if available
    if all_ttest_results:
        ttest_csv_path = os.path.join(args.output_dir, f'ttest_results_vs_baseline_{aug_hash}.csv')
        ttest_rows = []
        
        for metric_name, ttest_results in all_ttest_results.items():
            for method, (t_stat, p_value, significant, better_than_baseline) in sorted(ttest_results.items()):
                ttest_rows.append({
                    'Metric': metric_name,
                    'Method': method,
                    'Baseline': 'Baseline',
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'better_than_baseline': better_than_baseline,
                    'significant': significant
                })
        
        if ttest_rows:
            ttest_df = pd.DataFrame(ttest_rows)
            ttest_df.to_csv(ttest_csv_path, index=False)
            print(f"✓ Exported t-test results (vs Baseline) to {ttest_csv_path}")

    print("All results saved and logged. Done! 🚀")

if __name__ == "__main__":
    main()
