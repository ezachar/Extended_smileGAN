from __future__ import annotations

import os
import numpy as np
from scipy.stats import t as student_t
from statsmodels.stats.multitest import fdrcorrection

from util_functions import create_cluster_lists, create_pt_covariate_lists, create_cn_covariate_list, cov2design, residualize_in_mask

from SmileGAN_3D.custom_smileGAN.image_dataloader import Load_numpy_batch
from SmileGAN_3D.custom_smileGAN.custom_utils import split_files_by_diagnosis, lsort


def build_mask_from_reference(
    X_ref: np.ndarray,
    method: str = "fraction_of_max",
    thr: float = 0.10,
    percentile: float = 20.0,
) -> np.ndarray:
    """
    Build a boolean brain/GM-ish mask from a reference group (CN).

    Args:
        X_ref: np.ndarray
            Shape (N, 1, X, Y, Z). Reference group images (CN).
        method: str
            "fraction_of_max" (default) or "percentile".
        thr: float
            If method="fraction_of_max": threshold = thr * max(mean_ref).
            Example thr=0.10 means keep voxels > 10% of max mean.
        percentile: float
            If method="percentile": threshold = percentile(mean_ref).

    Returns:
        mask: np.ndarray (bool)
            Shape (X, Y, Z). True where we will run voxel-wise tests.

    Notes:
        Why you need a mask:
          - background voxels are ~0 in GM maps and will produce nonsense statistics
          - multiple comparisons becomes worse if you test the entire cube
    """
    if X_ref.ndim != 5 or X_ref.shape[1] != 1:
        raise ValueError(f"X_ref must have shape (N, 1, X, Y, Z). Got {X_ref.shape}")

    mean_ref = X_ref.mean(axis=0)[0]  # (X,Y,Z)

    if method == "fraction_of_max":
        t = float(thr) * float(mean_ref.max())
    elif method == "percentile":
        t = float(np.percentile(mean_ref, percentile))
    else:
        raise ValueError("method must be 'fraction_of_max' or 'percentile'")

    mask = mean_ref > t
    return mask

def welch_ttest_and_effects(
    X_a: np.ndarray,
    X_b: np.ndarray,
    mask: np.ndarray,
    eps: float = 1e-8,
):
    """
    Vectorized voxel-wise Welch's t-test (unequal variances) on masked voxels.

    Args:
      X_a: np.ndarray = subtype (cluster)
      X_b: np.ndarray = CN
      mask: np.ndarray (from CN)
      eps: float = 1e-8

    Returns:
      t_map: np.ndarray (X,Y,Z) signed t-statistic per voxel
      p_map: np.ndarray (X,Y,Z) two-sided p-values
      d_map: np.ndarray (X,Y,Z) Cohen's d (pooled SD version; useful effect size)
      mean_diff_map: np.ndarray (X,Y,Z) raw intensity difference (mean(A) - mean(B))

    Notes:
      - Welch test is safer than equal-variance t-test.
      - p_map alone can be misleading with large N; d_map helps interpret magnitude.
    """
    if X_a.ndim != 5 or X_b.ndim != 5:
        raise ValueError("Inputs must have shape (N, 1, X, Y, Z).")
    if X_a.shape[1] != 1 or X_b.shape[1] != 1:
        raise ValueError("Channel dim must be 1.")
    if X_a.shape[2:] != X_b.shape[2:]:
        raise ValueError("A and B must have the same spatial shape.")
    if mask.shape != X_a.shape[2:]:
        raise ValueError("Mask must match spatial shape (X,Y,Z).")

    # Drop channel and reshape to (N, V)
    A = X_a[:, 0].astype(np.float32)  # (Na, X,Y,Z)
    B = X_b[:, 0].astype(np.float32)  # (Nb, X,Y,Z)

    X, Y, Z = A.shape[1:]
    V = X * Y * Z

    A2 = A.reshape(A.shape[0], V)
    B2 = B.reshape(B.shape[0], V)

    mask_flat = mask.reshape(V).astype(bool)

    # Slice only masked voxels (Vm)
    A_m = A2[:, mask_flat]  # (Na, Vm)
    B_m = B2[:, mask_flat]  # (Nb, Vm)

    n1 = A_m.shape[0]
    n2 = B_m.shape[0]

    # Means and variances per voxel
    m1 = A_m.mean(axis=0)
    m2 = B_m.mean(axis=0)
    v1 = A_m.var(axis=0, ddof=1)
    v2 = B_m.var(axis=0, ddof=1)

    mean_diff = m1 - m2

    # Welch t-statistic
    denom = np.sqrt(v1 / n1 + v2 / n2) + eps
    tvals = mean_diff / denom

    # Welch-Satterthwaite degrees of freedom
    num = (v1 / n1 + v2 / n2) ** 2
    den = (v1**2) / ((n1**2) * (n1 - 1) + eps) + (v2**2) / ((n2**2) * (n2 - 1) + eps)
    df = num / (den + eps)

    # Two-sided p-values
    pvals = 2.0 * student_t.sf(np.abs(tvals), df)

    # Cohen's d (pooled SD) — not “Welch d”, but still very interpretable for magnitude
    pooled = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2) + eps)
    dvals = mean_diff / (pooled + eps)

    # Reinsert into full-volume maps
    t_map = np.zeros(V, dtype=np.float32)
    p_map = np.ones(V, dtype=np.float32)
    d_map = np.zeros(V, dtype=np.float32)
    md_map = np.zeros(V, dtype=np.float32)

    t_map[mask_flat] = tvals.astype(np.float32)
    p_map[mask_flat] = pvals.astype(np.float32)
    d_map[mask_flat] = dvals.astype(np.float32)
    md_map[mask_flat] = mean_diff.astype(np.float32)

    return (
        t_map.reshape(X, Y, Z),
        p_map.reshape(X, Y, Z),
        d_map.reshape(X, Y, Z),
        md_map.reshape(X, Y, Z),
    )

def fdr_bh(p_map: np.ndarray, mask: np.ndarray, q: float = 0.05):
    """
    Benjamini-Hochberg FDR correction inside the mask.

    Args:
        p_map: np.ndarray (X, Y, Z)
            3D array of raw (uncorrected) p-values. Values outside the mask are typically set to 1.
        mask: np.ndarray (X, Y, Z)
            Boolean 3D mask indicating which voxels are tested.
            True  -> voxel is included in multiple-comparison correction
            False -> voxel is ignored
        q: float, optional (default = 0.05)
            Desired false discovery rate.
            q = 0.05 means:
            "Among all voxels declared significant, expect ~5% to be false positives."
    Returns:
      q_map: np.ndarray (X, Y, Z)
        Only meaningful inside the mask; outside-mask values are set to 1.
      sig_map: np.ndarray (X, Y, Z)
        Boolean 3D array indicating statistical significance after FDR.
        True  -> voxel is significant (q_value <= q)
        False -> voxel is not significant
    """
    if p_map.shape != mask.shape:
        raise ValueError("p_map and mask must have same shape.")

    p_flat = p_map.reshape(-1)
    m_flat = mask.reshape(-1).astype(bool)

    p_in = p_flat[m_flat]
    reject, qvals = fdrcorrection(p_in, alpha=q, method="indep")

    q_flat = np.ones_like(p_flat, dtype=np.float32)
    q_flat[m_flat] = qvals.astype(np.float32)

    sig_flat = np.zeros_like(p_flat, dtype=bool)
    sig_flat[m_flat] = reject

    X, Y, Z = p_map.shape
    return q_flat.reshape(X, Y, Z), sig_flat.reshape(X, Y, Z)


def cn_vs_subtypes_voxelwise(
    X_cn: np.ndarray,
    subtype_sets: dict,
    mask: np.ndarray = None,
    covariates: dict = None, # dict keys cn_cov & clusters_cov, (N_cn, 2) and {name: (N_k, 2)} respectively
    mask_method: str = "fraction_of_max",
    mask_thr: float = 0.10,
    fdr_q: float = 0.05,
):
    """
    Run CN vs each subtype voxel-wise Welch t-tests + FDR.

    Args:
        X_cn: np.ndarray
            (N_cn, 1, X, Y, Z)
        subtype_sets: dict
            {"k0": X_k0, "k1": X_k1, ...}, each (N_k, 1, X, Y, Z)
        mask: np.ndarray or None
            Optional (X,Y,Z) boolean mask. If None, built from CN.
        mask_method, mask_thr: float (check def build_mask_from_reference)
        fdr_q : float
            FDR threshold (q < 0.05 typical)

    Returns:
        mask : np.ndarray
        results : dict
            results[name] = dict with keys:
              t, p, q, sig, d, mean_diff, summary
    """
    if mask is None:
        mask = build_mask_from_reference(
            X_cn, method=mask_method, thr=mask_thr
        )

    results = {}
    for name, X_k in subtype_sets.items():
        # Covariate correction
        if covariates:
            if name not in covariates["clusters_cov"]:
                raise ValueError(f"Missing cov_subtypes[{name!r}]")
            cov_sub = np.asarray(covariates["clusters_cov"][name])
            if cov_sub.shape[0] != X_k.shape[0]:
                raise ValueError(f"cov_subtypes[{name!r}] must align with X_k (same N).")

            X_all = np.concatenate([X_cn, X_k], axis=0)
            cov_all = np.concatenate([covariates["cn_cov"], cov_sub], axis=0)

            C_all = cov2design(cov_all)  # [1, age_z, sex]
            X_all_res = residualize_in_mask(X_all, C_all, mask)

            X_cn_use = X_all_res[: X_cn.shape[0]]
            X_k_use = X_all_res[X_cn.shape[0]:]
        else:
            X_cn_use = X_cn
            X_k_use = X_k


        t_map, p_map, d_map, md_map = welch_ttest_and_effects(X_k_use, X_cn_use, mask)
        q_map, sig_map = fdr_bh(p_map, mask, q=fdr_q)

        # Useful summary stats
        sig_vox = int(sig_map.sum())
        vm = int(mask.sum())
        frac_sig = sig_vox / max(vm, 1)

        # Effect size among significant voxels (if any)
        if sig_vox > 0:
            d_sig = d_map[sig_map]
            md_sig = md_map[sig_map]
            summary = {
                "n_subtype": int(X_k.shape[0]),
                "n_cn": int(X_cn.shape[0]),
                "mask_voxels": vm,
                "sig_voxels": sig_vox,
                "sig_fraction_in_mask": float(frac_sig),
                "d_median_sig": float(np.median(d_sig)),
                "d_p95_abs_sig": float(np.percentile(np.abs(d_sig), 95)),
                "mean_diff_median_sig": float(np.median(md_sig)),
            }
        else:
            summary = {
                "n_subtype": int(X_k.shape[0]),
                "n_cn": int(X_cn.shape[0]),
                "mask_voxels": vm,
                "sig_voxels": sig_vox,
                "sig_fraction_in_mask": float(frac_sig),
                "d_median_sig": None,
                "d_p95_abs_sig": None,
                "mean_diff_median_sig": None,
            }

        results[name] = {
            "t": t_map,
            "p": p_map,
            "q": q_map,
            "sig": sig_map,
            "d": d_map,
            "mean_diff": md_map,
            "summary": summary,
        }

    return mask, results


