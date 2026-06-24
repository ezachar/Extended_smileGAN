from __future__ import annotations
from typing import Any, Dict, Optional
import textwrap
import numpy as np
import pandas as pd
from SmileGAN_3D.custom_smileGAN.image_dataloader import Load_numpy_batch


"""
Για κάθε voxel εφαρμόστηκε γραμμική παλινδρόμηση (OLS) ως προς ηλικία και φύλο, 
χρησιμοποιώντας όλα τα subjects της εκάστοτε σύγκρισης. 
Τα residuals της παλινδρόμησης χρησιμοποιήθηκαν ως covariate-adjusted voxel intensities, 
πάνω στα οποία πραγματοποιήθηκε voxel-wise Welch t-test με FDR διόρθωση.
"""

"""
Για κάθε voxel, οι τιμές όλων των subjects παλινδρομήθηκαν ως προς ηλικία και φύλο μέσω OLS. 
Το προβλεπόμενο μέρος αφαιρέθηκε, και τα residuals χρησιμοποιήθηκαν ως covariate-adjusted voxel intensities. Η πράξη υλοποιείται μέσω matrix multiplication (@), 
που αντιστοιχεί στον κλασικό τύπο (CT * C)^−1 * CT * y.
"""

def get_cluster_counts(csv_path):
    """
    Returns the number of subjects assigned to each cluster.

    Args:
        csv_path : str
            Path to clustering_result.csv file.

    Returns:
        dict: Dictionary with cluster labels and counts.
    """

    df = pd.read_csv(csv_path)

    counts = df["cluster_label"].value_counts().sort_index()

    return counts.to_dict()

def clustering_confidence(csv_path):
    df = pd.read_csv(csv_path)

    probs = df[["p1","p2","p3","p4"]].values
    confidence = np.max(probs, axis=1)

    return confidence.mean(), confidence.std()

def clustering_entropy(csv_path):
    df = pd.read_csv(csv_path)

    probs = df[["p1","p2","p3","p4"]].values
    probs = np.clip(probs, 1e-8, 1)

    entropy = -np.sum(probs * np.log(probs), axis=1)

    return entropy.mean()

def cov2design(cov: np.ndarray) -> np.ndarray:
    """
    cov: (N,2) with columns [sex, age] -> C: (N,3) with [1, z(age), sex]
    """
    cov = np.asarray(cov)
    if cov.ndim != 2 or cov.shape[1] < 2:
        raise ValueError(f"cov must be (N,2+) but got {cov.shape}")

    sex = cov[:, 0].astype(np.float32).reshape(-1)
    age = cov[:, 1].astype(np.float32).reshape(-1)

    age = (age - age.mean()) / (age.std() + 1e-8)  # z-score for stability
    return np.stack([np.ones_like(age), age, sex], axis=1).astype(np.float32)


def residualize_in_mask(X: np.ndarray, C: np.ndarray, mask: np.ndarray, chunk_size: int = 50_000) -> np.ndarray:
    """
    Regress out covariates C from voxel data X inside mask, returning residualized X.

    X: (N,1,X,Y,Z), C: (N,p), mask: (X,Y,Z)
    """
    if X.ndim != 5 or X.shape[1] != 1:
        raise ValueError(f"X must be (N,1,X,Y,Z), got {X.shape}")
    if C.shape[0] != X.shape[0]:
        raise ValueError(f"C rows {C.shape[0]} must match N={X.shape[0]}")
    if mask.shape != X.shape[2:]:
        raise ValueError("mask shape must match X spatial shape")

    N = X.shape[0]
    V = int(np.prod(mask.shape))

    Xf = X[:, 0].astype(np.float32).reshape(N, V)
    mflat = mask.reshape(V).astype(bool)
    idx = np.where(mflat)[0]

    P = np.linalg.pinv(C.T @ C) @ C.T  # (p,N)

    Xres = Xf.copy()
    for start in range(0, idx.size, chunk_size):
        j = idx[start:start + chunk_size]
        Y = Xf[:, j]
        B = P @ Y
        Xres[:, j] = Y - (C @ B)

    X_out = X.copy().astype(np.float32)
    X_out[:, 0] = Xres.reshape(N, *mask.shape)
    return X_out



def create_cn_covariate_list(covariate_data_path: str) -> np.ndarray:
    """
    Returns the cn np.ndarray covariate data

    Args:
        covariate_data_path: str

    Returns:
        np.ndarray (x, y) -> Shape (295, 2)
    """
    covariate_data = pd.read_csv(covariate_data_path)
    return covariate_data.loc[covariate_data['diagnosis'] == -1].drop(['participant_id', 'diagnosis'], axis=1).values


def create_pt_covariate_lists(nclusters: int, covariate_data_path: str, cluster_results_path: str) -> dict[int: np.ndarray]:
    """
    Build per-cluster covariate arrays (e.g., sex, age) for the participants that
    are included in the clustering results.

    Args:
        nclusters : int
            Number of clusters. The function will return keys 0..nclusters-1 and will
            select rows where cluster_label == (k+1).

        covariate_data_path : str
            Path to the covariates CSV file.

        cluster_results_path : str
            Path to the clustering results CSV file.
    Returns:
        Dictionary mapping cluster index k (0-based) to an array of covariates for
        that cluster with shape (N_k, 2). The columns correspond to ["sex", "age"].
        Example:
            {
                0: array([[sex, age], [sex, age], ...])  # cluster_label == 1
                1: array([[sex, age], ...])              # cluster_label == 2
                ...
            }
    """
    covariate_data = pd.read_csv(covariate_data_path)
    pt_covariate_data = covariate_data.loc[covariate_data['diagnosis'] == 1].drop(['participant_id', 'diagnosis'], axis=1).values

    cluster_results = pd.read_csv(cluster_results_path)
    cluster_results[["sex", "age"]] = pt_covariate_data

    return {
        k: cluster_results.loc[cluster_results["cluster_label"] == k+1, ["sex", "age"]].to_numpy()
        for k in range(nclusters)
    }


def create_covariates(nclusters: int, covariate_data_path: str, cluster_results_path: str) -> dict:
    return {
        "cn_cov": create_cn_covariate_list(covariate_data_path),
        "clusters_cov": create_pt_covariate_lists(nclusters, covariate_data_path, cluster_results_path)
    }



def create_cluster_lists(nclusters: int, cluster_results_path: str, PT_list: list) -> dict[int: list]:
    """
    Returns dict containing lists of images per cluster, example:
        {
            0: [ ], cluster 1
            1: [ ], cluster 2 ...
            n: [ ], cluster n+1
        }
    """
    cluster_results = pd.read_csv(cluster_results_path)
    cluster_results["images"] = PT_list

    return {
        k: cluster_results.loc[cluster_results["cluster_label"] == k+1, "images"].tolist()
        for k in range(nclusters)
    }


def load_cluster_batches(dataset_path: str, cluster_results: dict[int: list]):
    """
    Returns dict containing sets of loaded images per cluster, example:
        {
            0: (n_subjects, 1, 80, 96, 80), cluster 1
            1: (n_subjects, 1, 80, 96, 80), cluster 2 ...
            n: (n_subjects, 1, 80, 96, 80), cluster n+1
        }
    """
    return {
        k: Load_numpy_batch(dataset_path, cluster_results[k], 25)
        for k in range(len(cluster_results))
    }


def interpret_clustering_from_summaries(
    results: Dict[Any, dict],
    fdr_q: float = 0.05,
    extent_bins: tuple = (0.005, 0.02, 0.07),
    d_bins: tuple = (0.3, 0.6),
) -> Dict[Any, dict]:
    """
    Turn `cn_vs_subtypes_voxelwise(...)->results` into structured, self-explanatory
    interpretation objects per subtype, using ONLY `results[subtype]["summary"]`.

    Each returned entry is a dict of metrics; each metric includes:
      - value: the numeric/boolean value (or None)
      - meaning: what it means in this context
      - why_it_matters: why you should care / how to interpret it

    Parameters
    ----------
    results:
        Dict keyed by subtype name/id (e.g., 0,1,2,3 or "k0"...).
        Each value must contain a "summary" key produced by `cn_vs_subtypes_voxelwise`.

    fdr_q:
        The FDR threshold used when producing `sig` in `cn_vs_subtypes_voxelwise`.
        (Included here for context in the descriptions.)

    extent_bins:
        Fraction-of-mask cutoffs used to label spatial extent:
          < b0: "very focal"
          < b1: "focal"
          < b2: "moderately widespread"
          else: "widespread"

    d_bins:
        |d| cutoffs used to label typical effect magnitude:
          < b0: "weak"
          < b1: "moderate"
          else: "strong"

    Returns
    -------
    report:
        Dict keyed by subtype, where report[subtype] is a dict of metric entries.
    """
    def _extent_label(frac: float) -> str:
        b0, b1, b2 = extent_bins
        if frac < b0:
            return "very focal"
        if frac < b1:
            return "focal"
        if frac < b2:
            return "moderately widespread"
        return "widespread"

    def _strength_label(d_med: float) -> str:
        b0, b1 = d_bins
        a = abs(d_med)
        if a < b0:
            return "weak"
        if a < b1:
            return "moderate"
        return "strong"

    out: Dict[Any, dict] = {}

    for subtype, r in results.items():
        if "summary" not in r:
            raise KeyError(f"results[{subtype!r}] missing 'summary'")

        s = r["summary"]
        n_sub = int(s["n_subtype"])
        n_cn = int(s["n_cn"])
        vm = int(s["mask_voxels"])
        sig_vox = int(s["sig_voxels"])
        frac = float(s["sig_fraction_in_mask"])

        # Optional values (may be None when sig_vox == 0)
        d_med: Optional[float] = s.get("d_median_sig", None)
        d_p95: Optional[float] = s.get("d_p95_abs_sig", None)
        md_med: Optional[float] = s.get("mean_diff_median_sig", None)

        # Labels only if significant
        extent_label = _extent_label(frac) if sig_vox > 0 else None
        strength_label = _strength_label(float(d_med)) if (sig_vox > 0 and d_med is not None) else None
        direction_label = (
            "decrease vs CN" if (sig_vox > 0 and md_med is not None and md_med < 0) else
            "increase vs CN" if (sig_vox > 0 and md_med is not None and md_med > 0) else
            None
        )

        status = "CN-like" if sig_vox == 0 else "Distinct from CN"

        out[subtype] = {
            "status": {
                "value": status,
                "meaning": (
                    "Whether any voxels survive FDR correction in this subtype vs CN comparison."
                ),
                "why_it_matters": (
                    "If 'CN-like', voxel-wise differences are not reliable under multiple-comparison control; "
                    "if 'Distinct from CN', there is at least one spatial region showing a reliable group difference."
                ),
            },
            "n_subtype": {
                "value": n_sub,
                "meaning": "Number of subjects in the subtype group used in the voxel-wise test.",
                "why_it_matters": (
                    "Larger subtype sample sizes increase precision (smaller standard error) and power to detect differences."
                ),
            },
            "n_cn": {
                "value": n_cn,
                "meaning": "Number of cognitively normal (CN) subjects used in the voxel-wise test.",
                "why_it_matters": (
                    "Larger CN sample sizes improve precision of the CN mean and variance estimates at each voxel."
                ),
            },
            "mask_voxels": {
                "value": vm,
                "meaning": "Number of voxels included in the analysis mask (tested voxels).",
                "why_it_matters": (
                    "Defines the search space for voxel-wise inference; FDR correction is applied across these voxels."
                ),
            },
            "fdr_q_threshold": {
                "value": float(fdr_q),
                "meaning": "Target false discovery rate threshold used to define significant voxels.",
                "why_it_matters": (
                    f"At q<={fdr_q}, among voxels declared significant, the expected proportion of false positives is ~{fdr_q:.0%}."
                ),
            },
            "sig_voxels": {
                "value": sig_vox,
                "meaning": "Count of voxels that survive FDR correction (q <= threshold) inside the mask.",
                "why_it_matters": (
                    "Measures how much of the brain shows statistically reliable differences from CN for this subtype."
                ),
            },
            "sig_fraction_in_mask": {
                "value": frac,
                "meaning": "Fraction of mask voxels that are FDR-significant (sig_voxels / mask_voxels).",
                "why_it_matters": (
                    "A normalized measure of spatial extent, comparable across subtypes even if mask sizes differ."
                ),
            },
            "extent_label": {
                "value": extent_label,
                "meaning": (
                    "Qualitative label describing how spatially extensive the significant pattern is "
                    f"(based on sig_fraction_in_mask and bins={extent_bins})."
                ) if sig_vox > 0 else "No extent label because there are no significant voxels.",
                "why_it_matters": (
                    "Helps communicate whether the subtype differs from CN in a small localized region (focal) "
                    "or across large portions of the brain (widespread)."
                ),
            },
            "d_median_sig": {
                "value": None if sig_vox == 0 else (None if d_med is None else float(d_med)),
                "meaning": (
                    "Median Cohen’s d across significant voxels only. "
                    "Cohen’s d is a standardized effect size: (mean_subtype - mean_CN) / pooled_SD."
                ) if sig_vox > 0 else "Not defined because there are no significant voxels.",
                "why_it_matters": (
                    "Quantifies typical practical magnitude of subtype-vs-CN differences, in SD units. "
                    "Unlike p/q, d is less dependent on sample size."
                ),
            },
            "d_p95_abs_sig": {
                "value": None if sig_vox == 0 else (None if d_p95 is None else float(d_p95)),
                "meaning": (
                    "95th percentile of |Cohen’s d| within significant voxels. "
                    "Represents the stronger tail of effects."
                ) if sig_vox > 0 else "Not defined because there are no significant voxels.",
                "why_it_matters": (
                    "Shows whether a subtype has a subset of very strong regional effects even if the median effect is modest."
                ),
            },
            "effect_strength_label": {
                "value": strength_label,
                "meaning": (
                    "Qualitative label for typical effect magnitude based on |d_median_sig| "
                    f"(bins={d_bins}: weak/moderate/strong)."
                ) if sig_vox > 0 else "No strength label because there are no significant voxels.",
                "why_it_matters": (
                    "Helps quickly distinguish subtypes with subtle but reliable differences from those with strong deviations."
                ),
            },
            "mean_diff_median_sig": {
                "value": None if sig_vox == 0 else (None if md_med is None else float(md_med)),
                "meaning": (
                    "Median raw difference (mean_subtype - mean_CN) across significant voxels, in original image units."
                ) if sig_vox > 0 else "Not defined because there are no significant voxels.",
                "why_it_matters": (
                    "Gives the direction and scale of differences in the native units of your maps (often more interpretable than d)."
                ),
            },
            "direction_label": {
                "value": direction_label,
                "meaning": (
                    "Whether the median raw difference in significant voxels indicates the subtype is typically "
                    "lower or higher than CN."
                ) if sig_vox > 0 else "No direction label because there are no significant voxels.",
                "why_it_matters": (
                    "Lets you summarize whether the subtype pattern is characterized by decreases or increases relative to controls."
                ),
            },
        }

    return out


def print_subtype_report(
    results: Dict[Any, dict],
    subtype_key: Any,
    fdr_q: float = 0.05,
    include_why: bool = True,
    max_width: int = 110,
) -> None:
    """
    Pretty-print all interpretation fields for one subtype.

    Parameters
    ----------
    results:
        The `results` dict returned by `cn_vs_subtypes_voxelwise`.

    subtype_key:
        The key of the subtype to print (e.g., 0 or "k0").
        Note: In your setup, `results.keys()` are the subtype identifiers.

    fdr_q:
        FDR threshold used for context in the report.

    include_why:
        If True, prints "why_it_matters" lines as well.

    max_width:
        Soft line width for wrapping long text.
    """
    if subtype_key not in results:
        raise KeyError(f"Subtype {subtype_key!r} not found. Available: {list(results.keys())}")

    rep = interpret_clustering_from_summaries(results, fdr_q=fdr_q)[subtype_key]

    def _wrap(s: str) -> str:
        return "\n".join(textwrap.wrap(str(s), width=max_width))

    print("\n" + "=" * max_width)
    print(f"Subtype report: {subtype_key!r}")
    print("=" * max_width)

    # Print in a stable, logical order
    ordered_keys = [
        "status",
        "n_subtype",
        "n_cn",
        "mask_voxels",
        "fdr_q_threshold",
        "sig_voxels",
        "sig_fraction_in_mask",
        "extent_label",
        "d_median_sig",
        "d_p95_abs_sig",
        "effect_strength_label",
        "mean_diff_median_sig",
        "direction_label",
    ]

    for k in ordered_keys:
        item = rep[k]
        val = item["value"]
        meaning = item["meaning"]
        why = item["why_it_matters"]

        print(f"\n[{k}]")
        print(f"  value: {val}")
        print(f"  meaning: {_wrap(meaning)}")
        if include_why:
            print(f"  why_it_matters: {_wrap(why)}")

    print("\n" + "=" * max_width)


