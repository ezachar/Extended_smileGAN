import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import label
from dataclasses import dataclass
from SmileGAN_3D.custom_smileGAN.image_dataloader import Load_numpy_batch
from SmileGAN_3D.custom_smileGAN.custom_utils import split_files_by_diagnosis, lsort
from gather_voxel_wise_statistics import create_cluster_lists, cn_vs_subtypes_voxelwise
from util_functions import load_cluster_batches, print_subtype_report

from SmileGAN_3D.visualization_functions import plot_single_subject, bbox_from_mask, crop_5d, crop_3d



@dataclass(frozen=True)
class VizOptions:
    # Spatial cleanup: remove_small_clusters
    min_cluster_size: int = 50

    # ROI gate: roi_gate_from_percent_drop
    use_roi_gate: bool = False
    roi_drop_frac: float = 0.025

    # Crop using mask: _crop2d_to_mask
    crop_to_mask: bool = False


# ---------------------------
# 1) Clean FDR significance map spatially
# ---------------------------

def remove_small_clusters(binary_3d: np.ndarray, min_size: int = 50) -> np.ndarray:
    """
    Removes spatially isolated or very small clusters ("salt-and-pepper" voxels) from
    a binary significance map, improving visual interpretability of voxel-wise
    statistical results without altering the underlying statistical inference.

    Args:
        binary_3d : np.ndarray
            Boolean 3D array of shape (X, Y, Z), voxel-wise
            significance map (e.g., FDR-thresholded).
            True  -> voxel belongs to a significant region
            False -> voxel is background / non-significant

        min_size : int, optional (default = 50)
            Minimum number of voxels required for a connected component
            to be retained. Connected components smaller than this
            threshold are removed.

    Returns:
        cleaned : np.ndarray
            Boolean 3D array of the same shape as `binary_3d`, where only
            connected components with size >= `min_size` are retained.

    Notes:
        - Connectivity is defined using 6-connectivity (faces-touching)
          via `scipy.ndimage.label`.
        - This operation does **not** change p-values, q-values, or any
          statistical conclusions.
    """
    if binary_3d.dtype != bool:
        binary_3d = binary_3d.astype(bool)

    labeled, num = label(binary_3d)  # 6-connectivity by default
    if num == 0:
        return binary_3d

    cleaned = np.zeros_like(binary_3d, dtype=bool)
    for i in range(1, num + 1):
        component = (labeled == i)
        if component.sum() >= min_size:
            cleaned |= component

    return cleaned


# ---------------------------
# 2) Apply ROI magnitude gate (voxel-wise)
# ---------------------------

def roi_gate_from_percent_drop(
    mean_cn: np.ndarray,
    mean_diff: np.ndarray,
    drop_frac: float = 0.025,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Create a visualization-only mask selecting voxels with a relative decrease
    in mean intensity exceeding a specified fraction.

    Only regions showing a minimum relative decrease (e.g., >2.5%)
    compared to a control group are visualized. It is intended strictly for
    figure presentation and does not affect statistical inference.

    Args:
        mean_cn : np.ndarray
            3D array of shape (X, Y, Z) representing the mean image of the
            reference group (e.g., cognitively normal controls).

        mean_diff : np.ndarray
            3D array of shape (X, Y, Z) containing voxel-wise mean differences:
            mean(subtype) − mean(CN).

        drop_frac : float, optional (default = 0.025)
            Minimum relative decrease required for a voxel to be retained.
            A value of 0.025 corresponds to a ≥2.5% decrease relative to CN.

        eps : float, optional (default = 1e-8)
            Small constant added to the denominator to ensure numerical
            stability in low-intensity regions.

    Returns:
        gate : np.ndarray
            Boolean 3D array of shape (X, Y, Z).
            True  -> voxel shows a relative decrease ≥ drop_frac
            False -> voxel does not meet the display criterion

    Notes:
        - The relative change is computed as:
              (mean(subtype) − mean(CN)) / mean(CN)
        - Only negative changes (subtype < CN) are selected.
        - This operation is for visualization only and must not be used
          to define statistical significance or summary statistics.
    """
    rel_change = mean_diff / (mean_cn + eps)
    return rel_change <= -float(drop_frac)


# ---------------------------
# 3) Overlay helper function
# ---------------------------

def _show_overlay(ax, under2d, over2d, vlim=8.0, alpha=0.85):
    """
    Display grayscale underlay with a masked, colored statistical overlay.
    Color convention:
        red   -> negative t-values (subtype < CN)
        blue  -> positive t-values (subtype > CN)

    Args:
        ax : matplotlib.axes.Axes
            Matplotlib Axes object on which the images are drawn.

        under2d : np.ndarray
            2D array representing the anatomical underlay
            (e.g., a slice from the mean CN image).

        over2d : np.ndarray
            2D array representing the statistical overlay
            (e.g., t-statistics masked by significance).
            Values equal to zero are not displayed.

        vlim : float, optional (default = 8.0)
            Symmetric color scale limit for the overlay.
            Overlay values are mapped to the range [-vlim, +vlim].

        alpha : float, optional (default = 0.85)
            Transparency of the overlay. Higher values make the overlay
            more opaque relative to the underlay.

    Returns:
        None
            The function draws directly onto the provided Axes.
    """
    # Draw anatomical reference in grayscale
    ax.imshow(under2d, cmap="gray", origin="lower")

    # Identify overlay pixels to display (non-zero and finite)
    m = np.isfinite(over2d) & (over2d != 0)

    if m.any():
        # Mask background pixels so only significant values are shown
        ov = np.ma.masked_where(~m, over2d)

        ax.imshow(
            ov,
            cmap="coolwarm_r",
            origin="lower",
            vmin=-vlim,
            vmax=+vlim,
            alpha=alpha,
            interpolation="nearest",
        )

    # Remove axes ticks and frame for a clean figure-style look
    ax.axis("off")


# ---------------------------
# 4) Crop helper function
# ---------------------------

def _crop2d_to_mask(img2d: np.ndarray, mask2d: np.ndarray, pad: int = 3):
    ys, xs = np.where(mask2d)
    if ys.size == 0:
        sl = (slice(0, img2d.shape[0]), slice(0, img2d.shape[1]))
        return img2d, sl
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    y0 = max(int(y0) - pad, 0); x0 = max(int(x0) - pad, 0)
    y1 = min(int(y1) + pad, img2d.shape[0] - 1)
    x1 = min(int(x1) + pad, img2d.shape[1] - 1)
    sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
    return img2d[sl], sl



# ---------------------------
# 5) Plot t-statistics (FDR masked)
# ---------------------------


def plot_t_statistics_FDR_masked(
    X_cn,
    results,
    mask,
    sag_x=40,
    ax_zs=(28, 40, 52),
    vlim=8.0,
    alpha=0.9,
    opts=VizOptions()
):
    """
    Visualize voxel-wise CN vs subtype differences in a Figure-3(C)-style panel.

    For each subtype, this function displays Welch t-statistics (CN vs subtype)
    on fixed sagittal and axial slices. Only voxels that survive FDR correction
    are shown, with optional visualization-only refinement to improve clarity.

    Args:
        X_cn : np.ndarray
            Reference group images with shape (N_cn, 1, X, Y, Z).
            Used to compute the grayscale anatomical underlay (mean CN).

        results : dict
            Output from `cn_vs_subtypes_voxelwise`.
            For each subtype key, must contain:
              - "t"         : voxel-wise t-statistics (X,Y,Z)
              - "sig"       : boolean FDR significance map (X,Y,Z)
              - "mean_diff" : mean(subtype) − mean(CN) (X,Y,Z)

        mask : np.ndarray
            Boolean 3D array (X,Y,Z) defining the analysis region.

        sag_x : int, optional
            X-index of the sagittal slice shown for all subtypes.

        ax_zs : tuple of int, optional
            Z-indices of axial slices shown for all subtypes.

        vlim : float, optional
            Symmetric color scale limit for t-statistics.

        alpha : float, optional
            Transparency of the t-statistic overlay.

    Returns:
        None
            Displays the figure.
    """
    # --- anatomical underlay (CN mean) ---
    mean_cn = X_cn.mean(axis=0)[0].astype(np.float32)

    # --- subplot layout ---
    subtypes = list(results.keys())
    nrows, ncols = len(subtypes), 4

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(3.8 * ncols, 3.2 * nrows),
        gridspec_kw=dict(wspace=0.25, hspace=0.35),
    )
    if nrows == 1:
        axes = axes[None, :]

    col_titles = [f"sag x={sag_x}", *(f"ax z={z}" for z in ax_zs)]

    # --- loop over subtypes ---
    for r, name in enumerate(subtypes):
        t_map = results[name]["t"]
        sig = results[name]["sig"] & mask
        mean_diff = results[name]["mean_diff"]

        # Visualization-only spatial cleanup
        if opts.min_cluster_size and opts.min_cluster_size > 1:
            sig = remove_small_clusters(sig, min_size=int(opts.min_cluster_size))

        # Optional visualization-only magnitude gate
        if opts.use_roi_gate:
            sig &= roi_gate_from_percent_drop(
                mean_cn, mean_diff, drop_frac=opts.roi_drop_frac
            )

        # Final overlay: t-statistics where visualization mask is True
        t_vis = t_map * sig

        # --- sagittal slice ---
        under_s = mean_cn[sag_x, :, :].T
        over_s = t_vis[sag_x, :, :].T
        m_s = mask[sag_x, :, :].T

        # --- axial slices ---
        ax_slices = []
        for z in ax_zs:
            under = mean_cn[:, :, z].T
            over = t_vis[:, :, z].T
            m2d = mask[:, :, z].T
            ax_slices.append((under, over, m2d))

        panels = [(under_s, over_s, m_s), *ax_slices]

        for c, (under, over, m2d) in enumerate(panels):
            if opts.crop_to_mask:
                under_c, sl = _crop2d_to_mask(under, m2d)
                over_c = over[sl]
                _show_overlay(axes[r, c], under_c, over_c, vlim=vlim, alpha=alpha)
            else:
                _show_overlay(axes[r, c], under, over, vlim=vlim, alpha=alpha)

            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=11)

        # Subtype label (row label)
        axes[r, 0].text(
            -0.08, 0.5, f"Subtype {r+1}",
            transform=axes[r, 0].transAxes,
            ha="right",
            va="center",
            fontsize=12,
            fontweight="bold",
        )

    # --- shared colorbar ---
    sm = plt.cm.ScalarMappable(cmap="coolwarm_r")
    sm.set_clim(-vlim, vlim)
    cbar = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.02)
    cbar.set_label("t-statistics (FDR-masked)")

    plt.show()


def visualize_voxel_wise_t_tests(dataset_path: str, diagnosis_path: str, clustering_results_path: str, viz_options: VizOptions, slices, covariates: dict = None):
    nclusters = 4
    data = lsort(dataset_path)
    CN_list, PT_list = split_files_by_diagnosis(data, diagnosis_path)

    # Set of CN group images loaded -> (295, 1, 80, 96, 80)
    cn_set = Load_numpy_batch(dataset_path, CN_list, 25)

    # Create a dict of lists containing the image files per cluster
    cluster_results = create_cluster_lists(nclusters, clustering_results_path, PT_list)

    # Create a dict of sets containing the loaded images per cluster -> (n_subjects, 1, 80, 96, 80)
    loaded_results = load_cluster_batches(dataset_path, cluster_results)

    # Create mask and gather statistical results
    mask, results = cn_vs_subtypes_voxelwise(cn_set, loaded_results, covariates=covariates)
    # print_subtype_report(results, 0)

    total_mask_voxels = mask.sum()
    print(f"Total mask voxels: {total_mask_voxels}")

    for i in range(nclusters):
        sig_voxels = np.sum(results.get(i).get("sig"))
        per_brain_voxels = sig_voxels / total_mask_voxels
        d_median_sig = results.get(i).get("summary").get("d_median_sig")
        d_p95_abs_sig = results.get(i).get("summary").get("d_p95_abs_sig")
        print(f"Subtype {i+1} exhibited {sig_voxels} significant voxels relative to CN, with a median effect size of |d| = {d_median_sig} and 95th percentile |d| = {d_p95_abs_sig}. Also percentage of brain voxels: {per_brain_voxels}")

    plot_t_statistics_FDR_masked(
        X_cn=cn_set,
        results=results,
        mask=mask,
        vlim=8.0,
        #sag_x=40,
        #ax_zs=(28, 40, 52),
        sag_x=slices[0],
        ax_zs=slices[1],
        opts=viz_options
    )