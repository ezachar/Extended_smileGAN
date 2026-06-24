import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from clustering_comparison_utils import summarize_cluster_diagnosis_distribution


def plot_ari_heatmap(
    results: dict,
    output_path: str = None,
    figsize: tuple = (7.5, 6.5),
    dpi: int = 300
) -> None:
    """
    Plot a heatmap of the pairwise ARI matrix using a fixed diverging scale.

    Args:
        results : dict
            Output dictionary returned by compare_clusterings().

        output_path : str, optional
            If provided, saves the figure to this path.

        figsize : tuple, optional
            Figure size in inches.

        dpi : int, optional
            Resolution used when saving the figure.

    Returns:
        None
    """

    ari_df = results["pairwise_ari_matrix"].copy()

    display_names = {
        "Frozen_Encoder_UNet1": "Frozen U-Net1",
        "Frozen_Encoder_UNet2": "Frozen U-Net2",
        "Joint_Encoder_UNet1": "Joint U-Net1",
        "Joint_Encoder_UNet2": "Joint U-Net2"
    }

    row_labels = [display_names.get(name, name) for name in ari_df.index]
    col_labels = [display_names.get(name, name) for name in ari_df.columns]

    values = ari_df.values.astype(float)

    fig, ax = plt.subplots(figsize=figsize)

    # Fixed ARI scale: values near 0 appear neutral.
    norm = TwoSlopeNorm(
        vmin=-1.0,
        vcenter=0.0,
        vmax=1.0
    )

    im = ax.imshow(
        values,
        cmap="RdBu_r",
        norm=norm
    )

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))

    ax.set_xticklabels(col_labels, rotation=35, ha="right")
    ax.set_yticklabels(row_labels)

    for i in range(ari_df.shape[0]):
        for j in range(ari_df.shape[1]):

            value = ari_df.iloc[i, j]

            # Use white text only on very dark cells.
            text_color = "white" if abs(value) > 0.65 else "black"

            ax.text(
                j,
                i,
                f"{value:.3f}",
                ha="center",
                va="center",
                color=text_color
            )

    ax.set_title("Pairwise ARI Between Clustering Solutions")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Adjusted Rand Index")

    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")

    plt.show()


def plot_confusion_matrix(
    cm_df,
    title: str,
    output_path: str = None
) -> None:
    """
    Plot one aligned confusion matrix.

    Args:
        cm_df : pd.DataFrame
            Confusion matrix as a dataframe.

        title : str
            Figure title.

        output_path : str, optional
            If provided, saves the figure to this path.

    Returns:
        None
    """

    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(cm_df.values)

    ax.set_xticks(np.arange(cm_df.shape[1]))
    ax.set_yticks(np.arange(cm_df.shape[0]))

    ax.set_xticklabels(
        [label.replace("_cluster_", "\ncluster ") for label in cm_df.columns],
        rotation=35,
        ha="right"
    )

    ax.set_yticklabels(
        [label.replace("_cluster_", "\ncluster ") for label in cm_df.index]
    )

    for i in range(cm_df.shape[0]):
        for j in range(cm_df.shape[1]):
            ax.text(
                j,
                i,
                str(cm_df.iloc[i, j]),
                ha="center",
                va="center"
            )

    ax.set_title(title)
    ax.set_xlabel("Aligned target clustering")
    ax.set_ylabel("Reference clustering")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Number of subjects")

    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_confusion_matrix_normalized(
    cm_df,
    title: str,
    output_path: str = None,
    dpi: int = 300
) -> None:
    """
    Plot one row-normalized aligned confusion matrix.
    """

    cm = cm_df.values.astype(float)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm),
        where=row_sums != 0
    ) * 100

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)

    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)

    ax.set_xticks(np.arange(cm_df.shape[1]))
    ax.set_yticks(np.arange(cm_df.shape[0]))

    ax.set_xticklabels(
        [f"Cluster {i+1}" for i in range(cm_df.shape[1])],
        rotation=35,
        ha="right"
    )

    ax.set_yticklabels(
        [f"Cluster {i+1}" for i in range(cm_df.shape[0])]
    )

    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm_norm[i, j]:.1f}%",
                ha="center",
                va="center"
            )

    ax.set_title(title)
    ax.set_xlabel("Aligned target clustering")
    ax.set_ylabel("Reference clustering")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Row percentage")

    if output_path is not None:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")

    plt.show()


def plot_all_confusion_matrices(
    results: dict,
    output_path: str = None,
    figsize: tuple = (13, 8),
    dpi: int = 300
) -> None:
    """
    Plot all pairwise aligned confusion matrices in a compact 2x3 panel.

    Args:
        results : dict
            Output dictionary returned by compare_clusterings().

        output_path : str, optional
            If provided, saves the figure to this path.

        figsize : tuple, optional
            Figure size in inches.

        dpi : int, optional
            Resolution used when saving the figure.

    Returns:
        None
    """

    confusion_matrices = results["pairwise_confusion_matrices"]

    n_matrices = len(confusion_matrices)

    if n_matrices != 6:
        raise ValueError(
            f"This function expects 6 pairwise confusion matrices, but got {n_matrices}."
        )

    # Use one shared color scale for all matrices
    all_values = np.concatenate([
        cm_df.values.ravel()
        for cm_df in confusion_matrices.values()
    ])

    vmin = all_values.min()
    vmax = all_values.max()

    fig, axes = plt.subplots(
        2,
        3,
        figsize=figsize,
        constrained_layout=True
    )

    axes = axes.ravel()

    last_im = None

    for ax, (comparison_name, cm_df) in zip(axes, confusion_matrices.items()):

        last_im = ax.imshow(
            cm_df.values,
            vmin=vmin,
            vmax=vmax
        )

        clean_title = comparison_name.replace("_", " ").replace(" vs ", " vs ")
        clean_title = clean_title.replace("Frozen Encoder", "Frozen")
        clean_title = clean_title.replace("Joint Encoder", "Joint")
        clean_title = clean_title.replace("Training", "Train")
        clean_title = clean_title.replace("UNet", "U-Net")

        ax.set_title(clean_title, fontsize=9)

        ax.set_xticks(np.arange(cm_df.shape[1]))
        ax.set_yticks(np.arange(cm_df.shape[0]))

        ax.set_xticklabels(
            [f"C{i+1}" for i in range(cm_df.shape[1])],
            fontsize=9
        )

        ax.set_yticklabels(
            [f"C{i+1}" for i in range(cm_df.shape[0])],
            fontsize=9
        )

        for i in range(cm_df.shape[0]):
            for j in range(cm_df.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm_df.iloc[i, j]),
                    ha="center",
                    va="center",
                    fontsize=8
                )

        ax.set_xlabel("Target cluster", fontsize=8)
        ax.set_ylabel("Reference cluster", fontsize=8)

    fig.suptitle(
        "Pairwise Aligned Confusion Matrices",
        fontsize=13
    )

    cbar = fig.colorbar(
        last_im,
        ax=axes,
        shrink=0.85,
        location="right"
    )

    cbar.set_label("Number of subjects", fontsize=10)

    if output_path is not None:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")

    plt.show()


def plot_all_confusion_matrices_normalized(
    results: dict,
    output_path: str = None,
    figsize: tuple = (13, 8),
    dpi: int = 300
) -> None:
    """
    Plot all pairwise aligned confusion matrices as row-normalized percentages.
    """

    confusion_matrices = results["pairwise_confusion_matrices"]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=figsize,
        constrained_layout=True
    )

    axes = axes.ravel()

    last_im = None

    for ax, (comparison_name, cm_df) in zip(axes, confusion_matrices.items()):

        cm = cm_df.values.astype(float)

        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(
            cm,
            row_sums,
            out=np.zeros_like(cm),
            where=row_sums != 0
        ) * 100

        last_im = ax.imshow(
            cm_norm,
            cmap="Blues",
            vmin=0,
            vmax=100
        )

        clean_title = comparison_name.replace("_", " ")
        clean_title = clean_title.replace("Frozen Encoder", "Frozen")
        clean_title = clean_title.replace("Joint Encoder", "Joint")
        clean_title = clean_title.replace("Training", "Train")
        clean_title = clean_title.replace("UNet", "U-Net")

        ax.set_title(clean_title, fontsize=9)

        ax.set_xticks(np.arange(cm_df.shape[1]))
        ax.set_yticks(np.arange(cm_df.shape[0]))

        ax.set_xticklabels(
            [f"C{i+1}" for i in range(cm_df.shape[1])],
            fontsize=9
        )

        ax.set_yticklabels(
            [f"C{i+1}" for i in range(cm_df.shape[0])],
            fontsize=9
        )

        for i in range(cm_norm.shape[0]):
            for j in range(cm_norm.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{cm_norm[i, j]:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8
                )

        ax.set_xlabel("Target cluster", fontsize=8)
        ax.set_ylabel("Reference cluster", fontsize=8)

    fig.suptitle(
        "Pairwise Aligned Confusion Matrices, Row-Normalized",
        fontsize=13
    )

    cbar = fig.colorbar(
        last_im,
        ax=axes,
        shrink=0.85,
        location="right"
    )

    cbar.set_label("Row percentage", fontsize=10)

    if output_path is not None:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")

    plt.show()



def plot_stacked_bars_from_dicts(
    cluster_diagnosis_dict: dict,
    patient_diagnosis_dict: dict,
    title: str
) -> pd.DataFrame:
    """
    Plot diagnosis composition per cluster as a stacked percentage bar chart.

    Args:
        cluster_diagnosis_dict : dict
            Dictionary containing diagnosis counts per cluster.

        patient_diagnosis_dict : dict
            Dictionary containing diagnosis counts in the full patient cohort.

        title : str
            Figure title.

    Returns:
        summary_df : pd.DataFrame
            Diagnosis composition summary table.
    """

    summary_df = summarize_cluster_diagnosis_distribution(
        cluster_diagnosis_dict,
        patient_diagnosis_dict
    )

    diagnosis_groups = sorted(patient_diagnosis_dict.keys())

    plot_df = summary_df.set_index("cluster_label")[
        [f"{diagnosis}_percent" for diagnosis in diagnosis_groups]
    ]

    plot_df.columns = diagnosis_groups

    ax = plot_df.plot(
        kind="bar",
        stacked=True,
        figsize=(8, 5)
    )

    ax.set_title(title)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Diagnosis percentage")
    ax.set_ylim(0, 100)
    ax.legend(title="Diagnosis", bbox_to_anchor=(1.05, 1), loc="upper left")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", label_type="center", fontsize=8)

    plt.tight_layout()
    plt.show()

    return summary_df