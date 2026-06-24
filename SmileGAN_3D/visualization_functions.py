import random
import torch
import math
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from matplotlib import gridspec


def plot_log_scale_losses(training_loss, validation_loss, training_label):
    plt.figure(figsize=(10, 4))

    epochs = range(1, len(training_loss) + 1)

    plt.plot(epochs, training_loss, label=training_label, marker="o", markersize=3)
    plt.plot(epochs, validation_loss, label="Validation loss", marker="o", markersize=3)

    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss (log scale)")
    plt.title("U-Net Training and Validation Loss")
    plt.legend()
    plt.grid(True, which="both", alpha=0.4)
    plt.tight_layout()
    plt.show()



def plot_training_loss(training_losses, apply_smoothing=True, smoothing_sigma=2, figsize=(8, 6), save_path=None, show=True):
    """
    Plots training loss across epochs, with optional Gaussian smoothing.

    Args:
        training_losses (list or array): Training loss values per epoch.
        apply_smoothing (bool): Whether to apply Gaussian smoothing.
        smoothing_sigma (int or float): Sigma value for the Gaussian filter.
        figsize (tuple): Size of the plot figure.
        save_path (str): Path to save the plot
        show (bool): Whether to display the plot immediately.

    Returns:
        matplotlib.figure.Figure: The generated figure.
    """
    epochs = list(range(1, len(training_losses) + 1))

    fig, ax = plt.subplots(figsize=figsize)

    if apply_smoothing:
        smoothed_losses = gaussian_filter(training_losses, sigma=smoothing_sigma)
        ax.plot(epochs, training_losses, ".", color="lightcoral", label="Training (raw)", alpha=0.3)
        ax.plot(epochs, smoothed_losses, "-", color="red", label="Training (smoothed)", alpha=0.85)
    else:
        ax.plot(epochs, training_losses, "-", color="red", label="Training")

    ax.set_title("Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()
    if show:
        plt.show()
    if save_path:
        plt.savefig(save_path)
        print(f"Saved loss plot to {save_path}")
    return fig


def plot_training_and_validation_loss(training_losses, validation_losses, apply_smoothing=True, smoothing_sigma=2, figsize=(10, 6), save_path=None, show=True):
    """
    Plots training and validation loss across epochs, with optional Gaussian smoothing.

    Args:
        training_losses (list or array): Training loss values per epoch.
        validation_losses (list or array): Validation loss values per epoch.
        apply_smoothing (bool): Whether to apply Gaussian smoothing.
        smoothing_sigma (int or float): Sigma value for the Gaussian filter.
        figsize (tuple): Size of the plot figure.
        save_path (str): Path to save the plot
        show (bool): Whether to display the plot immediately.

    Returns:
        matplotlib.figure.Figure: The generated figure.
    """
    assert len(training_losses) == len(validation_losses), "Training and validation loss lists must be same length."
    epochs = list(range(1, len(training_losses) + 1))

    fig, ax = plt.subplots(figsize=figsize)

    if apply_smoothing:
        train_smooth = gaussian_filter(training_losses, sigma=smoothing_sigma)
        valid_smooth = gaussian_filter(validation_losses, sigma=smoothing_sigma)

        ax.plot(epochs, training_losses, ".", color="lightcoral", label="Training (raw)", alpha=0.3)
        ax.plot(epochs, validation_losses, ".", color="lightgreen", label="Validation (raw)", alpha=0.3)
        ax.plot(epochs, train_smooth, "-", color="red", label="Training (smoothed)", alpha=0.85)
        ax.plot(epochs, valid_smooth, "-", color="green", label="Validation (smoothed)", alpha=0.85)
    else:
        ax.plot(epochs, training_losses, "-", color="red", label="Training")
        ax.plot(epochs, validation_losses, "-", color="green", label="Validation")

    ax.set_title("Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(loc="upper right")
    ax.grid(True)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
        print(f"Saved loss plot to {save_path}")
    if show:
        plt.show()
    return fig


def plot_images(plot_title: str, images: list[torch.Tensor], image_titles: list[str], vmin: float, vmax:float, figsize=(12, 10)):
    num_images = len(images)
    cols = math.ceil(math.sqrt(num_images))
    rows = math.ceil(num_images / cols)

    fig = plt.figure(figsize=figsize)
    spec = gridspec.GridSpec(rows, cols + 1, figure=fig, width_ratios=[1] * cols + [0.05], wspace=0.3, hspace=0.4)

    axs = []
    im = None

    for i, (img, title) in enumerate(zip(images, image_titles)):
        row = i // cols
        col = i % cols
        ax = fig.add_subplot(spec[row, col])
        im = ax.imshow(img, vmin=vmin, vmax=vmax, cmap='viridis')
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        axs.append(ax)

    # Hide any unused subplot positions
    for j in range(num_images, rows * cols):
        fig.add_subplot(spec[j // cols, j % cols]).axis('off')

    # Colorbar
    if im is not None:
        cax = fig.add_subplot(spec[:, -1])  # full-height colorbar column
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label('Intensity', fontsize=12)

    fig.suptitle(plot_title, fontsize=16)
    plt.show()


def plot_images_row(
    plot_title: str,
    images: list[torch.Tensor],
    image_titles: list[str],
    vmin: float,
    vmax: float,
    figsize=(12, 4)
):
    fig = plt.figure(figsize=figsize)

    # 3 image columns + 1 narrow colorbar column
    spec = gridspec.GridSpec(
        1,
        4,
        figure=fig,
        width_ratios=[1, 1, 1, 0.05],
        wspace=0.3
    )

    im = None

    for i, (img, title) in enumerate(zip(images, image_titles)):
        ax = fig.add_subplot(spec[0, i])

        im = ax.imshow(
            img,
            vmin=vmin,
            vmax=vmax,
            cmap="viridis"
        )

        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    # Colorbar column
    if im is not None:
        cax = fig.add_subplot(spec[0, -1])
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label("Intensity", fontsize=12)

    fig.suptitle(plot_title, fontsize=16)

    plt.show()



def plot_orthogonal_slices(volume: np.ndarray, title: str = "Orthogonal Slices"):
    assert volume.ndim == 3, "Volume should be 3D (D, H, W)"

    d, h, w = volume.shape
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))

    axs[0].imshow(volume[d // 2, :, :], cmap='viridis')  # axial
    axs[0].set_title("Axial")

    axs[1].imshow(volume[:, h // 2, :], cmap='viridis')  # coronal
    axs[1].set_title("Coronal")

    axs[2].imshow(volume[:, :, w // 2], cmap='viridis')  # sagittal
    axs[2].set_title("Sagittal")

    for ax in axs:
        ax.axis('off')

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


def split_list(input_list, fraction1, fraction2, seed):
    random.seed(seed)
    # Shuffle the input list
    shuffled_list = input_list
    random.shuffle(shuffled_list)

    # Calculate the total length of the output lists
    total_length = len(input_list)
    length1 = int(total_length * fraction1)
    length2 = int(total_length * fraction2)

    # Split the input list into two output lists
    list1 = shuffled_list[:length1]
    list2 = shuffled_list[length1 : length1 + length2]

    return list1, list2


def plot_raw_losses(json_path: str, loss_name: str = None):
    """
    Load and plot raw loss curves from a JSON file.

    Parameters:
    - json_path: Path to the JSON file with loss data
    - loss_name: Optional; name of a specific loss to plot
    """
    with open(json_path, 'r') as f:
        losses = json.load(f)

    df = pd.DataFrame(losses)

    plt.figure(figsize=(10, 5))
    if loss_name:
        if loss_name not in df.columns:
            raise ValueError(f"Loss name '{loss_name}' not found in data.")
        plt.plot(df['epoch'], df[loss_name], label=loss_name)
    else:
        for col in df.columns:
            if col != 'epoch':
                plt.plot(df['epoch'], df[col], label=col)

    plt.xlabel("Epoch")
    plt.ylabel("Loss Value")
    plt.title(f"Raw Training Losses{' - ' + loss_name if loss_name else ''}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()



def plot_smoothed_losses(json_path: str, window: int = 5, loss_name: str = None, clip_max: float = None):
    """
    Load, smooth, and plot loss curves from a JSON file.

    Parameters:
    - json_path: Path to the JSON file with loss data
    - window: Rolling window size for smoothing (default=5)
    - loss_name: Optional; name of a specific loss to isolate and plot
    - clip_max: Optional; clip Y values above this threshold to reduce plot distortion from outliers
    """
    with open(json_path, 'r') as f:
        losses = json.load(f)

    df = pd.DataFrame(losses)
    df = df.sort_values("epoch")

    if loss_name:
        if loss_name not in df.columns:
            raise ValueError(f"Loss name '{loss_name}' not found in data.")

        # Optionally clip outliers
        if clip_max is not None:
            df[loss_name] = df[loss_name].clip(upper=clip_max)

        # Smooth
        df_smoothed = df.copy()
        df_smoothed[loss_name] = df[loss_name].rolling(window=window, min_periods=1).mean()

        # Plot raw + smoothed
        plt.figure(figsize=(10, 5))
        plt.scatter(df['epoch'], df[loss_name], s=10, alpha=0.4, label=f"{loss_name} (raw)")
        plt.plot(df_smoothed['epoch'], df_smoothed[loss_name], linewidth=2, label=f"{loss_name} (smoothed)")

        plt.title(f"Smoothed Training Loss - {loss_name} (Window = {window})")
        plt.xlabel("Epoch")
        plt.ylabel("Loss Value")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

    else:
        # Smooth all losses
        df_smoothed = df.copy()
        df_smoothed.iloc[:, 1:] = df.iloc[:, 1:].rolling(window=window, min_periods=1).mean()

        plt.figure(figsize=(12, 6))
        for col in df.columns:
            if col != 'epoch':
                values = df[col]
                if clip_max is not None:
                    values = values.clip(upper=clip_max)
                smoothed = values.rolling(window=window, min_periods=1).mean()
                plt.plot(df['epoch'], smoothed, label=f"{col} (smoothed)")

        plt.title(f"Smoothed Training Losses (Window = {window})")
        plt.xlabel("Epoch")
        plt.ylabel("Loss Value")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()


def analyze_convergence(csv_path, WD_threshold, AQ_threshold, cluster_loss_threshold, last_n=20):
    """
    Load convergence CSV and analyze convergence behavior.

    Args:
        csv_path (str): Path to the convergence_logs.csv
        WD_threshold (float): Threshold for Wasserstein Distance
        AQ_threshold (int): Threshold for label change (AQ)
        cluster_loss_threshold (float): Threshold for cluster loss
        last_n (int): Number of recent epochs to inspect max values from
    """
    df = pd.read_csv(csv_path)

    print("\n🧠 Max values in last", last_n, "epochs:")
    print("  Max WD           :", df['max_WD_last_2'].tail(last_n).max(), f"(threshold = {WD_threshold})")
    print("  Max AQ           :", df['max_AQ_last_2'].tail(last_n).max(), f"(threshold = {AQ_threshold})")
    print("  Max Cluster Loss :", df['max_cluster_loss_last_2'].tail(last_n).max(),
          f"(threshold = {cluster_loss_threshold})")
    print("  Converged Epochs :", df['converged_this_epoch'].sum())

    fig, axs = plt.subplots(4, 1, figsize=(12, 16), sharex=True)

    axs[0].plot(df['epoch'], df['max_distance'], label='Wasserstein Distance')
    axs[0].axhline(WD_threshold, color='red', linestyle='--', label='WD Threshold')
    axs[0].set_ylabel('WD')
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(df['epoch'], df['label_change'], label='Label Change (AQ)')
    axs[1].axhline(AQ_threshold, color='red', linestyle='--', label='AQ Threshold')
    axs[1].set_ylabel('AQ')
    axs[1].legend()
    axs[1].grid(True)

    axs[2].plot(df['epoch'], df['cluster_loss'], label='Cluster Loss')
    axs[2].axhline(cluster_loss_threshold, color='red', linestyle='--', label='Cluster Loss Threshold')
    axs[2].set_ylabel('Cluster Loss')
    axs[2].legend()
    axs[2].grid(True)

    axs[3].plot(df['epoch'], df['converged_this_epoch'].astype(int), drawstyle='steps-post', label='Converged (1=Yes)')
    axs[3].set_ylabel('Converged')
    axs[3].set_xlabel('Epoch')
    axs[3].legend()
    axs[3].grid(True)

    plt.tight_layout()
    plt.suptitle("SmileGAN Convergence Diagnostics", fontsize=16, y=1.02)
    plt.show()


def diagnose_convergence_near_misses(csv_path, WD_threshold, AQ_threshold, cluster_loss_threshold):
    df = pd.read_csv(csv_path)
    near_epochs = []
    for _, row in df.iterrows():
        wd_ok = row['max_WD_last_2'] < WD_threshold
        aq_ok = row['max_AQ_last_2'] < AQ_threshold
        cl_ok = row['max_cluster_loss_last_2'] < cluster_loss_threshold

        score = wd_ok + aq_ok + cl_ok  # how many conditions passed (0–3)

        if score == 2:
            blocker = []
            if not wd_ok:
                blocker.append("WD")
            if not aq_ok:
                blocker.append("AQ")
            if not cl_ok:
                blocker.append("ClusterLoss")
            near_epochs.append((row['epoch'], blocker))

    if near_epochs:
        print(f"\n🟡 Near misses (2/3 conditions met):")
        for epoch, blockers in near_epochs:
            print(f"  Epoch {int(epoch):4d} blocked by: {', '.join(blockers)}")
    else:
        print("❌ No near-miss epochs — convergence was never close.")


def count_cluster_labels(results_path: str):
    df = pd.read_csv(results_path)

    # Count how many rows are labeled p1, p2, p3, p4
    counts = df["cluster_label"].value_counts().sort_index()

    # print(counts)

    plt.figure(figsize=(6, 4))
    counts.plot(kind="bar")
    plt.xlabel("Cluster label")
    plt.ylabel("Count")
    plt.title("Number of samples in each cluster (p1–p4)")
    plt.tight_layout()

    # --- Add text labels on top of each bar ---
    for i, value in enumerate(counts):
        plt.text(i, value + 1, str(value), ha='center', va='bottom')

    plt.show()


def plot_single_subject(
    img,
    sag_x=40,
    ax_zs=(30, 40, 50),
):
    """
    Plot 1 sagittal + 3 axial slices for a single subject.
    img: np.ndarray of shape (X, Y, Z)
    """
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

    # Sagittal slice: [x, :, :]
    axes[0].imshow(img[sag_x, :, :].T, cmap="gray", origin="lower")
    axes[0].set_title(f"sag x={sag_x}")
    axes[0].axis("off")

    # Axial slices: [:, :, z]
    for k, z in enumerate(ax_zs, start=1):
        axes[k].imshow(img[:, :, z].T, cmap="gray", origin="lower")
        axes[k].set_title(f"ax z={z}")
        axes[k].axis("off")

    plt.tight_layout()
    plt.show()


def bbox_from_mask(mask: np.ndarray, pad: int = 2):
    idx = np.where(mask)
    x0, x1 = idx[0].min(), idx[0].max()
    y0, y1 = idx[1].min(), idx[1].max()
    z0, z1 = idx[2].min(), idx[2].max()
    x0 = max(x0 - pad, 0); y0 = max(y0 - pad, 0); z0 = max(z0 - pad, 0)
    x1 = min(x1 + pad, mask.shape[0]-1)
    y1 = min(y1 + pad, mask.shape[1]-1)
    z1 = min(z1 + pad, mask.shape[2]-1)
    return (slice(x0, x1+1), slice(y0, y1+1), slice(z0, z1+1))

def crop_5d(X: np.ndarray, slc):
    # X shape: (N, 1, X, Y, Z)
    return X[:, :, slc[0], slc[1], slc[2]]

def crop_3d(vol: np.ndarray, slc):
    return vol[slc[0], slc[1], slc[2]]

#######################################################

def plot_metric(
    x1, y1,
    x2, y2,
    title,
    ylabel,
    save_path=None
):

    plt.figure(figsize=(7,4.5))

    plt.plot(
        x1, y1,
        linewidth=2,
        marker="o",
        markersize=4,
        label="UNet1"
    )

    plt.plot(
        x2, y2,
        linewidth=2,
        marker="o",
        markersize=4,
        label="UNet2"
    )

    plt.title(title, fontsize=13)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)

    plt.grid(True, alpha=0.3)
    plt.legend(frameon=False)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_convergence_metrics_separate(csv_unet1, csv_unet2, prefix):

    df1 = pd.read_csv(csv_unet1).sort_values("epoch")
    df2 = pd.read_csv(csv_unet2).sort_values("epoch")

    plot_metric(
        df1["epoch"], df1["max_distance"],
        df2["epoch"], df2["max_distance"],
        "Maximum Wasserstein Distance",
        "WD",
        f"{prefix}_wd.png"
    )

    plot_metric(
        df1["epoch"], df1["label_change"],
        df2["epoch"], df2["label_change"],
        "Alteration Quantity (AQ)",
        "AQ",
        f"{prefix}_aq.png"
    )

    plot_metric(
        df1["epoch"], df1["cluster_loss"],
        df2["epoch"], df2["cluster_loss"],
        "Cluster Loss",
        "Loss",
        f"{prefix}_cluster_loss.png"
    )


def plot_training_losses_separate(json_unet1, json_unet2, prefix):

    with open(json_unet1) as f:
        loss1 = pd.DataFrame(json.load(f)).sort_values("epoch")

    with open(json_unet2) as f:
        loss2 = pd.DataFrame(json.load(f)).sort_values("epoch")

    losses = {
        "Discriminator_loss": "Discriminator Loss",
        "Mapping_loss": "Mapping Loss",
        "G_loss": "Generator Loss",
        "loss_change": "Change Loss"
    }

    for key, title in losses.items():

        plot_metric(
            loss1["epoch"], loss1[key],
            loss2["epoch"], loss2[key],
            title,
            "Loss",
            f"{prefix}_{key}.png"
        )



def _smooth_series(series, window=21, method="mean"):
    """
    Smooth a pandas Series using a centered rolling window.

    Args:
        series: pandas Series
        window: smoothing window size
        method: 'mean' or 'median'

    Returns:
        Smoothed pandas Series
    """
    if method == "median":
        return series.rolling(window=window, center=True, min_periods=1).median()
    elif method == "mean":
        return series.rolling(window=window, center=True, min_periods=1).mean()
    else:
        raise ValueError("method must be 'median' or 'mean'")


def _plot_thesis_metric(
    x1, y1,
    x2, y2,
    title,
    ylabel,
    save_path=None,
    smooth_window=21,
    smooth_method="mean",
    figsize=(7, 4.5),
    use_symlog=False,
    start_epoch=0,
    ylim=None
):
    """
    Plot a single thesis-style metric or loss curve for UNet1 vs UNet2.
    """
    df_plot_1 = pd.DataFrame({"epoch": x1, "value": y1}).sort_values("epoch")
    df_plot_2 = pd.DataFrame({"epoch": x2, "value": y2}).sort_values("epoch")

    if start_epoch > 0:
        df_plot_1 = df_plot_1[df_plot_1["epoch"] >= start_epoch]
        df_plot_2 = df_plot_2[df_plot_2["epoch"] >= start_epoch]

    y1_s = _smooth_series(df_plot_1["value"], window=smooth_window, method=smooth_method)
    y2_s = _smooth_series(df_plot_2["value"], window=smooth_window, method=smooth_method)

    plt.figure(figsize=figsize)

    plt.plot(df_plot_1["epoch"], y1_s, linewidth=2.5, label="UNet1")
    plt.plot(df_plot_2["epoch"], y2_s, linewidth=2.5, label="UNet2")

    plt.title(title, fontsize=13)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)

    if use_symlog:
        plt.yscale("symlog", linthresh=1) # for G_loss
        # plt.yscale("symlog", linthresh=1e-3)

    if ylim is not None:
        plt.ylim(ylim)

    plt.grid(True, alpha=0.3)
    plt.legend(frameon=False)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_convergence_metrics_thesis_separate(
    csv_unet1,
    csv_unet2,
    prefix,
    setting_title="Frozen Encoder: UNet1 vs UNet2",
    smooth_window=21,
    smooth_method="median",
    start_epoch=0,
):
    """
    Create 3 separate thesis-style convergence figures:
      - Maximum Wasserstein Distance
      - Alteration Quantity (AQ)
      - Cluster Loss

    Notes:
      - All curves use the same smoothing window for consistency.
      - These metrics are assumed to be logged every 5 epochs.
    """
    df1 = pd.read_csv(csv_unet1).sort_values("epoch")
    df2 = pd.read_csv(csv_unet2).sort_values("epoch")

    _plot_thesis_metric(
        df1["epoch"], df1["max_distance"],
        df2["epoch"], df2["max_distance"],
        title=f"{setting_title} — Mean Wasserstein Distance (WD)",
        ylabel="WD",
        save_path=f"{prefix}_wd.png",
        smooth_window=smooth_window,
        smooth_method=smooth_method,
        use_symlog=True,
        start_epoch=start_epoch,
    )

    _plot_thesis_metric(
        df1["epoch"], df1["label_change"],
        df2["epoch"], df2["label_change"],
        title=f"{setting_title} — Alteration Quantity (AQ)",
        ylabel="AQ",
        save_path=f"{prefix}_aq.png",
        smooth_window=smooth_window,
        smooth_method=smooth_method,
        start_epoch=start_epoch,
    )

    _plot_thesis_metric(
        df1["epoch"], df1["cluster_loss"],
        df2["epoch"], df2["cluster_loss"],
        title=f"{setting_title} — Cluster Loss",
        ylabel="Loss",
        save_path=f"{prefix}_cluster_loss.png",
        smooth_window=smooth_window,
        smooth_method=smooth_method,
        # start_epoch=start_epoch,
        start_epoch=100,
        ylim=(0, 0.03),
    )


def plot_training_losses_thesis_separate(
    json_unet1,
    json_unet2,
    prefix,
    setting_title="Frozen Encoder: UNet1 vs UNet2",
    smooth_window=21,
    smooth_method="median",
    start_epoch=0,
):
    """
    Create separate thesis-style plots for the main training losses:
      - Discriminator Loss
      - Mapping Loss
      - Generator Loss
      - Change Loss

    Notes:
      - Uses the same smoothing window across plots for consistency.
      - Smoothing is for visualization only.
    """
    with open(json_unet1, "r", encoding="utf-8") as f:
        loss1 = pd.DataFrame(json.load(f)).sort_values("epoch")

    with open(json_unet2, "r", encoding="utf-8") as f:
        loss2 = pd.DataFrame(json.load(f)).sort_values("epoch")

    losses = {
        "Discriminator_loss": "Discriminator Loss",
        "Mapping_loss": "Mapping Loss",
        "G_loss": "Total Mapping Objective", # the combined optimization objective consisting of mapping, cluster, and change terms
        "loss_change": "Change Loss",
    }

    for key, pretty_name in losses.items():
        if key not in loss1.columns or key not in loss2.columns:
            print(f"Skipping '{key}' because it was not found in both files.")
            continue

        if pretty_name == "Total Mapping Objective":
            pretty_name = "MC Objective"

        _plot_thesis_metric(
            loss1["epoch"], loss1[key],
            loss2["epoch"], loss2[key],
            title=f"{setting_title} — {pretty_name}",
            ylabel=r"Total MC objective $\mathcal{L}_{\mathrm{MC}}$",
            save_path=f"{prefix}_{key}.png",
            smooth_window=smooth_window,
            smooth_method=smooth_method,
            # start_epoch=start_epoch,
            start_epoch=30,
            ylim=(0, 0.03),
        )

def plot_pie_chart_from_dict(pie_data: dict, title: str):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    fig.suptitle(title, fontsize=16, fontweight="bold")

    axes = axes.flatten()

    for ax, (cluster, diagnosis_counts) in zip(axes, pie_data.items()):
        labels = diagnosis_counts.keys()
        values = diagnosis_counts.values()

        ax.pie(
            values,
            labels=labels,
            autopct="%1.1f%%",
            startangle=90
        )

        total = sum(values)
        ax.set_title(f"Cluster {cluster} | n={total}")
        ax.axis("equal")

    plt.tight_layout()
    plt.show()
