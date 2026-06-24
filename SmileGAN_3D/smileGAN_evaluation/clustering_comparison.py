import os
import numpy as np

from clustering_comparison_utils import (
    compare_clusterings,
    print_clustering_summary,
    save_clustering_results,
    get_cluster_labels_values,
    generate_clustering_interpretation,
    export_results_as_text,
    extract_patient_diagnosis_per_label,
    print_cluster_diagnosis_summary
)
from clustering_eval_plots import (
    plot_ari_heatmap,
    plot_confusion_matrix,
    plot_all_confusion_matrices,
    plot_confusion_matrix_normalized,
    plot_all_confusion_matrices_normalized,
    plot_stacked_bars_from_dicts
)
from SmileGAN_3D.visualization_functions import plot_pie_chart_from_dict


def evaluation_plots(output_dir:str, clustering_results: list[np.ndarray], run_names: list[str], normalized: bool = True):
    results = compare_clusterings(
        clustering_results=clustering_results,
        run_names=run_names
    )

    if normalized:
        output_dir_eval_plots_norm = os.path.join(output_dir, "clustering_comparison_results_normalized")
        plot_normalized_eval_plots(results, output_dir_eval_plots_norm)
    else:
        output_dir_eval_plots = os.path.join(output_dir, "clustering_comparison_results")
        plot_eval_plots(results, output_dir_eval_plots)


def plot_eval_plots(results: dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    plot_ari_heatmap(
        results,
        output_path=os.path.join(output_dir, "pairwise_ari_heatmap.png")
    )

    best_cm = results["pairwise_confusion_matrices"][
        "Frozen_Encoder_UNet2_vs_Joint_Encoder_UNet2"
    ]

    plot_confusion_matrix(
        best_cm,
        title="Aligned Confusion Matrix: Frozen Encoder UNet2 vs Joint Encoder UNet2",
        output_path=os.path.join(output_dir, "best_pair_confusion_matrix.png")
    )

    plot_all_confusion_matrices(
        results,
        output_path=os.path.join(output_dir, "all_confusion_matrices_panel.png")
    )


def plot_normalized_eval_plots(results: dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    plot_ari_heatmap(
        results,
        output_path=os.path.join(output_dir, "pairwise_ari_heatmap.png")
    )

    best_cm = results["pairwise_confusion_matrices"][
        "Frozen_Encoder_UNet2_vs_Joint_Encoder_UNet2"
    ]

    plot_confusion_matrix_normalized(
        best_cm,
        title="Aligned Confusion Matrix: Frozen Encoder UNet2 vs Joint Encoder UNet2",
        output_path=os.path.join(output_dir, "best_pair_confusion_matrix_normalized.png")
    )

    plot_all_confusion_matrices_normalized(
        results,
        output_path=os.path.join(output_dir, "all_confusion_matrices_panel_normalized.png")
    )


def extract_diagnosis_statistics(diagnosis_csv_path: str, clustering_result_paths: list[str], titles: list[str]):
    for cluster_path, title in zip(clustering_result_paths, titles):
        cluster_diagnosis, patient_diagnosis = extract_patient_diagnosis_per_label(cluster_path, diagnosis_csv_path)

        summary_df = plot_stacked_bars_from_dicts(
            cluster_diagnosis_dict=cluster_diagnosis,
            patient_diagnosis_dict=patient_diagnosis,
            title=title
        )

        print_cluster_diagnosis_summary(summary_df)

        # plot_pie_chart_from_dict(cluster_diagnosis, "Diagnosis Distribution per Cluster")



project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

smile_withEncoder_folder = os.path.join(project_root, "smileGAN_withEncoder")
smile_withoutEncoder_folder = os.path.join(project_root, "smileGAN_withoutEncoder")

diagnosis_csv_path = os.path.join(project_root, "Datasets", "SmileGAN_3D_training_data.csv")

frozen_results_path_1 = os.path.join(smile_withoutEncoder_folder, "smile1", "clustering_result.csv")
frozen_results_path_2 = os.path.join(smile_withoutEncoder_folder, "smile2", "clustering_result.csv")

joint_results_path_1 = os.path.join(smile_withEncoder_folder, "smile1", "clustering_result.csv")
joint_results_path_2 = os.path.join(smile_withEncoder_folder, "smile2", "clustering_result.csv")

labels_run1 = get_cluster_labels_values(frozen_results_path_1)
labels_run2 = get_cluster_labels_values(frozen_results_path_2)
labels_run3 = get_cluster_labels_values(joint_results_path_1)
labels_run4 = get_cluster_labels_values(joint_results_path_2)


output_dir = os.path.join(project_root, "SmileGAN_3D", "smileGAN_evaluation", "smileGAN_eval_results")

clustering_results = [
    labels_run1,
    labels_run2,
    labels_run3,
    labels_run4
]

run_names = [
    "Frozen_Encoder_UNet1",
    "Frozen_Encoder_UNet2",
    "Joint_Encoder_UNet1",
    "Joint_Encoder_UNet2"
]

### Eval plots ###

# evaluation_plots(output_dir, clustering_results, run_names)

### END Eval plots ###


### Get AD/MCI statistics/plots ###


cluster_result_paths = [
    frozen_results_path_1,
    frozen_results_path_2,
    joint_results_path_1,
    joint_results_path_2
]

titles = [
    "Diagnosis Distribution per Cluster - Frozen Encoder UNet1",
    "Diagnosis Distribution per Cluster - Frozen Encoder UNet2",
    "Diagnosis Distribution per Cluster - Joint Encoder UNet1",
    "Diagnosis Distribution per Cluster - Joint Encoder UNet2"
]


extract_diagnosis_statistics(diagnosis_csv_path, cluster_result_paths, titles)

### END AD/MCI statistics/plots ###


