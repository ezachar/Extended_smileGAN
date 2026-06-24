import os
from util_functions import create_covariates, get_cluster_counts, clustering_confidence, clustering_entropy
from visualize_t_tests import VizOptions, visualize_voxel_wise_t_tests


def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))  # SmileGAN_main
    datasets_folder = os.path.join(project_root, 'Datasets')

    # Needed data paths
    diagnosis_path = os.path.join(datasets_folder, 'SmileGAN_3D_training_data.csv')
    unscaled_dataset_path = os.path.join(datasets_folder, 'Batch_train_data')
    # clustering_results = os.path.join(project_root, "smileGAN_withoutEncoder", "smile1", "clustering_result.csv")
    clustering_results = os.path.join(project_root, "smileGAN_withoutEncoder", "smile1", "clustering_result.csv")
    use_covariates = False

    if use_covariates:
        # Covariate data path
        covariate_data_path = os.path.join(datasets_folder, 'Covariate_from_train_data.csv')
        covariates = create_covariates(4, covariate_data_path, clustering_results)
    else:
        covariates = None

    opts = VizOptions(use_roi_gate=True, crop_to_mask=True)

    slices = (40, (28, 35, 42))

    visualize_voxel_wise_t_tests(unscaled_dataset_path, diagnosis_path, clustering_results, opts, slices, covariates)

    # print(get_cluster_counts(clustering_results))
    # print(clustering_confidence(clustering_results))
    # print(clustering_entropy(clustering_results))



if __name__ == "__main__":
    main()