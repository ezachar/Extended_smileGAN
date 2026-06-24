import os
from SmileGAN_3D.prepare_dataset.prepare_smileGAN_dataset import prepare_dataset, build_training_dataset
from SmileGAN_3D.prepare_dataset.scale_normalization import dataset_normalization, showcase_normalization
from SmileGAN_3D.custom_smileGAN.Smile_GAN_clustering_custom import cross_validated_clustering_3d, single_model_clustering_3d
import torch
import pandas as pd


def run_model(prepare_datasets: bool, is_Encoder_frozen: bool, covariate: bool):
        # Get the absolute path of the project root
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # Current script's directory

        # Define dataset paths
        datasets_folder = os.path.join(project_root, 'Datasets')  # Folder containing all datasets
        all_data_path = os.path.join(datasets_folder,
                                     'ADNI_MRI_vars.v1.csv')  # Contains main variables (extracted from main ISTAGING csv)
        train_data_path = os.path.join(datasets_folder,
                                       'Smile-GAN_traindata.csv')  # Contains sample data used for training the Smile-GAN model
        processed_files_path = os.path.join(datasets_folder,
                                            'Batch_all_files')  # Folder where processed images from all batch files will be saved

        train_dataset_pre_scaling = os.path.join(datasets_folder, 'Batch_train_data')
        test_dataset_pre_scaling = os.path.join(datasets_folder, 'Batch_test_data')

        if prepare_datasets:
                prepare_dataset(processed_files_path, datasets_folder)
                build_training_dataset(processed_files_path, train_dataset_pre_scaling, test_dataset_pre_scaling,
                                       all_data_path, train_data_path, datasets_folder)
                dataset_normalization(train_data_dir='Batch_train_data', test_data_dir='Batch_test_data', output_train_dir='Scaled_train_data', output_test_dir='Scaled_test_data')
                showcase_normalization(before_normalization_dir='Batch_train_data', after_normalization_dir='Scaled_train_data')


        trained_unet_path = os.path.join(project_root, 'trained_unet_models', 'unet2')
        diagnosis_path = os.path.join(datasets_folder, 'SmileGAN_3D_training_data.csv')
        dataset_path = os.path.join(datasets_folder, 'Scaled_train_data')

        if is_Encoder_frozen:
                use_lr_schedulers = False
                output_dir = os.path.join(project_root, 'smileGAN_withoutEncoder', 'smile2')
                os.makedirs(output_dir, exist_ok=True)
        else:
                use_lr_schedulers = True
                output_dir = os.path.join(project_root, 'smileGAN_withEncoder', 'smile3')
                os.makedirs(output_dir, exist_ok=True)

        # Load Covariate Data
        if covariate:
                covariate_path = os.path.join(datasets_folder, 'Covariate_from_train_data.csv')
                covariate_data = pd.read_csv(covariate_path)
        else:
                covariate_data = None

        if torch.cuda.is_available():
                print("CUDA is available! Training on GPU...")
        else:
                print("CUDA is not available. Training on CPU...")

        # Define hyperparameters
        ncluster = 4
        start_saving_epoch = 3500
        max_epoch = 4000
        WD = 1
        # AQ for fraction=1 --> 30
        # for fraction 0.8 --> 24
        AQ = 30
        cluster_loss = 0.003

        single_model_clustering_3d(ncluster, 1, start_saving_epoch, max_epoch, output_dir, WD, AQ, cluster_loss,
                                   is_Encoder_frozen,
                                   trained_unet_path, diagnosis_path, dataset_path, use_lr_schedulers,
                                   covariate=covariate_data, batchSize=20, lipschitz_k=0.5)

        # cross_validated_clustering_3d(ncluster, 3, 0.8, start_saving_epoch, max_epoch, output_dir, WD, AQ, cluster_loss,
        # 	'highest_matching_clustering', is_Encoder_frozen, trained_unet_path, diagnosis_path, dataset_path, covariate=covariate_data, batchSize=20, lipschitz_k=0.25)



if __name__ == '__main__':
        prepare_datasets = False
        is_Encoder_frozen = False
        covariate = False

        run_model(prepare_datasets=prepare_datasets, is_Encoder_frozen=is_Encoder_frozen, covariate=covariate)



