import pandas as pd

from SmileGAN_3D.prepare_dataset.prepare_adni2_dataset import Adni_testset, Adni2_dataset
from SmileGAN_3D.custom_smileGAN.custom_utils import lsort

import nibabel as nib
import numpy as np
import shutil
import glob 
import os

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()


def prepare_data_list_from_single_folder(img_dir, img_list):
    """
    Prepares 1 folder of images to npy format given an output_dir(img_dir) and a list of the sorted file names of the folder we want to prepare(img_list)
    """
    for img in range(len (img_list)):
            print("Now preparing image: ", img)

            temp_img = nib.load(img_list[img]).get_fdata()
            temp_img = scaler.fit_transform(temp_img.reshape(-1, temp_img.shape[-1])).reshape(temp_img.shape)

            crop_img = temp_img[0:90, 0:108, 0:90]
            # [1, 90, 108, 90]
            exp_img = np.expand_dims(crop_img, axis=0)

            if not os.path.exists(img_dir):
                os.makedirs(img_dir)
            np.save(img_dir + '/image_' + str(img) + '.npy', exp_img)

def prepare_data_list(data_folder_path, data_batches):
    """
    Converts and saves sorted image files into .npy format.

    Args:
        data_folder_path (str): Directory where the processed .npy files will be stored.
        data_batches (list[list[str]]): A list of lists, where each sublist contains sorted paths to image files from corresponding Batch_i folder.

    Returns:
        None
    """
    img_counter = 0  # Tracks the number of images processed

    for batch_idx, batch in enumerate(data_batches):
        for img_idx, img_path in enumerate(batch):
            print(f"Processing image {img_counter}: {img_path}")

            # Load image using NiBabel
            img_data = nib.load(img_path).get_fdata()

            # Crop the image to the required dimensions [80, 96, 80]
            cropped_img = img_data[0:80, 1:97, 0:80]

            # Expand dimensions to [1, 80, 96, 80]
            expanded_img = np.expand_dims(cropped_img, axis=0)

            # Define save path
            save_path = os.path.join(data_folder_path, f'image_{img_counter}.npy')

            # Save the processed image as a .npy file
            np.save(save_path, expanded_img)

            img_counter += 1  # Increment counter

    print(f"Processing complete. {img_counter} images saved.")

def prepare_dataset(output_dir, data_dir):
    """
    Prepares the dataset by collecting image paths from multiple batches,
    processing them, and saving them in npy. format

    Args:
        output_dir: The directory where processed images will be saved
        data_dir: The directory where processed images are retrieved from

    Returns:
        None
    """
    os.makedirs(output_dir, exist_ok=True)  # Create directory if it doesn't exist
    # List to store image file paths from all batches
    all_batches = []

    # Loop through all 6 batches and collect image file paths
    for batch_idx in range(6):
        batch_path = f'{data_dir}/Batch_{batch_idx + 1}/'
        image_paths = sorted(glob.glob(batch_path + '*T1_LPS_N4_brain_muse-ss_Mean_fastbc_muse_seg_dramms-0.3_RAVENS_150_s2_DS.nii.gz'))  # Get sorted image files
        all_batches.append(image_paths)

    # Process and save images into the output directory
    prepare_data_list(output_dir, all_batches)


def build_training_dataset(formatted_data_path, output_dir_train, output_dir_test, all_data_path, train_data_path, datasets_folder):
    """
    Builds a dataset using .npy formatted files (not normalized)

    Args:
        formatted_data_path: Directory where processed .npy images are stored.
        output_dir_train: Folder where train dataset will be saved.
        output_dir_test: Folder where test dataset will be saved.
        all_data_path: Path to file containing main variables (extracted from main ISTAGING csv)
        train_data_path: Path to file containing sample data used for training the Smile-GAN model
        datasets_folder: Folder containing all datasets

    Returns:
        None
    """
    # Create directories if they don't exist
    os.makedirs(output_dir_train, exist_ok=True) # previously Dataset_enc/Batch_all_final
    os.makedirs(output_dir_test, exist_ok=True) # previously Dataset_enc/ADNI2_testset

    # returns a sorted list of the .npy file names
    sorted_filepaths = lsort(formatted_data_path)

    # Get indexes for training and testing SmileGAN_3D
    adni2_indexes = Adni2_dataset(all_data_path, train_data_path, datasets_folder) # Training dataset indexes from 'ADNI2' and 'ADNIGO' SmileGAN_3D
    other_indexes = Adni_testset(all_data_path, train_data_path, datasets_folder) # Test dataset indexes

    def copy_files(index_list, destination):
        """Helper function to copy selected files to a destination directory."""
        for img_index in index_list:
            src = os.path.join(formatted_data_path, sorted_filepaths[img_index])
            print(f"Copying {src} -> {destination}")
            shutil.copy(src, destination)

    # Copy ADNI2 images to training dataset
    copy_files(adni2_indexes, output_dir_train)

    # Copy non-ADNI2 images to test dataset
    copy_files(other_indexes, output_dir_test)


def build_smileGAN_dataset(data_path: str) -> pd.DataFrame:
    """
    Builds a Dataframe dataset using .csv data (not normalized)

    Args:
        data_path (str): Path to the cvs file

    Returns:
        Dataframe dataset
    """
    data = pd.read_csv(data_path)
    return pd.concat([data.iloc[:300], data.iloc[-600:]], ignore_index=True)