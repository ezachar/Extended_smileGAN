from SmileGAN_3D.custom_smileGAN.custom_utils import lsort
from SmileGAN_3D.custom_smileGAN.image_dataloader import Load_numpy_batch

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
import random
import os 


def window_intensity_normalization(input_image, upper_percentile):
    """
    Clips and normalizes a 3D image to [0, 1] based on intensity windowing.

    Args:
        input_image (SimpleITK.Image): The input 3D image.
        upper_percentile (float): The upper intensity percentile for clipping calculated from the train and test datasets.

    Returns:
        np.ndarray: Normalized image as a NumPy array with intensities in [0, 1].
    """
    intensity_transform = sitk.IntensityWindowingImageFilter()
    intensity_transform.SetWindowMinimum(WindowMinimum=0)
    intensity_transform.SetWindowMaximum(WindowMaximum=upper_percentile)
    intensity_transform.SetOutputMinimum(0.0)
    intensity_transform.SetOutputMaximum(1.0)
    final_image = sitk.Cast(intensity_transform.Execute(input_image), sitk.sitkFloat32) 

    return sitk.GetArrayFromImage(final_image)

def dataset_normalization(train_data_dir, test_data_dir, output_train_dir, output_test_dir):
    """
    Performs intensity normalization on the train and test datasets

    Args:
        train_data_dir (str): Directory containing train dataset
        test_data_dir (str): Directory containing test dataset
        output_train_dir (str): Directory where scaled train dataset will be saved
        output_test_dir (str): Directory where scaled test dataset will be saved

    Returns:
        None
    """
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    datasets_folder = os.path.join(project_root, 'Datasets')

    output_train_dir = os.path.join(datasets_folder, output_train_dir)
    output_test_dir = os.path.join(datasets_folder, output_test_dir)

    os.makedirs(output_train_dir, exist_ok=True)
    os.makedirs(output_test_dir, exist_ok=True)

    # Load train dataset
    train_data_path = os.path.join(datasets_folder, train_data_dir)
    train_list = lsort(train_data_path)
    train_dataset = Load_numpy_batch(train_data_path, train_list, 25)

    # Load test dataset
    test_data_path = os.path.join(datasets_folder, test_data_dir)
    test_list = lsort(test_data_path)
    test_dataset = Load_numpy_batch(test_data_path, test_list, 25)

    # calculate the 99.5 percentile from both train and test dataset
    upper_percentile = max(np.percentile(train_dataset, 99.5), np.percentile(test_dataset, 99.5))

    # normalize train dataset
    for idx, train_subject in enumerate(train_list):
        train_subject_path = os.path.join(train_data_path, train_subject)
        train_subject_img = np.load(train_subject_path)
        train_subject_img = sitk.GetImageFromArray(np.squeeze(train_subject_img))
        train_normalized_subject = window_intensity_normalization(train_subject_img, float(upper_percentile))
        train_normalized_subject = np.expand_dims(train_normalized_subject, axis=0)
        train_normalized_path = os.path.join(output_train_dir, f'image_{idx}.npy')
        np.save(train_normalized_path, train_normalized_subject)

    # normalize test dataset
    for idx, test_subject in enumerate(test_list):
        test_subject_path = os.path.join(test_data_path, test_subject)
        test_subject_img = np.load(test_subject_path)
        test_subject_img = sitk.GetImageFromArray(np.squeeze(test_subject_img))
        test_normalized_subject = window_intensity_normalization(test_subject_img, float(upper_percentile))
        test_normalized_subject = np.expand_dims(test_normalized_subject, axis=0)
        test_normalized_path = os.path.join(output_test_dir, f'image_{idx}.npy')
        np.save(test_normalized_path, test_normalized_subject)


def showcase_normalization(before_normalization_dir, after_normalization_dir):
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    datasets_folder = os.path.join(project_root, 'Datasets')

    before_data_dir = os.path.join(datasets_folder, before_normalization_dir)
    before_list = lsort(before_data_dir)

    after_data_dir = os.path.join(datasets_folder, after_normalization_dir)
    after_list = lsort(after_data_dir)

    random_subject = random.randint(0, len(before_list) - 1)

    before_subject = np.load(os.path.join(before_data_dir, before_list[random_subject]))
    after_subject = np.load(os.path.join(after_data_dir, after_list[random_subject]))

    fig, (ax1, ax2) = plt.subplots(1,2, figsize=(12, 6))
    ax1.imshow(before_subject[0, :, 70, :])
    ax1.set_title(f'before normalization for subject {random_subject}')
    ax2.imshow(after_subject[0, :, 70, :])
    ax2.set_title(f'after normalization for subject {random_subject}')
    plt.tight_layout()
    plt.show()
