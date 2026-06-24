# 3D Smile-GAN Project

This repository contains the code used for training and evaluating the 3D Smile-GAN framework.

## Setup

Before executing any code, the required Python packages must be installed from the `requirements.txt` file.

It is recommended to create and activate a virtual environment first.

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Alternatively, if a virtual environment has already been created and activated, run:

```bash
pip install -r requirements.txt
```

The rest of the code should only be executed after the required packages have been installed successfully.

## Dataset Structure

The project expects a main `Datasets/` directory containing the volumetric neuroimaging data and the required metadata files.

Inside the `Datasets/` folder, the MRI data should be organized into batch folders:

```text
Datasets/
├── Batch_1/
│   ├── subject_001.nii.gz
│   ├── subject_002.nii.gz
│   └── ...
├── Batch_2/
│   ├── subject_XXX.nii.gz
│   └── ...
├── Batch_i/
│   └── ...
├── SmileGAN_3D_training_data.csv
├── Smile-GAN_traindata.csv
└── ADNI_MRI_vars.v1.csv
```

Each `Batch_i/` folder should contain `.nii.gz` data files.

The `i` in `Batch_i` represents the number of batch folders needed for smooth creation of the final processed data. The data can be split into as many batch folders as needed depending on the size of the dataset and the requirements of the preprocessing workflow.

The `Datasets/` folder should also contain the following CSV files:

```text
SmileGAN_3D_training_data.csv
Smile-GAN_traindata.csv
ADNI_MRI_vars.v1.csv
```

These files are required for loading subject-level information, training metadata, and MRI-related variables used by the Smile-GAN training and evaluation pipeline.

## Key Structural Files

The most important project files are listed below.

### Main Training File

```text
SmileGAN_3D/SmileGAN_custom_main.py
```

This file contains the main code for training the 3D Smile-GAN model. It is the primary entry point for configuring and launching model training.

### Voxel-Wise Statistical Evaluation

```text
SmileGAN_3D/smileGAN_voxel_wise_evaluation/interpret_results.py
```

This file can be used to visualize the voxel-wise statistical analysis performed on the trained models. It is used for interpreting the anatomical differences identified through statistical comparison between control subjects and the discovered patient subtypes.

### Clustering Comparison and Model Statistics

```text
SmileGAN_3D/smileGAN_evaluation/clustering_comparison.py
```

This file is used to gather statistics regarding the trained models. It supports comparison of clustering outputs across different trained configurations and helps evaluate the stability and consistency of the discovered subtype assignments.

### Training Plot and Metric Visualization

```text
SmileGAN_3D/smileGAN_evaluation/visualize_evaluation_plots.py
```

This file is used to visualize training plots and metrics. It can be used to inspect the optimization behavior of trained models, including convergence-related metrics and loss curves.

## General Workflow

A typical workflow is:

1. Create and activate a virtual environment.
2. Install the required packages:

```bash
pip install -r requirements.txt
```

3. Place the `.nii.gz` MRI files inside the appropriate `Datasets/Batch_i/` folders.
4. Ensure that the required CSV files are present in the `Datasets/` directory:

   * `SmileGAN_3D_training_data.csv`
   * `Smile-GAN_traindata.csv`
   * `ADNI_MRI_vars.v1.csv`
5. Run the main training file:

```bash
python SmileGAN_3D/SmileGAN_custom_main.py
```

6. After training, use the evaluation scripts to inspect clustering behavior, training metrics, and voxel-wise statistical results.

## Notes

The project assumes that the dataset directory and required CSV files are correctly placed before training or evaluation is executed.

The batch folder structure is important because the `.nii.gz` files are expected to be read from the `Datasets/Batch_i/` directories during data preparation.

Make sure all required files are available before running the main training script or any evaluation scripts.
