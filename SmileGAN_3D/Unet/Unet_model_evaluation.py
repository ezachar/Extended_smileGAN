import os
import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import structural_similarity as ssim
from Unet_trainer import Trainer
from SmileGAN_3D.visualization_functions import plot_training_and_validation_loss, plot_images_row


class Model_evaluator(Trainer):
    def __init__(self, batchsize, datasets_dir_path, training_data_dir, validation_data_dir, trained_unets_dir_path,
                 loss_fn, noise_fn, epochs, patience, lr, model_name, random_seed=0):
        super().__init__(batchsize, datasets_dir_path, training_data_dir, validation_data_dir, trained_unets_dir_path,
                 loss_fn, noise_fn, epochs, patience, lr, random_seed=random_seed)
        self.model_name = model_name

        # Load the trained model provided
        chk_path = os.path.join(self.trained_unets_dir_path, self.model_name)
        self._load(chk_path, self.device)

    @staticmethod
    def compute_mse(pred, target):
        """Compute Mean Squared Error (MSE)."""
        return F.mse_loss(pred, target).item()

    @staticmethod
    def compute_psnr(pred, target, eps=1e-8):
        """Compute Peak Signal-to-Noise Ratio (PSNR)."""
        mse = Model_evaluator.compute_mse(pred, target)
        max_pixel = 1.0  # Assuming the pixel values are normalized between 0 and 1
        psnr = 20 * np.log10(max_pixel / (np.sqrt(mse) + eps))
        return psnr

    @staticmethod
    def compute_ssim(pred, target):
        """Compute Structural Similarity Index (SSIM)."""
        pred_np = pred.detach().cpu().numpy().squeeze()
        target_np = target.detach().cpu().numpy().squeeze()

        if pred_np.ndim == 5:  # batch of 3D volumes: (B, C, D, H, W)
            scores = []
            for p, t in zip(pred_np, target_np):
                score = ssim(p.squeeze(), t.squeeze(), data_range=t.max() - t.min())
                scores.append(score)
            return np.mean(scores)
        else:  # single volume
            return ssim(pred_np.squeeze(), target_np.squeeze(), data_range=target_np.max() - target_np.min())

    # Call after model has been loaded
    def plot_losses(self, save_plot=False):
        if save_plot:
            plot_path = os.path.join(self.trained_unets_dir_path, f'loss_plot_{self.model_name}.png')
            plot_training_and_validation_loss(self.training_loss, self.validation_loss, apply_smoothing=True,
                                              smoothing_sigma=2, figsize=(10, 4), save_path=plot_path)
        else:
            plot_training_and_validation_loss(self.training_loss, self.validation_loss, apply_smoothing=True,
                                              smoothing_sigma=2, figsize=(10, 4))

    # Call after model has been loaded
    def evaluate_model(self):
        mse_list, psnr_list, ssim_list = [], [], []

        with torch.no_grad():
            for eval_data in self.validation_dataset:
                eval_data = eval_data.to(self.device)
                outputs = self.predict(eval_data).to(self.device)
                mse = self.compute_mse(outputs, eval_data)
                psnr = self.compute_psnr(outputs, eval_data)
                ssim_value = self.compute_ssim(outputs, eval_data)

                mse_list.append(mse)
                psnr_list.append(psnr)
                ssim_list.append(ssim_value)

        avg_mse = np.mean(mse_list) # Close to 0 (e.g., 0.0001, 0.001)
        avg_psnr = np.mean(psnr_list) # Above 30 dB is decent, above 40 dB is very good.
        avg_ssim = np.mean(ssim_list) # Above 0.90 is good, above 0.95 is excellent.

        print(f"Avg MSE: {avg_mse:.4f}, Avg PSNR: {avg_psnr:.4f}, Avg SSIM: {avg_ssim:.4f}")

    def find_pixel_scale(self):
        training_pixels = np.concatenate([img.flatten() for img in self.training_dataset])
        train_vmin, train_vmax = np.percentile(training_pixels, [1, 99])

        validation_pixels = np.concatenate([img.flatten() for img in self.validation_dataset])
        val_vmin, val_vmax = np.percentile(validation_pixels, [1, 99])

        return min(train_vmin, val_vmin), max(train_vmax, val_vmax)


    def plot_predictions(self, subject_idx, subject_slice=70, seed=None, use_training_set=True):
        """
        Plot one qualitative denoising example:
        original training sample -> noisy input -> reconstructed output.

        For strong_noise, the cutout box is forced to intersect the displayed slice
        so that the cutout is visible in the plotted noisy image.
        """

        self.model.eval()

        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)


        if use_training_set:
            clean_sample = torch.from_numpy(
                self.training_dataset.data[subject_idx]
            ).unsqueeze(0).float()
            plot_title = f"Model: {self.model_name} - Subject: {subject_idx} - Train dataset"
        else:
            clean_sample = torch.from_numpy(
                self.validation_dataset.data[subject_idx]
            ).unsqueeze(0).float()
            plot_title = f"Model: {self.model_name} - Subject: {subject_idx} - Validation dataset"

        noisy_sample = self.noise_function(clean_sample.clone())

        with torch.no_grad():
            prediction = self.model(noisy_sample.to(self.device)).cpu()

        images = [
            clean_sample[0, 0, :, subject_slice, :],
            noisy_sample[0, 0, :, subject_slice, :],
            prediction[0, 0, :, subject_slice, :]
        ]

        vmin, vmax = 0.0, 0.8244651556015015

        titles = [
            "Original",
            "Noisy input",
            "Reconstruction"
        ]

        plot_images_row(plot_title, images, titles, vmin, vmax)



def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    # define where trained unets will be stored
    unets_folder = os.path.join(project_root, 'trained_unet_models')
    os.makedirs(unets_folder, exist_ok=True)
    # provide datasets folder, in this case it's provided that Datasets is under the project root folder
    datasets_dir_path = os.path.join(project_root, 'Datasets')

    model_name = 'unet1'

    Evaluator = Model_evaluator(batchsize=10, datasets_dir_path=datasets_dir_path, training_data_dir='Scaled_train_data', validation_data_dir='Scaled_test_data', trained_unets_dir_path=unets_folder, loss_fn='mse', noise_fn='gaussian', epochs=50, patience=10, lr=0.001, model_name=model_name)

    # Evaluator.plot_losses()
    Evaluator.evaluate_model()
    # Evaluator.plot_predictions()

    subject_idx = 710
    subject_slice = 70
    seed = 0

    Evaluator.plot_predictions(subject_idx=subject_idx, subject_slice=subject_slice, seed=seed, use_training_set=True)


if __name__ == "__main__":
    main()

