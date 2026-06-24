from Unet_model import define_Linear_Unet
from Noise_functions import NoiseFunctions
from SmileGAN_3D.custom_smileGAN.custom_utils import lsort, split_files_by_diagnosis, compute_dataset_mean_std # , slack_notification
from SmileGAN_3D.custom_smileGAN.image_dataloader import Dataloader, Load_numpy_batch
from SmileGAN_3D.visualization_functions import plot_training_and_validation_loss, plot_log_scale_losses
from tqdm import tqdm

import torch
import numpy as np
import time
import os



class Trainer:
    def __init__(self, batchsize, datasets_dir_path, training_data_dir, validation_data_dir, trained_unets_dir_path, loss_fn, noise_fn, epochs, patience, lr, random_seed=0, scheduler=None):
        self.batchsize = batchsize
        self.datasets_dir_path = datasets_dir_path
        self.training_data_dir = training_data_dir
        self.validation_data_dir = validation_data_dir
        self.trained_unets_dir_path = trained_unets_dir_path
        self.loss_function = loss_fn
        self.noise_fn = noise_fn
        self.lr = lr
        self.random_seed = random_seed
        self.scheduler = scheduler

        self.model = None
        self.device = None
        self.optimizer = None
        self.epochs = epochs
        self.epoch = 0
        self.patience = patience

        self.init_parameters = {
            "batchsize": self.batchsize,
            "datasets_dir_path": self.datasets_dir_path,
            "training_data_dir": self.training_data_dir,
            "validation_data_dir": self.validation_data_dir,
            "trained_unets_dir_path": self.trained_unets_dir_path,
            "loss_fn": self.loss_function,
            "noise_fn": self.noise_fn,
            "epochs": self.epochs,
            "patience": self.patience,
            "lr": self.lr,
            "scheduler": self.scheduler,
            "random_seed": self.random_seed
        }

        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            print("CUDA is available! Training on GPU...")
        else:
            self.device = torch.device('cpu')
            print("CUDA is not available. Training on CPU...")

        self.training_loss = [] # optimization loss during training
        self.training_eval_loss = [] # evaluation loss on training set after epoch
        self.validation_loss = []

        self.create()

    def test_dataset_shapes(self, train_dataset, val_dataset):
        print("Train shape:", train_dataset.shape)
        print(
            "Train min/max/mean/std:",
            train_dataset.min(),
            train_dataset.max(),
            train_dataset.mean(),
            train_dataset.std()
        )

        print("Val shape:", val_dataset.shape)
        print(
            "Val min/max/mean/std:",
            val_dataset.min(),
            val_dataset.max(),
            val_dataset.mean(),
            val_dataset.std()
        )

        input("Press Enter to continue training...")


    def load_datasets(self):
        # load training dataset
        training_data_path = os.path.join(self.datasets_dir_path, self.training_data_dir)
        train_list = lsort(training_data_path)
        train_dataset = Load_numpy_batch(training_data_path, train_list, self.batchsize)
        training_dataset_iterable = Dataloader(train_dataset, self.random_seed, 1, self.batchsize)

        # load validation dataset
        validation_data_path = os.path.join(self.datasets_dir_path, self.validation_data_dir)
        val_list = lsort(validation_data_path)
        val_dataset = Load_numpy_batch(validation_data_path, val_list, self.batchsize)
        validation_dataset_iterable = Dataloader(val_dataset, self.random_seed, 1, self.batchsize, shuffle=False)

        # self.test_dataset_shapes(train_dataset, val_dataset)

        # Delete to free some memory as they are no longer used
        del train_dataset, val_dataset

        print(f"Loaded {len(training_dataset_iterable)} training samples.")
        print(f"Loaded {len(validation_dataset_iterable)} validation samples.\n")

        return training_dataset_iterable, validation_dataset_iterable

    def _get_loss_fn(self):
        if callable(self.loss_function):
            return self.loss_function

        name = self.loss_function.lower()
        if name == 'mse':
            return torch.nn.MSELoss()
        elif name == 'l1':
            return torch.nn.L1Loss()
        elif name == 'smoothl1':
            return torch.nn.SmoothL1Loss()
        else:
            raise ValueError(f"Unsupported loss function: {self.loss_function}")

    # can probably moved to noise functions file
    def _get_noise_function(self, name):
        if name == 'gaussian':
            return lambda x: NoiseFunctions.apply_noise(
                x,
                apply_gaussian=True,
                noise_factor=0.2
            )
        elif name == 'uniform':
            return lambda x: NoiseFunctions.apply_noise(
                x,
                apply_uniform=True,
                uniform_range=(-0.1, 0.1)
            )
        elif name == 'custom_gaussian':
            return lambda x: NoiseFunctions.apply_noise(
                x,
                apply_gaussian=True,
                gaussian_mean=0.0,
                gaussian_std=0.1
            )
        elif name == 'strong_noise':
            return lambda x: NoiseFunctions.apply_noise(
                x,
                apply_custom_gaussian=True,
                gaussian_mean=0.0,
                gaussian_std=0.1,
                apply_cutout=True,
                cutout_boxes=None,
                cutout_shape=(16, 24, 24),
                seed=self.random_seed
            )
        elif name is None:
            return lambda x: x  # No noise
        else:
            raise ValueError(f"Unsupported noise function: {name}")


    def create(self):
        # define model
        self.model = define_Linear_Unet(in_channels=1, out_channels=1).to(self.device)

        # define loss function
        self.reconstruction_loss = self._get_loss_fn()

        # define noise function
        self.noise_function = self._get_noise_function(self.noise_fn)

        # define optimizer
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        if not self.scheduler:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min', patience=3, factor=0.3)
            self.init_parameters['scheduler'] = self.scheduler

        # create training and validation dataset
        self.training_dataset, self.validation_dataset = self.load_datasets()

        
    def run_trainer(self, model_name):
        start_time = time.time()
        patience_counter = 0
        best_validation_loss = float('inf')
        
        for epoch_idx in range(self.epochs):
            # Epoch counter
            self.epoch += 1  # epoch counter
            print(f"\n--- Epoch {self.epoch}/{self.epochs} ---")

            # Training block
            self._train()

            # Evaluation losses after the epoch, using the same model state
            train_eval_loss = self._evaluate_loader(
                self.training_dataset,
                desc="Training eval"
            )

            val_loss = self._evaluate_loader(
                self.validation_dataset,
                desc="Validation"
            )

            self.training_eval_loss.append(train_eval_loss)
            self.validation_loss.append(val_loss)

            if self.scheduler:
                # Step the scheduler with the validation loss
                self.scheduler.step(self.validation_loss[-1])
                current_lr = self.optimizer.param_groups[0]['lr']
            else:
                current_lr = self.optimizer.param_groups[0]['lr']

            train_optim_loss = self.training_loss[-1]

            print(
                f"Epoch {self.epoch} done — "
                f"Train Optim Loss: {train_optim_loss:.4f} | "
                f"Train Eval Loss: {train_eval_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"LR: {current_lr:.6f}"
            )

            # Early stopping mechanism
            if val_loss < best_validation_loss:
                best_validation_loss = val_loss
                self._save(model_name)
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self.patience:
                print("Early stopping triggered")
                break
             
        total_time = (time.time() - start_time) / 60
        print(f"\nTraining complete. Total time: {total_time:.2f} minutes")

        return self.training_loss, self.training_eval_loss, self.validation_loss


    def _train(self):
        self.model.train()

        running_loss = 0.0
        total_samples = 0

        batch_iter = tqdm(
            self.training_dataset,
            desc='Training',
            total=len(self.training_dataset),
            leave=True
        )

        for image_batch in batch_iter:
            image_batch = image_batch.to(self.device)
            noisy_batch = self.noise_function(image_batch).to(self.device)

            batch_size = image_batch.size(0)

            self.optimizer.zero_grad()

            out = self.model(noisy_batch)
            loss = self.reconstruction_loss(out, image_batch)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Sample-weighted accumulation
            running_loss += loss.item() * batch_size
            total_samples += batch_size

            batch_iter.set_postfix(loss=f"{loss.item():.4f}")

        epoch_train_loss = running_loss / total_samples
        self.training_loss.append(epoch_train_loss)

    def _evaluate_loader(self, loader, desc="Evaluation"):
        self.model.eval()

        running_loss = 0.0
        total_samples = 0

        batch_iter = tqdm(
            loader,
            desc=desc,
            total=len(loader),
            leave=True
        )

        with torch.no_grad():
            for batch in batch_iter:
                batch = batch.to(self.device)
                noisy_batch = self.noise_function(batch).to(self.device)

                batch_size = batch.size(0)

                out = self.model(noisy_batch)
                loss = self.reconstruction_loss(out, batch)

                # Sample-weighted accumulation
                running_loss += loss.item() * batch_size
                total_samples += batch_size

                batch_iter.set_postfix(loss=f"{loss.item():.4f}")

        epoch_loss = running_loss / total_samples
        return epoch_loss


    def save_models(self, model_path, encoder_block_path):
        torch.save(self.model.state_dict(), model_path)
        torch.save(self.model.encoder_block.state_dict(), encoder_block_path) 


    def _save(self, model_name):
        os.makedirs(self.trained_unets_dir_path, exist_ok=True)
        model_path = os.path.join(self.trained_unets_dir_path, model_name)
        checkpoint = {
            'netUnet':self.model.state_dict(),
            'netEncoder':self.model.encoder_block.state_dict(),
            'netDecoder':self.model.decoder_block.state_dict(),
            'optimizer':self.optimizer.state_dict(),
            'training_loss': self.training_loss,
            'training_eval_loss': self.training_eval_loss,
            'validation_loss': self.validation_loss,
            'initialization_parameters': self.init_parameters
        }
        
        torch.save(checkpoint, model_path)

    @staticmethod
    def _load_checkpoint(chk_path, device):
        return torch.load(chk_path, map_location=device, weights_only=False)

    def _load(self, chk_path, device):
        checkpoint = self._load_checkpoint(chk_path, device)
        # definition of the model
        self.model = define_Linear_Unet(in_channels=1, out_channels=1).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        
        self.model.load_state_dict(checkpoint['netUnet']) 
        self.model.encoder_block.load_state_dict(checkpoint['netEncoder'])
        self.model.decoder_block.load_state_dict(checkpoint['netDecoder'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])

        self.training_loss = checkpoint['training_loss']
        self.training_eval_loss = checkpoint['training_eval_loss']
        self.validation_loss = checkpoint['validation_loss']


    def predict(self, img):
        self.model.eval()
        with torch.no_grad():
            return self.model(img.to(self.device))


    def calculate_dataset_voxel_mean_and_std(self, datasets_dir_path, diagnosis_path, dataset_path):
        data_list = lsort(dataset_path)
        CN_list, PT_list = split_files_by_diagnosis(data_list, diagnosis_path)

        cn_dataset = Load_numpy_batch(dataset_path, CN_list, self.batchsize)
        cn_dataset_iterable = Dataloader(cn_dataset, self.random_seed, 1, self.batchsize, shuffle=False)
        cn_mean, cn_std = compute_dataset_mean_std(cn_dataset_iterable)

        pt_dataset = Load_numpy_batch(dataset_path, PT_list, self.batchsize)
        pt_dataset_iterable = Dataloader(pt_dataset, self.random_seed, 1, self.batchsize, shuffle=False)
        pt_mean, pt_std = compute_dataset_mean_std(pt_dataset_iterable)

        print(f"Loaded {len(cn_dataset_iterable)} cn samples.")
        print(f"Loaded {len(pt_dataset_iterable)} pt samples.")

        save_path = os.path.join(datasets_dir_path, "datasets_stats.npz")
        np.savez(save_path, cn_mean=cn_mean, cn_std=cn_std, pt_mean=pt_mean, pt_std=pt_std)

    def load_unet_losses(self, checkpoint_path, verbose=False):
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False
        )

        training_loss = checkpoint["training_loss"]
        training_eval_loss = checkpoint["training_eval_loss"]
        validation_loss = checkpoint["validation_loss"]

        if verbose:
            print("Loaded checkpoint:", checkpoint_path)
            print("Number of saved training optimization losses:", len(training_loss))
            print("Number of saved training evaluation losses:", len(training_eval_loss))
            print("Number of saved validation losses:", len(validation_loss))

            print("\nTraining optimization losses:")
            for i, loss in enumerate(training_loss, start=1):
                print(f"Epoch {i}: {loss:.10f}")

            print("\nTraining evaluation losses:")
            for i, loss in enumerate(training_eval_loss, start=1):
                print(f"Epoch {i}: {loss:.10f}")

            print("\nValidation losses:")
            for i, loss in enumerate(validation_loss, start=1):
                print(f"Epoch {i}: {loss:.10f}")

        return training_loss, training_eval_loss, validation_loss



def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    # define where trained unets will be stored
    unets_folder = os.path.join(project_root, 'trained_unet_models')
    os.makedirs(unets_folder, exist_ok=True)
    # provide datasets folder, in this case it's provided that Datasets is under the project root folder
    datasets_dir_path = os.path.join(project_root, 'Datasets')

    trainer = Trainer(batchsize=10, datasets_dir_path=datasets_dir_path, training_data_dir='Scaled_train_data', validation_data_dir='Scaled_test_data', trained_unets_dir_path=unets_folder, loss_fn='mse', noise_fn='gaussian', epochs=50, patience=10, lr=0.001)

    model_name = 'unet1'

    # training_losses, training_eval_losses, validation_losses = trainer.run_trainer(model_name=model_name)
    # # Same model state, fair comparison
    # plot_log_scale_losses(training_eval_losses, validation_losses, training_label="Training evaluation loss")
    # # Optimization behavior
    # plot_log_scale_losses(training_losses, validation_losses, training_label="Training optimization loss")
    # plot_training_and_validation_loss(training_losses, validation_losses, apply_smoothing=True, smoothing_sigma=2, figsize=(10,4))


    training_losses, training_eval_loss, validation_losses = trainer.load_unet_losses(os.path.join(unets_folder, "unet2"))
    plot_log_scale_losses(training_eval_loss, validation_losses, training_label="Training loss")

    # To calculate dataset voxel mean and std and save it to use it during SmileGAN_3D training
    # diagnosis_path = os.path.join(datasets_dir_path, "SmileGAN_3D_training_data.csv")
    # dataset_path = os.path.join(datasets_dir_path, 'Scaled_train_data')
    # trainer.calculate_dataset_voxel_mean_and_std(datasets_dir_path, diagnosis_path, dataset_path)


if __name__ == "__main__":
    main()
