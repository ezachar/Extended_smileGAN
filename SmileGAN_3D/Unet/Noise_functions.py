import torch
import random


class NoiseFunctions:
    @staticmethod
    def add_gaussian_noise(image_tensor, noise_factor=0.2, clip=True):
        """
        Adds zero-mean Gaussian noise to the input tensor.

        Args:
            image_tensor (Tensor): Input image tensor.
            noise_factor (float): Standard deviation of the noise.
            clip (bool): Whether to clip the output to [0, 1].

        Returns:
            Tensor: Image with gaussian noise.
        """
        noise = image_tensor + torch.randn_like(image_tensor) * noise_factor
        if clip:
            noise = torch.clamp(noise, 0.0, 1.0)
        return noise

    @staticmethod
    def add_uniform_noise(image_tensor, low=-0.1, high=0.1, clip=True):
        """
        Adds uniform noise sampled from [low, high] to the input tensor.

        Args:
            image_tensor (Tensor): Input image tensor.
            low (float): Lower bound of uniform noise.
            high (float): Upper bound of uniform noise.
            clip (bool): Whether to clip the output to [0, 1].

        Returns:
            Tensor: Noisy image.
        """
        noise = image_tensor + torch.empty_like(image_tensor).uniform_(low, high)
        if clip:
            noise = torch.clamp(noise, 0.0, 1.0)
        return noise

    @staticmethod
    def add_custom_gaussian_noise(image_tensor, mean=0.0, std=0.1, clip=True):
        """
        Adds Gaussian noise with custom mean and std.

        Args:
            image_tensor (Tensor): Input image tensor.
            mean (float): Mean of the noise.
            std (float): Standard deviation of the noise.
            clip (bool): Whether to clip the output to [0, 1].

        Returns:
            Tensor: Noisy image.
        """
        noise = image_tensor + torch.randn_like(image_tensor) * std + mean
        if clip:
            noise = torch.clamp(noise, 0.0, 1.0)
        return noise

    @staticmethod
    def intensity_scaling(img, scale=1.0):
        return torch.clamp(img * scale, 0.0, 1.0)

    @staticmethod
    def fixed_cutout(img, cutout_boxes):
        """
        Applies zeroed-out cuboids to each image in a batch.
        img: [B, C, D, H, W]
        cutout_boxes: list of (z, y, x, dz, dy, dx) for each image
        """
        mask = torch.ones_like(img)
        for i, (z, y, x, dz, dy, dx) in enumerate(cutout_boxes):
            # Ensure the slice is within bounds
            z_end = min(z + dz, img.shape[2])
            y_end = min(y + dy, img.shape[3])
            x_end = min(x + dx, img.shape[4])

            mask[i, :, z:z_end, y:y_end, x:x_end] = 0

        return img * mask

    @staticmethod
    def generate_cutout_boxes(batch_size, image_shape, max_cutout_shape, seed):
        """
        Generate deterministic cutout boxes for a batch using a fixed seed.
        Returns a list of (z, y, x, dz, dy, dx) per sample.
        """
        D, H, W = image_shape
        max_dz, max_dy, max_dx = max_cutout_shape

        rng = random.Random(seed)
        cutout_boxes = []

        for _ in range(batch_size):
            dz = rng.randint(4, max_dz)
            dy = rng.randint(4, max_dy)
            dx = rng.randint(4, max_dx)

            z = rng.randint(0, D - dz)  # Ensure dz fits within the D dimension
            y = rng.randint(0, H - dy)  # Ensure dy fits within the H dimension
            x = rng.randint(0, W - dx)  # Ensure dx fits within the W dimension

            cutout_boxes.append((z, y, x, dz, dy, dx))

        return cutout_boxes

    @staticmethod
    def apply_noise(
        img,
        apply_gaussian=False,
        noise_factor=0.2,
        apply_custom_gaussian=False,
        gaussian_std=0.1,
        gaussian_mean=0.0,
        apply_uniform=False,
        uniform_range=(-0.1, 0.1),
        apply_cutout=False,
        cutout_boxes=None,  # Should be list of (z, y, x, dz, dy, dx)
        cutout_shape=(16, 24, 24),
        apply_intensity_scaling=False,
        intensity_scale=1.0,
        seed=0
    ):
        """
        Applies a configurable sequence of noise transformations to a batch of 3D images.

        Args:
            img : torch.Tensor
                Input tensor of shape [B, C, D, H, W] representing a batch of 3D images.

            apply_gaussian : bool, optional
                If True, applies standard Gaussian noise using a noise factor.

            noise_factor : float, optional
                Scaling factor for the standard Gaussian noise.

            apply_custom_gaussian : bool, optional
                If True, applies Gaussian noise with custom mean and standard deviation.

            gaussian_std : float, optional
                Standard deviation for the custom Gaussian noise.

            gaussian_mean : float, optional
                Mean value for the custom Gaussian noise.

            apply_uniform : bool, optional
                If True, adds noise sampled from a uniform distribution.

            uniform_range : tuple of float, optional
                Range (low, high) for the uniform noise distribution.

            apply_cutout : bool, optional
                If True, applies random cuboid cutout masks to the images.

            cutout_boxes : list of tuples or None, optional
                Precomputed cutout boxes of the form (z, y, x, dz, dy, dx) for each image.
                If None, boxes will be generated dynamically based on `cutout_shape`.

            cutout_shape : tuple of int, optional
                Maximum size (dz, dy, dx) of each cutout cuboid, used when generating boxes dynamically.

            apply_intensity_scaling : bool, optional
                If True, scales the intensity of the images by a constant factor.

            intensity_scale : float, optional
                The factor to scale image intensities when `apply_intensity_scaling` is True.

            seed : int, optional
                Random seed used when generating dynamic cutout boxes.

        Returns:
            torch.Tensor: The augmented image tensor with the same shape as the input.
        """
        if apply_cutout and cutout_boxes is None:
            # Generate boxes dynamically based on current image shape
            batch_size = img.shape[0]
            D, H, W = img.shape[2:]
            cutout_boxes = NoiseFunctions.generate_cutout_boxes(
                batch_size=batch_size,
                image_shape=(D, H, W),
                max_cutout_shape=cutout_shape,
                seed=seed
            )
            img = NoiseFunctions.fixed_cutout(img, cutout_boxes)

        if apply_gaussian:
            img = NoiseFunctions.add_gaussian_noise(img, noise_factor=noise_factor)

        if apply_custom_gaussian:
            img = NoiseFunctions.add_custom_gaussian_noise(
                img, std=gaussian_std, mean=gaussian_mean
            )

        if apply_uniform:
            img = NoiseFunctions.add_uniform_noise(
                img, low=uniform_range[0], high=uniform_range[1]
            )

        if apply_intensity_scaling:
            img = NoiseFunctions.intensity_scaling(img, scale=intensity_scale)

        return img
