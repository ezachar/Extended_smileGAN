import numpy as np 
import torch
import os
from tqdm import tqdm


def load_img(img_dir: str, img_list: list) -> np.ndarray:
    images = []
    for image_name in img_list:
        if image_name.endswith('.npy'):
            image_path = os.path.join(img_dir, image_name)
            image = np.load(image_path)
            images.append(image)
    return np.array(images)

def ImageLoader(img_dir, img_list, batch_size):
    L = len(img_list)
    
    while True:
        batch_start = 0
        batch_end = batch_size

        while batch_start < L:
            limit = min(batch_end, L)

            X = load_img(img_dir, img_list[batch_start:limit])
            X_torch = torch.from_numpy(X).float()

            # If I need the ndarray remove X_torch and do yield Χ
            yield X_torch

            batch_start += batch_size
            batch_end += batch_size

# best batch_size = 2
def Batch_loader(img_dir, img_list, batch_size, model) -> torch.Tensor:
    L = len(img_list)
    Batches = []
    batch_start = 0
    batch_end = batch_size 

    print("...Loading torch batch...")

    pbar = tqdm(total = len(img_list), disable=True)
        
    while batch_start < L:
        limit = min(batch_end, L)

        X = load_img(img_dir, img_list[batch_start:limit])
        x_batch = torch.from_numpy(X).float() 
        x_batch = x_batch.to('cuda')
        x = model.encode_flat_data(x_batch)

        Batches.append(x)

        batch_start += batch_size
        batch_end += batch_size

        pbar.update(batch_size)

    pbar.close()

    eval = torch.cat(Batches, 0)
    #returns torch.Tensor after Encoder and flattening 
    return eval

def Load_batch_through_encoder(img_list: np.ndarray, batch_size: int, device: torch.device, model) -> torch.Tensor:
    L: int = len(img_list)
    Batches: list = []
    batch_start: int = 0
    batch_end: int = batch_size

    print("...Loading torch batch to pass through encoder...")

    pbar = tqdm(total = len(img_list), disable=True)
        
    while batch_start < L:
        limit = min(batch_end, L)

        X = img_list[batch_start:limit]
        x_batch = torch.from_numpy(X).float() 
        x_batch = x_batch.to(device)
        x = model.encode_flat_data(x_batch)

        Batches.append(x)

        batch_start += batch_size
        batch_end += batch_size

        pbar.update(batch_size)

    pbar.close()

    eval = torch.cat(Batches, 0)
    return eval


def Load_numpy_batch(img_dir, img_list, batch_size) -> np.ndarray:
    L = len(img_list)
    Batches = []
    batch_start = 0
    batch_end = batch_size 

    print("...Loading numpy batch...")

    pbar = tqdm(total = len(img_list), disable=True)
    while batch_start < L:
        limit = min(batch_end, L)

        X = load_img(img_dir, img_list[batch_start:limit])
        Batches.append(X)

        batch_start += batch_size
        batch_end += batch_size

        pbar.update(batch_size)

    pbar.close()

    loaded_batches = np.concatenate(Batches, 0)
    # returns numpy.array concatenated
    return loaded_batches
    

class Dataloader:
    def __init__(self, Data: np.ndarray, random_seed: int, fraction: float, batch_size: int, shuffle: bool = True, infinite: bool = False):
        np.random.seed(random_seed)

        # Randomly select a subset of the data
        indices = np.random.choice(Data.shape[0], int(fraction*Data.shape[0]), replace=False)
        self.data = Data.astype('float32')[indices]

        self.num_samples = self.data.shape[0]
        self.batch_size = batch_size
        self.n_batches = int(np.ceil(self.num_samples / self.batch_size))
        self.shuffle = shuffle
        self.infinite = infinite

    def __iter__(self):
        while True:
            if self.shuffle:
                shuffled_indices = np.random.permutation(self.num_samples)
            else:
                shuffled_indices = np.arange(self.num_samples)

            for batch_idx in range(self.n_batches):
                start = batch_idx * self.batch_size
                end = start + self.batch_size
                batch_indices = shuffled_indices[start:end]
                yield torch.from_numpy(self.data[batch_indices])

            # If not infinite, break after one full pass
            if not self.infinite:
                break

    def __len__(self):
        # Return the number of samples, not the number of batches
        return self.num_samples



class EvalLoader:
    def __init__(self, data):
        self.data = data.astype('float32')

    def load(self) -> torch.Tensor:
        return torch.from_numpy(self.data)

    def __len__(self):
        return self.data.shape[0]
