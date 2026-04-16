import os
import gin
import h5py
import numpy as np
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler


class dSpritesDataset(Dataset):
    """https://github.com/google-deepmind/dsprites-dataset"""
    def __init__(self, data_path : str, transform = None):
        super().__init__()

        self.data_path = os.path.join(data_path, "dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz")
        self.transform = transform

        dataset_zip = np.load(self.data_path, allow_pickle=True, encoding='latin1')

        self.imgs = dataset_zip['imgs']
        self.latents_values = dataset_zip['latents_values']
        self.latents_classes = dataset_zip['latents_classes']
        self.metadata = dataset_zip['metadata'][()]
        self.latents_names = self.metadata['latents_names']
        self.latents_possible_values = self.metadata['latents_possible_values']

    def __len__(self):
        return len(self.imgs)
    
    def __getitem__(self, idx):
        x = self.imgs[idx].astype(np.float32)
        lat_value = self.latents_values[idx]
        if self.transform:
            x = self.transform(x)
        return x, lat_value
    

@gin.configurable
def load_dsprites_data(data_path : str, batch_size : int = 64, val_split : float = 0.95, shuffle : bool = True, seed : int = 42, n_workers : int = 2):
    dataset = dSpritesDataset(data_path, transform=transforms.ToTensor())

    # Create data indices for training and validation splits:
    dataset_size = len(dataset)
    indices = list(range(dataset_size))
    split = int(np.floor(val_split * dataset_size))
    if shuffle:
        np.random.seed(seed)
        np.random.shuffle(indices)
    train_indices, val_indices = indices[:split], indices[split:]

    # Create data samplers and loaders:
    train_sampler = SubsetRandomSampler(train_indices)
    val_sampler = SubsetRandomSampler(val_indices)

    train_loader = DataLoader(dataset, batch_size=batch_size, sampler=train_sampler, num_workers=n_workers)
    val_loader = DataLoader(dataset, batch_size=batch_size, sampler=val_sampler, num_workers=n_workers)

    return train_loader, val_loader


####


class Shapes3DDataset(Dataset):
    """https://github.com/google-deepmind/3d-shapes

    The ground-truth factors of variation are:
    0 - floor color (10 different values)
    1 - wall color (10 different values)
    2 - object color (10 different values)
    3 - object size (8 different values)
    4 - object type (4 different values)
    5 - azimuth (15 different values)
    """
    def __init__(self, db_path : str, transform = None):
        super().__init__()

        self.db_path = os.path.join(db_path, "3dshapes.h5")
        self.transform = transform
        print(self.db_path)

        data = h5py.File(self.db_path, 'r')

        self.imgs = data['images'][()]
        self.labels = data['labels'][()]

    def __len__(self):
        return len(self.imgs)
    
    def save_npy(self):
        # TODO: test
        #For faster loading, a numpy copy will be created (reduces loading times by 300% at the cost of more storage).
        with h5py.File(self.db_path, 'r') as dataset:
            imgs = dataset['images'][()]
            lat_values = dataset['labels'][()]
        np.save(self.db_path.replace('.h5', '_imgs.npy'), imgs)
        np.save(self.db_path.replace('.h5', '_labs.npy'), lat_values)
    
    def __getitem__(self, idx):
        x = self.imgs[idx]
        labels = self.labels[idx].astype(np.float32)
        if self.transform:
            x = self.transform(x)
        return x, labels


@gin.configurable
def load_shapes3d_data(data_path : str, batch_size : int = 64, val_split : float = 0.95, shuffle : bool = True, seed : int = 42, n_workers : int = 2):
    # Converts a PIL Image or numpy.ndarray (H x W x C) in the range [0, 255] to a torch.FloatTensor of shape (C x H x W) in the range [0.0, 1.0]
    dataset = Shapes3DDataset(data_path, transform=transforms.ToTensor())

    # Create data indices for training and validation splits:
    dataset_size = len(dataset)
    indices = list(range(dataset_size))
    split = int(np.floor(val_split * dataset_size))
    if shuffle:
        np.random.seed(seed)
        np.random.shuffle(indices)
    train_indices, val_indices = indices[:split], indices[split:]

    # Create data samplers and loaders:
    train_sampler = SubsetRandomSampler(train_indices)
    val_sampler = SubsetRandomSampler(val_indices)

    train_loader = DataLoader(dataset, batch_size=batch_size, sampler=train_sampler, num_workers=n_workers)
    val_loader = DataLoader(dataset, batch_size=batch_size, sampler=val_sampler, num_workers=n_workers)

    return train_loader, val_loader


@gin.configurable
def load_shpaes3d_znvae(
        data_path: str, 
        batch_size: int = 64, 
        batch_size_label: int = 0,
        val_ratio: float = 0.05, 
        label_ratio: float = 0.5, 
        seed: int = 42, 
        n_workers: int = 0,
        shuffle : bool = True,
        drop_last : bool = True
    ):
    # Converts a PIL Image or numpy.ndarray (H x W x C) in the range [0, 255] to a torch.FloatTensor of shape (C x H x W) in the range [0.0, 1.0]
    dataset = Shapes3DDataset(data_path, transform=transforms.ToTensor())

    # Create data indices for training and validation splits:
    dataset_size = len(dataset)
    indices = list(range(dataset_size))
    split = int(np.floor(val_ratio * dataset_size))
    if shuffle:
        np.random.seed(seed)
        np.random.shuffle(indices)
    val_indices = indices[:split]
    split2 = int(np.floor(label_ratio * dataset_size))
    nolabel_indices, label_indices = indices[:split2], indices[split2:]

    # Create data samplers and loaders:
    nolabel_sampler = SubsetRandomSampler(nolabel_indices)
    label_sampler = SubsetRandomSampler(label_indices)
    val_sampler = SubsetRandomSampler(val_indices)

    nolabel_loader = DataLoader(dataset, batch_size, sampler=nolabel_sampler, num_workers=n_workers, drop_last=drop_last, persistent_workers=True if n_workers > 0 else False)
    label_loader = DataLoader(dataset, batch_size_label, sampler=label_sampler, num_workers=n_workers, drop_last=drop_last, persistent_workers=True if n_workers > 0 else False)
    val_loader = DataLoader(dataset, batch_size, sampler=val_sampler, num_workers=n_workers, drop_last=drop_last, persistent_workers=True if n_workers > 0 else False)
    
    print("no label dataset: ", len(nolabel_indices))
    print("label dataset: ", len(label_indices))  
    print("val dataset: ", len(val_indices))

    return nolabel_loader, label_loader, val_loader
