import os
import gin
import pickle
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from typing import List

from .data_example import DataExample
from .lmdb_dataset import LmdbDataset


ATTR_DSPRITES = {'shape': 0, 'scale': 1, 'orientation': 2, 'position_x': 3, 'position_y': 4}
N_CLASSES_DSPRITES = {'shape': 3, 'scale': 6, 'orientation': 40, 'position_x': 32, 'position_y': 32}
ATTR_SHAPES3D = {'floor_color': 0, 'wall_color': 1, 'object_color': 2, 'object_size': 3, 'object_type': 4, 'azimuth': 5}
N_CLASSES_SHAPES3D = {'floor_color': 10, 'wall_color': 10, 'object_color': 10, 'object_size': 8, 'object_type': 4, 'azimuth': 15}

ATTR_STYLEFLOW = {'gender': 0, 'glasses': 1, 'yaw': 2, 'pitch': 3, 'baldness': 4, 'beard': 5, 'age': 6, 'smile': 7}
N_CLASSES_STYLEFLOW = {'gender': 2, 'glasses': 2, 'yaw': 6, 'pitch': 6, 'baldness': 2, 'beard': 2, 'age': 8, 'smile': 2}


class LatentImagesAttributesDataset(LmdbDataset):

    def __init__(self, db_path, attributes, dataset_name = 'dsprites', use_clip = False, z_sto_key = False, lmdb_keys = []):
        
        self.use_clip = use_clip
        self.z_sto_key = z_sto_key
        if use_clip:
            keys = ['z_clip', 'attr']
        else:
            keys = ['z', 'attr']
            if z_sto_key:
                keys.append('z_sto')

        super().__init__(db_path, keys, lmdb_keys=lmdb_keys)

        self.attributes = attributes
        self.dataset_name = dataset_name
        if dataset_name == 'dsprites':
            self.attr_indices = [ATTR_DSPRITES[a] for a in self.attributes]
        elif dataset_name == 'shapes3d':
            self.attr_indices = [ATTR_SHAPES3D[a] for a in self.attributes]
        elif dataset_name == 'styleflow':
            self.attr_indices = [ATTR_STYLEFLOW[a] for a in self.attributes]
        else:
            self.attr_indices = [i for i in range(len(self.attributes))]

    def __getitem__(self, idx):
        if self.cache:
            return self.data[idx]

        with self.env.begin() as txn:
            data_ex = DataExample(txn.get(self.keys[idx]))

        if self.use_clip:
            z = torch.from_numpy(data_ex.get("z_clip"))
        else:
            z = torch.from_numpy(data_ex.get("z"))

        attr = torch.from_numpy(data_ex.get("attr"))

        # TODO: Fix/generatlize for now considering 1 attribute only
        if len(self.attr_indices) == 1:
            attr = attr[self.attr_indices[0]]

        if self.z_sto_key:
            z_sto = torch.from_numpy(data_ex.get("z_sto"))
            metadata = data_ex.get_metadata()
            return z, z_sto, attr, metadata
        else:
            return z, attr


@gin.configurable
def load_image_data(
        data_path: str, 
        attributes : List[str] = ['shape', 'scale', 'orientation', 'position_x', 'position_y'],  
        batch_size: int = 8, 
        n_workers: int = 0, 
        cache: bool = False,
        val_ratio : float = 0.05,
        seed : int = 42,
        dataset_name : str = 'dsprites',
    ):

    dataset = LatentImagesAttributesDataset(
        db_path=data_path,
        attributes=attributes,
        dataset_name=dataset_name,
    )

    if cache:
        dataset.build_cache()
    dataset_size = len(dataset)
    indices = list(range(dataset_size))

    train_ids, valid_ids = train_test_split(indices, test_size=int(val_ratio * dataset_size), random_state=seed)

    train_dataset = Subset(dataset, train_ids)
    val_dataset = Subset(dataset, valid_ids)

    print("dataset sizes : ", len(train_dataset), len(val_dataset))
    
    train_loader = DataLoader(train_dataset, batch_size, shuffle=True, num_workers=n_workers, persistent_workers=True if n_workers > 0 else False)
    
    val_loader = DataLoader(val_dataset, batch_size, shuffle=False, num_workers=n_workers, persistent_workers=True if n_workers > 0 else False)

    print("dataloader sizes : ", len(train_loader), len(val_loader))

    return train_loader, val_loader


@gin.configurable
def load_data_lmdb(
        data_path: str, 
        attributes : List[str] = ['shape', 'scale', 'orientation', 'position_x', 'position_y'],  
        lmdb_keys_filename : str = None,
        batch_size: int = 8,
        shuffle : bool = True, 
        n_workers: int = 0, 
        drop_last :bool = True,
        dataset_name : str = 'dsprites',
    ):

    if lmdb_keys_filename is not None:
        lmdb_keys_path = os.path.join(data_path, lmdb_keys_filename)
        if os.path.isfile(lmdb_keys_path):
            with open(lmdb_keys_path, "rb") as f:
                lmdb_keys = pickle.load(f)
    else:
        lmdb_keys = []

    dataset = LatentImagesAttributesDataset(
        db_path=data_path,
        attributes=attributes,
        dataset_name=dataset_name,
        lmdb_keys=lmdb_keys,
    )

    print(f'nb examples ({lmdb_keys_filename}): {len(dataset)}')

    data_loader = DataLoader(dataset, batch_size, shuffle=shuffle, num_workers=n_workers, drop_last=drop_last, persistent_workers=True if n_workers > 0 else False)

    return data_loader
