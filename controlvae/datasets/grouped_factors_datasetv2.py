import os
import gin
import torch

from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from controlvae.datasets.lmdb_dataset import LmdbDataset


class GroupedFactorsDatasetV2(Dataset):

    def __init__(
            self,
            data_path : str,
            n_samples_per_group : int = 8
    ):
        super().__init__()

        self.data_path = data_path

        self.factors = torch.load(os.path.join(data_path, 'grouped_factors.pth')).to(torch.uint8)
        self.sample_ids = torch.load(os.path.join(data_path, 'grouped_samples_ids.pth')).to(torch.int32)
        self.groups = torch.load(os.path.join(data_path, 'groups_ids.pth')).to(torch.int32)
        self.unique_groups = torch.unique(self.groups[:,1]).tolist()

        self.latents_dataset = LmdbDataset(path=data_path, keys=["z"])            

        self.n_samples_per_group = n_samples_per_group   
    
    def __len__(self):
        return len(self.unique_groups)
    
    def get_n_groups_per_factors(self):
        n = []
        for k in range(self.factors.shape[-1]):
            groups_k = self.groups[self.groups[:,0] == k]
            nk = torch.unique(groups_k[:,1]).shape[0]
            n.append(nk)
        return n
    
    @staticmethod
    def select_random_indices(n_samples, n_available):
        if n_samples <= n_available:
            indices = torch.randperm(n_available)[:n_samples]
        else:
            indices = torch.cat([torch.arange(n_available), torch.randint(0, n_available, size=[n_samples - n_available])])
        return indices
    
    def __getitem__(self, idx):
        group_i = self.unique_groups[idx]
        
        m = (self.groups[:,1] == group_i)
        indices = torch.nonzero(m).squeeze()
            
        g = self.groups[indices]
        f = self.factors[indices]
        s_id = self.sample_ids[indices]

        # randomly select a reference sample in the selected group
        f_unique = torch.unique(f, dim=0)
        shuffle_indices = torch.randperm(f_unique.shape[0])
        f_unique = f_unique[shuffle_indices]

        f_ref = None
        for f_u in f_unique:
            matches = torch.all(f == f_u, dim=1)
            if matches.sum() == 1:
                f_ref = f_u
                ref_idx = torch.nonzero(matches, as_tuple=False).squeeze().item()
                break
        if f_ref is None:
            # randomly select ref sample and remove ref duplicates 
            ref_idx = torch.randint(0, f.shape[0], [1]).item()
            f_ref = f[ref_idx]
       
        g_ref = g[ref_idx]
        z_ref = torch.from_numpy(self.latents_dataset[s_id[ref_idx].item()].get("z"))

        non_ref_mask = ~torch.all(f == f_ref, dim=1)
        f_possible = f[non_ref_mask]
        g_possible = g[non_ref_mask]
        s_id_possible = s_id[non_ref_mask]

        if self.n_samples_per_group is not None:
            positive_indices = self.select_random_indices(self.n_samples_per_group, f_possible.shape[0])

            f_batch = torch.cat([f_ref.unsqueeze(0), f_possible[positive_indices]], dim=0)
            g_batch = torch.cat([g_ref.unsqueeze(0), g_possible[positive_indices]], dim=0)

            z_ids = s_id_possible[positive_indices].tolist()
        else:
            f_batch = torch.cat([f_ref.unsqueeze(0), f_possible], dim=0)
            g_batch = torch.cat([g_ref.unsqueeze(0), g_possible], dim=0)

            z_ids = s_id_possible.tolist()
        
        z = [torch.from_numpy(self.latents_dataset[i].get("z")) for i in z_ids]
        z = torch.stack(z, dim=0)
        z = torch.cat([z_ref.unsqueeze(0), z], dim=0)
        
        group_i = torch.tensor(group_i, dtype=torch.int32)

        return z, f_batch, g_batch


def variable_length_collate(batch):
    z, f, g = zip(*batch)
    z_batch = torch.cat(z, dim=0)
    f_batch = torch.cat(f, dim=0)
    g_batch = torch.cat(g, dim=0)
    return z_batch, f_batch, g_batch


@gin.configurable
def load_groups_datav2(data_path : str, n_samples_per_group : int, batch_size : int = 8, val_ratio : float = 0.05, n_workers : int = 0, cache : bool = False, seed : int = 42, balance_classes: bool = False):
    dataset = GroupedFactorsDatasetV2(data_path, n_samples_per_group)

    if cache:
        dataset.latents_dataset.build_cache()

    dataset_size = len(dataset)
    indices = list(range(dataset_size))

    # train_data, validation_data = random_split(dataset, [val_ratio, (1. - val_ratio)])
    train_ids, valid_ids = train_test_split(
        indices,
        test_size=int(val_ratio * dataset_size),
        random_state=seed
    )
    
    # DEBUG
    # train_ids = torch.tensor(train_ids)[torch.randperm(len(train_ids))][:1000].tolist()
    # valid_ids = torch.tensor(valid_ids)[torch.randperm(len(valid_ids))][:100].tolist()
    # print(len(train_ids))
    # print(len(valid_ids))
    ###
    
    train_data = Subset(dataset, train_ids)
    val_data = Subset(dataset, valid_ids)

    print("dataset sizes : ", len(train_data), len(val_data))

    if balance_classes:
        weigths_filepath = os.path.join(data_path, f"weights_train_samples_seed{seed}_ratio{int(val_ratio*100)}.pt")
        if not os.path.exists(weigths_filepath):
            print("computing sampler weights for training examples...")
            class_counts = dataset.get_n_groups_per_factors()
            print(f"number of groups for each factor: {class_counts}")
        
            weight_per_class = 1.0 / torch.tensor(class_counts, dtype=torch.float)

            # train_labels = torch.tensor([dataset[i][1] for i in train_ids])
            train_labels = torch.zeros(len(train_ids), dtype=torch.int)
            for i, id in tqdm(enumerate(train_ids)):
                group_i = dataset.unique_groups[id]
                m = (dataset.groups[:,1] == group_i)
                g = dataset.groups[m]
                train_labels[i] = g[0, 0].item()
            sample_weights = weight_per_class[train_labels]
            torch.save(sample_weights, weigths_filepath)
        else:
            print("Load sampler weights for training examples.")
            sample_weights = torch.load(weigths_filepath)

        sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(train_data, batch_size, sampler=sampler, num_workers=n_workers, collate_fn=variable_length_collate)
    else:
        train_loader = DataLoader(train_data, batch_size, shuffle=True, num_workers=n_workers, collate_fn=variable_length_collate)
    
    val_loader = DataLoader(val_data, batch_size, shuffle=False, num_workers=n_workers, collate_fn=variable_length_collate)

    print("dataloader sizes : ", len(train_loader), len(val_loader))
    
    return train_loader, val_loader
