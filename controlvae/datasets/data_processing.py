import os
import torch
from collections import defaultdict
import lmdb
import numpy as np
from tqdm import tqdm
from itertools import product

from disentanglement_lib.data.ground_truth.dsprites import DSprites
from disentanglement_lib.data.ground_truth.shapes3d import Shapes3D
from controlvae.datasets.data_example import DataExample
from controlvae.helpers.models_loader import load_pretrained_betavae

torch.set_grad_enabled(False)


def group_samples_by_single_factor_varying(attr):
    """
    Group samples where only one factor varies across samples.

    Args:
        attr (torch.Tensor): Shape (n_samples, n_factors)

    Returns:
        tuple: (grouped_factors, sample_ids, group_ids)
    """
    n_samples, n_factors = attr.shape
    grouped_factors = []
    sample_ids = []
    group_ids = []

    group_counter = 0

    for factor_idx in tqdm(range(n_factors)):
        # Remove the current factor and hash the remaining features
        mask = torch.ones(n_factors, dtype=torch.bool)
        mask[factor_idx] = False
        reduced = attr[:, mask]  # (n_samples, n_factors-1)

        # Use hashing to group identical reduced samples
        keys = [tuple(row.tolist()) for row in reduced]
        key_to_indices = defaultdict(list)
        for idx, key in enumerate(keys):
            key_to_indices[key].append(idx)

        # Group samples that share all but one factor
        for indices in key_to_indices.values():
            # we need at least 3 examples inside a group to build the query embedding in the variation space
            # Check that group is large enough and has at least two distinct values in the varying factor
            if len(indices) > 2: 
                varying_values = attr[indices, factor_idx]
                if len(torch.unique(varying_values)) >= 2: 
                    group = attr[indices]
                    grouped_factors.append(group)
                    sample_ids.append(torch.tensor(indices))
                    group_ids.append(torch.tensor([[factor_idx, group_counter]] * len(indices)))
                    group_counter += 1

    grouped_factors = torch.cat(grouped_factors, dim=0)
    sample_ids = torch.cat(sample_ids, dim=0)
    group_ids = torch.cat(group_ids, dim=0)

    return (grouped_factors, sample_ids, group_ids)


def generate_all_factors_samples(n_values_per_factors):
    l = [np.arange(n) for n in n_values_per_factors]
    all_factors = np.asarray(list(product(*l)))  
    return torch.from_numpy(all_factors)


def process_disentanglement_dataset(dataset_name, input_path, attributes, output_path, db_size, batch_size, vae_ckpt, vae_config, device):
    n_samples = attributes.shape[0]

    # init lmdb database
    env = lmdb.open(
        output_path,
        map_size=db_size * 1024**3,
        map_async=True,
        writemap=True,
        readahead=False,
    )

    # load dataset
    if dataset_name == 'dsprites':
        data_path = os.path.join(input_path, 'dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz')
        dataset = DSprites(
            db_path=data_path,
            latent_factor_indices=[1, 2, 3, 4, 5],
        )
    elif dataset_name == 'shapes3d':
        data_path = os.path.join(input_path, '3dshapes.h5')
        dataset = Shapes3D(
            db_path=data_path,
            latent_factor_indices=list(range(6)),
            factor_sizes=[10,10,10,8,4,15]
        )
    else:
        raise NotImplementedError(f'No method for dataset_name={dataset_name}')
    random_state = np.random.RandomState(0)

    # load pretrained vae
    vae = load_pretrained_betavae(vae_ckpt, vae_config)
    vae = vae.to(device)
    
    cur_index = 0
    
    # process loop
    for i in tqdm(range(0, n_samples, batch_size)):
        factors = attributes[i:i+batch_size]
        # get image associated to the current factors
        imgs = dataset.sample_observations_from_factors(factors, random_state)

        # infer latent representation
        x = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(device)
        mu, sigma = vae.encoder(x)
        z, _ = vae.reparametrize(mu, sigma)
        
        for j in range(z.shape[0]):
            # create instance of our lmdb database
            key = f"{cur_index:08d}"
            data_ex = DataExample()

            # save data
            # data_ex.put_array("img", imgs[j], dtype=np.float32)
            # TODO: fix unable dtype precision uint8 in protobuf data_example
            # image_uint8 = (x[j].detach().cpu().numpy() * 255).astype(np.uint8)
            # data_ex.put_array("img", image_uint8, dtype=np.uint8)
            data_ex.put_array("attr", factors[j], dtype=np.int16)
            data_ex.put_array("z", z[j].detach().cpu().numpy(), dtype=np.float32)
            
            data_ex.put_metadata({"key": key})

            # save DataExample instance to lmdb database
            with env.begin(write=True) as txn:
                txn.put(key.encode(), bytes(data_ex))

            cur_index += 1

    env.close()
