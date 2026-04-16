import os
import json
import click
import numpy as np
import torch


def split_into_equal_bins(values, num_categories):
    """
    Splits a list of float values into bins such that each bin has (approximately) the same number of samples.

    Args:
        values (list or numpy.ndarray): List of float values.
        num_categories (int): Desired number of categories.

    Returns:
        tuple: (bin_edges, bin_indices)
            - bin_edges: The edges of the bins (numpy array).
            - bin_indices: A list of integers indicating the bin index for each value.
    """
    values = np.array(values)
    
    # Compute quantile-based bin edges
    bin_edges = np.quantile(values, q=np.linspace(0, 1, num_categories + 1))
    
    # Assign each value to a bin
    bin_indices = np.digitize(values, bins=bin_edges, right=True) - 1
    
    # Ensure that the last value falls within the last bin
    bin_indices = np.clip(bin_indices, 0, num_categories - 1)
    
    return bin_edges, bin_indices


def print_values_repartition(indices):
    v = {}
    for i in range(indices.shape[0]):
        k = indices[i].item()
        if k not in v:
            v[k] = 1
        else:
            v[k] += 1
    print(v)


@click.command()
@click.option('-i', '--input_path', default='/.../data/stylegan2-ffhq/data_numpy', help='path to data_numpy with styleflow attributes.npy file')
@click.option('-s', '--save_path', default='/.../data/stylegan2-ffhq/processed', help='path to save dir')
def main(input_path, save_path):
    os.makedirs(save_path, exist_ok=True)
    print(save_path)

    attr = np.load(os.path.join(input_path, 'attributes.npy'))
    # latents = np.load(os.path.join(input_path, 'latents.npy'))
    # light = np.load(os.path.join(input_path, 'lighting.npy'))

    attr_order = ['Gender', 'Glasses', 'Yaw', 'Pitch', 'Baldness', 'Beard', 'Age', 'Expression']

    categories = {}
    
    gender_cat, gender = torch.unique(torch.from_numpy(attr)[:,0]), torch.from_numpy(attr)[:,0].to(torch.int32)
    categories['Gender'] = [str(gender_cat[i].item()) for i in range(gender_cat.shape[0])]

    glasses_cat, glasses = torch.unique(torch.from_numpy(attr)[:,1]), torch.from_numpy(attr)[:,1].to(torch.int32)
    categories['Glasses'] = [str(glasses_cat[i].item()) for i in range(glasses_cat.shape[0])]

    yaw_edges, yaw_indices = split_into_equal_bins(attr[:,2], 6)
    categories['Yaw'] = [f'{str(yaw_edges[i])}/{str(yaw_edges[i+1])}' for i in range(yaw_edges.shape[0] -1)]
    yaw = torch.from_numpy(yaw_indices)

    pitch_edges, pitch_indices = split_into_equal_bins(attr[:,3], 6)
    categories['Pitch'] = [f'{str(pitch_edges[i])}/{str(pitch_edges[i+1])}' for i in range(pitch_edges.shape[0] -1)]
    pitch = torch.from_numpy(pitch_indices)

    bald = torch.from_numpy(attr)[:,4]
    m = (bald > 0.5)
    bald[m] = 1
    bald[~m] = 0
    beard = bald.to(torch.int32)
    categories['Baldness'] = ['<=0.5', ">0.5"]
    
    beard = torch.from_numpy(attr)[:,5]
    m = (beard > 0.1)
    beard[m] = 1
    beard[~m] = 0
    beard = beard.to(torch.int32)
    categories['Beard'] = ['<=0.1', ">0.1"]

    age_edges, age_indices = split_into_equal_bins(attr[:,6], 8)
    categories['Age'] = [f'{str(age_edges[i])}/{str(age_edges[i+1])}' for i in range(age_edges.shape[0] -1)]
    age = torch.from_numpy(age_indices)

    smile = torch.from_numpy(attr)[:,7]
    m = (smile > 0.6)
    smile[m] = 1
    smile[~m] = 0
    smile = smile.to(torch.int32)
    categories['Smile'] = ['<=0.6', ">0.6"]

    attr_processed = torch.cat([gender, glasses, yaw, pitch, bald, beard, age, smile], dim=-1)
    attr_processed = attr_processed.to(torch.uint8)

    torch.save(attr_processed, os.path.join(save_path, 'attributes_styleflow_processed.pth'))
    
    with open(os.path.join(save_path, 'styleflow_attr_categories.json'), 'w') as f:
        json.dump(categories, f, indent=4)


if __name__ == '__main__':
    main()
