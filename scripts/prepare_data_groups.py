import os
import click
import torch

from controlvae.datasets.data_processing import generate_all_factors_samples, process_disentanglement_dataset, group_samples_by_single_factor_varying


@click.command()
@click.option('-i', '--input_path', default='', help='path to raw data directory')
@click.option('-o', '--output_path', default='', help='path to save directory')
@click.option('--values', default="3,6,40,32,32", help="number of classes per factor (comma-separated list of int)")
@click.option('-s', '--db_size', default=40, help='Max Size of lmdb database')
@click.option('-b', '--batch_size', default=64, help='batch size for vae latent inference')
@click.option('--vae_ckpt', default='', help='path to vae checkpoint')
@click.option('--vae_config', default='', help='path to vae config')
@click.option('--dataset_name', default='dsprites', help='name of the disentanglement_lib dataset')
@click.option('--gpu', default=-1, help='gpu number to load vae to infer latent representations')
def main(input_path, output_path, values, db_size, batch_size, vae_ckpt, vae_config, dataset_name, gpu):
    os.makedirs(output_path, exist_ok=True)

    if dataset_name in ['dsprites', 'shapes3d']:
        # get attributes values for each sample (n_samples, n_factors)
        # for toy disentanglement datasets we generate all combination
        print("\nGenerating attributes...")
        n_values_per_factors = list(map(int, values.split(',')))
        attributes = generate_all_factors_samples(n_values_per_factors)
        print(f'attributes shape: {attributes.shape}')
        print("Done!\n")

        # infer and save latent representations from attributes using pretrained vae
        print("Processing latent representations...")
        # device = "cuda:" + str(gpu) if torch.cuda.is_available() and gpu >= 0 else "cpu"
        device = "cuda" if torch.cuda.is_available() and gpu == 1 else "cpu"
        process_disentanglement_dataset(dataset_name, input_path, attributes, output_path, db_size, batch_size, vae_ckpt, vae_config, device)
        print("Done!\n")

    elif dataset_name in ['styleflow']:
        print(f'loading attributes from: {input_path}')
        attributes = torch.load(input_path)
    
    else:
        raise NotImplementedError(f'no method implemented for dataset {dataset_name}')

    # create and save samples groups
    print("Generating groups...")
    grouped_factors, sample_ids, groups_ids = group_samples_by_single_factor_varying(attributes)
    unique_groups = torch.unique(groups_ids[:,1]).tolist()
    print(f"number of groups: {len(unique_groups)}")

    torch.save(grouped_factors, os.path.join(output_path, 'grouped_factors.pth'))
    torch.save(sample_ids, os.path.join(output_path, 'grouped_samples_ids.pth'))
    torch.save(groups_ids, os.path.join(output_path, 'groups_ids.pth'))
    print("Done!\n")


if __name__ == '__main__':
    main()
