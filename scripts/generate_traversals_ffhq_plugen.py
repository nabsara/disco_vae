import click
import os
from tqdm import tqdm
import torch
import matplotlib.pyplot as plt

from controlvae.helpers.models_loader import load_baselines, load_pretrained_diffae
from controlvae.datasets.image_dataset import LatentImagesAttributesDataset


IMG_IDS = [14]

N_CONTROLS = 8

N_SAMPLES = 10

SAVE_PATH = '.../evaluation'



def get_gmm_mus_plugen(n_classes):
    gmm_mus = torch.zeros((len(n_classes), max(n_classes)))
    for k in range(len(n_classes)):
        v = torch.arange(n_classes[k])
        v = v / (n_classes[k] - 1)
        v = 2 * v - 1
        gmm_mus[k,:n_classes[k]] = v
    return gmm_mus


def plot_images(images, n_row=2, n_col=4, titles=None):
    """
    Plot a batch of images normalized between 0 and 1.

    Args:
        images (torch.Tensor): Tensor of shape (B, C, H, W) with values in [0, 1].
        n_row (int): Number of rows in the plot grid.
        n_col (int): Number of columns in the plot grid.
        titles (list): Optional list of titles for each subplot.
    """
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu()
    
    fig, axes = plt.subplots(n_row, n_col, figsize=(2.5 * n_col, 2.5 * n_row))
    axes = axes.flatten()

    for i in range(n_row * n_col):
        if i >= images.size(0):
            axes[i].axis('off')
            continue
        
        img = images[i]
        if img.shape[0] == 1:  # grayscale
            img = img.squeeze(0)
            axes[i].imshow(img, cmap='gray')
        else:
            img = img.permute(1, 2, 0)  # CHW -> HWC
            axes[i].imshow(img)
        
        if titles is not None and i < len(titles):
            axes[i].set_title(titles[i])
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()
    return fig


def plot_tensor_grid(image_list):
    n = image_list[0].shape[0]
    n_controls = len(image_list)
    H, W = image_list[0].shape[2], image_list[0].shape[3]

    fig, axes = plt.subplots(n_controls, n, figsize=(n * 1.5, n_controls * 1.5))

    for row in range(n_controls):
        images = image_list[row].detach().cpu()
        for col in range(n):
            img = images[col].permute(1, 2, 0)  # CHW → HWC
            ax = axes[row, col] if n > 1 else axes[row]
            ax.imshow(img)
            ax.axis('off')

    plt.tight_layout()
    plt.show()
    return fig


@click.command()
@click.option('-s', '--save_path', default=SAVE_PATH, help='path to save dir')
@click.option('--img_ids', multiple=True, default=IMG_IDS)
@click.option('--n_controls', default=N_CONTROLS)
@click.option('--n_samples', default=N_SAMPLES)
@click.option('--device', default='cuda')
def generate_traversals(save_path, img_ids, n_controls, n_samples, device):
    torch.set_grad_enabled(False)

    print(save_path)
    os.makedirs(save_path, exist_ok=True)

    # pretrained latent model
    diffae_ckpt = '.../diffae'
    diffae = load_pretrained_diffae(diffae_ckpt, device)
    
    # load cvae model
    n_classes = [2, 2, 6, 6, 2, 2, 8, 2]
    ckpt_plugen = '.../exp/baselines/plugen/plugen_ffhq_diffae.ckpt'
    config_plugen = '.../exp/baselines/plugen/plugen_ffhq_diffae_config.gin'
    model = load_baselines(ckpt_plugen, config_plugen, name='plugen', device='cpu')
    model = model.to(device)
    infer_control = model.flow
    decode_control = model.flow.inv_flow
    cdims_mus = get_gmm_mus_plugen(n_classes)
    cdims_mus = cdims_mus.to(device)

    # load data
    dataset = LatentImagesAttributesDataset(
        db_path='.../data/stylegan2-ffhq/processed',
        attributes=['gender', 'glasses', 'yaw', 'pitch', 'baldness', 'beard', 'age', 'smile'],
        dataset_name='styleflow',
        z_sto_key=True,
    )

    # generate
    for i in tqdm(img_ids):
        z, z_sto, y, m = dataset[i]
        z, z_sto = z.unsqueeze(0).to(device), z_sto.unsqueeze(0).to(device)

        c, _ = infer_control(z)

        all_x = []
        for k in range(n_controls):
            val_min = cdims_mus[k].min()
            val_max = cdims_mus[k].max()
            c_ref = c.clone()
            c_ref = c_ref.repeat(n_samples, 1)
            eps = torch.linspace(val_min, val_max, n_samples).to(c)
            c_ref[:,k] = eps
            z_k = decode_control(c_ref)
            z_s = z_sto.repeat(n_samples, 1, 1, 1)
            x_k = diffae.render(z_s, z_k, T=250)
            all_x.append(x_k)
        f = plot_tensor_grid(all_x)
        f.savefig(os.path.join(save_path, f'traversals_ffhq_ex{i}.png'), dpi=f.dpi)


if __name__ == '__main__':
    generate_traversals()
