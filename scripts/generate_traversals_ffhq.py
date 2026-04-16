import click
import os
from tqdm import tqdm
import torch
import matplotlib.pyplot as plt

from controlvae.helpers.models_loader import load_pretrained_diffae
from controlvae.datasets.image_dataset import LatentImagesAttributesDataset
from controlvae.models.inference import DisCoVAE


IMG_IDS = [427, 577]

N_CONTROLS = 8

N_SAMPLES = 6

SAVE_PATH = '.../exp/model_name/evaluation'

CVAE_CKPTS = [
    [
    '.../exp/c0/discovae_ffhq_c0_gender.ckpt',
    '.../exp/c1/discovae_ffhq_c1_glasses.ckpt',
    '.../exp/c2/discovae_ffhq_c2_age.ckpt',
    '.../exp/c3/discovae_ffhq_c3_smile.ckpt',
    '.../exp/c4/discovae_ffhq_c4_yaw.ckpt',
    '.../exp/c5/discovae_ffhq_c5_baldness.ckpt',
    '.../exp/c6/discovae_ffhq_c6_pitch.ckpt',
    '.../exp/c7/discovae_ffhq_c7_beard.ckpt',
    ]
]

# CVAE_CKPTS = [
#     ['.../exp/c0/discovae_ffhq_c0_gender.ckpt'],
#     ['.../exp/c0/discovae_ffhq_c0_glasses.ckpt'],
#     ['.../exp/c0/discovae_ffhq_c0_age.ckpt'],
#     ['.../exp/c0/discovae_ffhq_c0_smile.ckpt'],
#     ['.../exp/c0/discovae_ffhq_c0_yaw.ckpt'],
#     ['.../exp/c0/discovae_ffhq_c0_baldness.ckpt'],
#     ['.../exp/c0/discovae_ffhq_c0_pitch.ckpt'],
#     ['.../exp/c0/discovae_ffhq_c0_beard.ckpt'],
# ]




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
@click.option('-p', '--cvae_ckpt', multiple=True, default=CVAE_CKPTS, help='path to control vae checkpoint that learned control variable c_{k-1}')
@click.option('--n_controls', default=N_CONTROLS)
@click.option('--n_samples', default=N_SAMPLES)
@click.option('--device', default='cuda')
def generate_traversals(save_path, img_ids, cvae_ckpt, n_controls, n_samples, device):
    torch.set_grad_enabled(False)

    print(save_path)
    os.makedirs(save_path, exist_ok=True)

    # pretrained latent model
    diffae_ckpt = '.../diffae'
    diffae = load_pretrained_diffae(diffae_ckpt, device)
    
    # load cvae model
    models = []
    cdims_mus = []

    for i in range(len(cvae_ckpt)):
        model = DisCoVAE(ckpt_paths=cvae_ckpt[i], latent_dim=512, depth=3, hidden_dim=1024, device=device)
        models.append(model)
        cdims_mus.append(model.get_gmm_mus_cvae())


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
        
        if len(models) == 1:
            c = models[0].infer_control(z)

        all_x = []
        # for k in range(n_controls):
        for k in [0, 1, 2, 3, 4]:
            if len(models) > 1:
                c = models[k].infer_control(z)
                val_min = cdims_mus[k][0].min()
                val_max = cdims_mus[k][0].max()
            else:
                val_min = cdims_mus[0][k].min()
                val_max = cdims_mus[0][k].max()
            c_ref = c.clone()
            c_ref = c_ref.repeat(n_samples, 1)
            eps = torch.linspace(val_min, val_max, n_samples).to(c)
            if len(models) > 1:
                c_ref[:,0] = eps
                z_k = models[k].decode_control(c_ref)
            else:
                c_ref[:,k] = eps
                z_k = models[0].decode_control(c_ref)
            
            z_s = z_sto.repeat(n_samples, 1, 1, 1)
            x_k = diffae.render(z_s, z_k, T=250)
            all_x.append(x_k)
        f = plot_tensor_grid(all_x)
        f.savefig(os.path.join(save_path, f'traversals_ffhq_ex{i}.png'), dpi=f.dpi)


if __name__ == '__main__':
    generate_traversals()
