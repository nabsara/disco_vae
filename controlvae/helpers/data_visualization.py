import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde


def plot_img(data, labels = None, n_row : int = 2, n_col : int = 4):
    if data.shape[1] == 3: # if RGB channels
        data = data.permute(0, 2, 3, 1)
    data = data.cpu()
    if labels is not None:
        labels = labels.cpu()
    fig, axes = plt.subplots(n_row, n_col, figsize=(1.*n_col,1.5*n_row))
    for i in range(n_col*n_row):
        ax = axes[i//n_col, i%n_col]
        ax.imshow(data[i].squeeze(0), cmap='gray')
        if labels is not None:
            ax.set_title(f'Label: {labels[i]}')
        # ax.set_xticks([])
        # ax.set_yticks([])
        ax.axis('off')
    plt.tight_layout(pad=.5)
    return fig


def plot_class_distribution_per_control_dim(ck, fk, num_classes, cdim, figsize=(8, 3), min_range = -10, max_range = 10):
    ck = ck.detach().cpu().numpy()
    fk = fk.detach().cpu().numpy()

    cmap = plt.get_cmap('winter', num_classes)
    colors = [cmap(i) for i in range(num_classes)]

    f, ax = plt.subplots(1, figsize=figsize)

    for k in range(num_classes):
        values = ck[fk == k]
        if len(values) < 2:
            continue  # KDE needs at least 2 points

        kde = gaussian_kde(values)
        x_grid = np.linspace(min_range, max_range, 500)
        ax.plot(x_grid, kde(x_grid), label=f"Class {k}", color=colors[k])
    
    # Set title and labels
    ax.set_title('control distributions per classes', fontsize=14, weight='bold')
    ax.set_xlabel(f'control dim c{cdim}', fontsize=12)
    ax.set_ylabel('density', fontsize=12)

    ax.grid(True, linestyle=':', alpha=0.7)

    plt.tight_layout()
    return f


def plot_features_extraction(c_gt, c_rec, z=None, descriptor_name="", figsize=(10, 5), range_min=-1.2, range_max=1.2):
    # Create figure and axis
    f, ax = plt.subplots(1, figsize=figsize)

    # Convert tensors to NumPy arrays
    gt = c_gt.detach().cpu().numpy()
    rec = None
    if c_rec is not None:
        rec = c_rec.detach().cpu().numpy()
    if z is not None:
        z = z.detach().cpu().numpy()
    
    # Plot each line with label
    ax.plot(gt, label='Ground Truth', color='C0', linewidth=2)
    if c_rec is not None:
        ax.plot(rec, label='c', color='C1', linestyle='--', linewidth=2, alpha=0.9)
    if z is not None:
        ax.plot(z, label='z', color='C2', linestyle='-.', linewidth=2, alpha=0.6)
    
    # Set title and labels
    ax.set_title(descriptor_name, fontsize=14, weight='bold')
    ax.set_xlabel('latent frames', fontsize=12)
    ax.set_ylabel('control variable', fontsize=12)

    # Set y-axis limits
    ax.set_ylim(range_min, range_max)

    # Add legend and grid
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.7)

    # Improve layout
    plt.tight_layout()
    return f


def plot_img2(data, factors = None, n_row : int = 2, n_col : int = 4, legend = []):
    if isinstance(data, torch.Tensor):
        data = data.permute(0, 2, 3, 1).detach().cpu().numpy()
        if factors is not None:
           factors = factors.detach().cpu().numpy() 
    if factors is not None:
        labels = ['[' + ' , '.join(str(f) for f in factors[i]) + ']' for i in range(factors.shape[0])]
    else: 
        labels = None
    fig, axes = plt.subplots(n_row, n_col, figsize=(2.*n_col,1.5*n_row))
    for i in range(n_col*n_row):
        if n_row == 1:
            ax = axes[i]
        else:
            ax = axes[i//n_col, i%n_col]
        ax.imshow(data[i].squeeze(-1), cmap='gray')
        if labels is not None:
            ax.set_title(f'{labels[i]}')
        if i%n_col == 0  and len(legend) > 0:
            ax.set_title(f'{legend[i//n_col]}')
        ax.axis('off')
    plt.tight_layout(pad=.5)
    return fig