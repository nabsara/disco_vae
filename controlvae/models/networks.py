import gin
import torch
import math
import torch.nn as nn
import torch.nn.functional as F

from typing import List


def init_weights_linear(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        nn.init.normal_(m.bias)


# cf. architecture from https://github.com/daib13/TwoStageVAE/blob/master/network/two_stage_vae_model.py
# TODO: check if gamma parameter needed in decoder # z ~ N(f_2(u), \gamma_z I)
# and then sample using z = z + gamma_z * torch.randn(batch_size, latent_dim)


@gin.configurable
class LatentEncoder(nn.Module):
    def __init__(self, latent_dim=64, control_dim=64, depth=3, hidden_dim=1024, stylegan : bool = False):
        super().__init__()

        self.latent_dim = latent_dim
        self.control_dim = control_dim
        self.depth = depth
        self.hidden_dim = hidden_dim

        self.conv1 = None
        if stylegan:
            # in_dim = 9216 # cf. 1 * 18 * 512
            self.conv1 = nn.Conv1d(18, 1, 1)

        self.fc_layers = nn.ModuleList([
            nn.Linear(self.latent_dim  if i == 0 else self.hidden_dim, self.hidden_dim) 
            for i in range(self.depth)
        ])

        self.mu = nn.Linear(self.latent_dim + self.hidden_dim, self.control_dim)
        self.logvar = nn.Linear(self.latent_dim + self.hidden_dim, self.control_dim)

        self.apply(init_weights_linear)
    
    def forward(self, z):
        if self.conv1 is not None:
            z = self.conv1(z.squeeze(1)).squeeze(1)
        t = z
        for fc in self.fc_layers:
            t = torch.relu(fc(t))  
        
        t = torch.cat([z, t], dim=-1)

        mu_c = self.mu(t)
        logvar_c = self.logvar(t)
        return mu_c, logvar_c


@gin.configurable
class LatentDecoder(nn.Module):
    def __init__(self, latent_dim=64, control_dim=64, depth=3, hidden_dim=1024, stylegan : bool = False):
        super().__init__()

        self.latent_dim = latent_dim
        self.control_dim = control_dim
        self.depth = depth
        self.hidden_dim = hidden_dim

        self.fc_layers = nn.ModuleList([
            nn.Linear(self.control_dim if i == 0 else self.hidden_dim, self.hidden_dim) 
            for i in range(self.depth)
        ])

        # out_dim = 9216 # cf. 1 * 18 * 512
        self.z_hat_layer = nn.Linear(self.control_dim + self.hidden_dim, self.latent_dim)

        self.conv1 = None
        if stylegan:
            self.conv1 = nn.Conv1d(1, 18, 1)

        # # Learnable parameter `loggamma_z`
        # self.loggamma_z = nn.Parameter(torch.zeros(()))  # Scalar parameter
        self.apply(init_weights_linear)

    def forward(self, c):
        t = c
        for fc in self.fc_layers:
            t = torch.relu(fc(t))  
        
        t = torch.cat([c, t], dim=-1)

        z = self.z_hat_layer(t)

        if self.conv1 is not None:
            z = self.conv1(z.unsqueeze(1)).unsqueeze(1)
        # # Compute `gamma_z` from `loggamma_z`
        # gamma_z = torch.exp(self.loggamma_z)

        return z  #, gamma_z
