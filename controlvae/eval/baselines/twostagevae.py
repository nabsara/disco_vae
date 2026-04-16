import gin
import torch
import torch.nn as nn
import pytorch_lightning as pl

from typing import Callable


@gin.configurable
class TwoStageVAE(pl.LightningModule):

    def __init__(
        self, 
        control_extractor : Callable[[], nn.Module],
        latent_projector : Callable[[], nn.Module],
        lr : float = 1e-4,
    ):
        super().__init__()

        self.control_extractor = control_extractor()
        self.latent_projector = latent_projector()

        self.control_dim = self.control_extractor.control_dim

        self.lr = lr

        self.automatic_optimization = False
        
    def configure_optimizers(self):
        params = list(self.control_extractor.parameters())
        params += list(self.latent_projector.parameters())

        opt = torch.optim.Adam(params, self.lr, (.9, .999))

        return opt
    
    @staticmethod
    def reparametrize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        z = torch.randn_like(mu) * std + mu
        return z
    
    @staticmethod
    def compute_kl(mu1, logvar1, mu2=None, logvar2=None):
        if mu2 is None and logvar2 is None:
            kl = (- 0.5 * (1 + logvar1 - mu1.pow(2) - torch.exp(logvar1))).sum(1).mean()
        else:
            var1 = torch.exp(logvar1)
            var2 = torch.exp(logvar2)
            kl = (- 0.5 * (1 + (logvar1 - logvar2) - ((mu2 - mu1).pow(2) / var2) - (var1 / var2))).sum(1).mean()
        return kl
    
    @staticmethod
    def compute_reconstruction_loss(x, x_hat, method='bce'):
        if method == 'bce':
            loss = torch.nn.functional.binary_cross_entropy(x_hat, x, reduction="none").sum(1).mean()
        elif method == 'mse':
            loss = torch.nn.functional.mse_loss(x, x_hat, reduction="none").sum(1).mean()
        else:
            raise NotImplementedError(f'no implementaion for method {method}')
        return loss
    
    def training_step(self, batch, batch_idx):
        opt = self.optimizers()
        
        z, _ = batch
        z = z.to(self.device)

        # encode control representation
        mu_c, logvar_c = self.control_extractor(z)
        c = self.reparametrize(mu_c, logvar_c)

        # decode control representation
        z_hat = self.latent_projector(c)
        loss_rec_z = self.compute_reconstruction_loss(z, z_hat, method='mse')

        kl_controls = self.compute_kl(mu_c, logvar_c)

        # FULL LOSS
        loss = loss_rec_z + kl_controls

        # OPTIMIZATION
        opt.zero_grad()
        loss.backward()
        opt.step()

        # LOG
        self.log("loss", loss)
        self.log("loss reconstruction z", loss_rec_z)
        self.log("kl_c", kl_controls)

    
    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        z, _ = batch
        z = z.to(self.device)

        c, _ = self.control_extractor(z)
        z_hat = self.latent_projector(c)

        loss_rec = self.compute_reconstruction_loss(z, z_hat, method='mse')

        if self.trainer is not None:
            self.log("validation", loss_rec)
