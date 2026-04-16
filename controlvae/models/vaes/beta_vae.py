import gin
import torch
import torch.nn as nn
import pytorch_lightning as pl
from typing import Callable

from controlvae.helpers.data_visualization import plot_img


# UTILS

def get_activation_name(activation):
    """Given a string or a `torch.nn.modules.activation` return the name of the activation."""
    if isinstance(activation, str):
        return activation

    mapper = {nn.LeakyReLU: "leaky_relu", nn.ReLU: "relu", nn.Tanh: "tanh",
              nn.Sigmoid: "sigmoid", nn.Softmax: "sigmoid"}
    for k, v in mapper.items():
        if isinstance(activation, k):
            return k

    raise ValueError("Unkown given activation type : {}".format(activation))


def get_gain(activation):
    """Given an object of `torch.nn.modules.activation` or an activation name
    return the correct gain."""
    if activation is None:
        return 1

    activation_name = get_activation_name(activation)

    param = None if activation_name != "leaky_relu" else activation.negative_slope
    gain = nn.init.calculate_gain(activation_name, param)

    return gain

def linear_init(layer, activation="relu"):
    """Initialize a linear layer.
    Args:
        layer (nn.Linear): parameters to initialize.
        activation (`torch.nn.modules.activation` or str, optional) activation that
            will be used on the `layer`.
    """
    x = layer.weight

    if activation is None:
        return nn.init.xavier_uniform_(x)

    activation_name = get_activation_name(activation)

    if activation_name == "leaky_relu":
        a = 0 if isinstance(activation, str) else activation.negative_slope
        return nn.init.kaiming_uniform_(x, a=a, nonlinearity='leaky_relu')
    elif activation_name == "relu":
        return nn.init.kaiming_uniform_(x, nonlinearity='relu')
    elif activation_name in ["sigmoid", "tanh"]:
        return nn.init.xavier_uniform_(x, gain=get_gain(activation))


def weights_init(module):
    if isinstance(module, torch.nn.modules.conv._ConvNd):
        # TO-DO: check litterature
        linear_init(module)
    elif isinstance(module, nn.Linear):
        linear_init(module)


# NETWORKS
# dSprites dataset :
@gin.configurable
class ConvEncoder(nn.Module):
    
    def __init__(self, in_chan : int = 1, latent_dim : int = 10):
        super().__init__()

        self.in_chan = in_chan
        self.latent_dim = latent_dim

        self.conv1 = nn.Conv2d(self.in_chan, 32, 4, 2, padding=1)   
        self.conv2 = nn.Conv2d(32, 32, 4, 2, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 4, 2, padding=1)
        self.conv4 = nn.Conv2d(32, 32, 4, 2, padding=1)

        self.lin1 = nn.Linear(512, 256)
        self.lin2 = nn.Linear(256, 256)

        self.mu_logvar_gen = nn.Linear(256, self.latent_dim * 2)

    def forward(self, x):
        batch_size = x.shape[0]

        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = torch.relu(self.conv4(x))

        x = x.contiguous().view((batch_size, -1))
        x = torch.relu(self.lin1(x))
        x = torch.relu(self.lin2(x))

        mu_logvar = self.mu_logvar_gen(x)
        mu, logvar = mu_logvar.view(-1, self.latent_dim, 2).unbind(-1)
          
        return mu, logvar


@gin.configurable
class ConvDecoder(nn.Module):
    
    def __init__(self, in_chan : int = 1, latent_dim : int = 10):
        super().__init__()

        self.in_chan = in_chan
        self.latent_dim = latent_dim

        self.lin1 = nn.Linear(self.latent_dim, 256)
        self.lin2 = nn.Linear(256, 256)
        self.lin3 = nn.Linear(256, 512)

        self.conv1 = nn.ConvTranspose2d(32, 32, 4, 2, padding=1)
        self.conv2 = nn.ConvTranspose2d(32, 32, 4, 2, padding=1)
        self.conv3 = nn.ConvTranspose2d(32, 32, 4, 2, padding=1)
        self.conv4 = nn.ConvTranspose2d(32, self.in_chan, 4, 2, padding=1)

    def forward(self, z):
        batch_size = z.size(0)

        x = torch.relu(self.lin1(z))
        x = torch.relu(self.lin2(x))
        x = torch.relu(self.lin3(x))
        x = x.view(batch_size, 32, 4, 4)

        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = torch.sigmoid(self.conv4(x))

        return x

# 3DShapes dataset
@gin.configurable
class ConvEncoder3DShapes(nn.Module):
    
    def __init__(self, in_chan : int = 3, latent_dim : int = 64):
        super().__init__()

        self.in_chan = in_chan
        self.latent_dim = latent_dim

        self.conv1 = nn.Sequential(
            nn.Conv2d(self.in_chan, 64, 7, 1, padding=3),
            nn.LeakyReLU(),
        )   
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, 4, 2, padding=1),
            nn.LeakyReLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, 4, 2, padding=1),
            nn.LeakyReLU(),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 256, 4, 2, padding=1),
            nn.LeakyReLU(),
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(256, 256, 4, 2, padding=1),
            nn.LeakyReLU(),
        )

        self.lin1 = nn.Sequential(
            nn.Linear(4096, 256),
            nn.LeakyReLU(),
        )
        self.lin2 = nn.Sequential(
            nn.Linear(256, 256),
            nn.LeakyReLU(),
        )

        self.mu_logvar_gen = nn.Linear(256, self.latent_dim * 2)

    def forward(self, x):
        batch_size = x.shape[0]

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)

        # x = x.view((batch_size, -1))
        x = x.reshape((batch_size, -1))
        x = self.lin1(x)
        x = self.lin2(x)

        mu_logvar = self.mu_logvar_gen(x)
        # mu, logvar = mu_logvar.view(-1, self.latent_dim, 2).unbind(-1)
        mu, logvar = torch.chunk(mu_logvar, chunks=2, dim=-1)
          
        return mu, logvar


@gin.configurable
class ConvDecoder3DShapes(nn.Module):
    
    def __init__(self, in_chan : int = 3, latent_dim : int = 64):
        super().__init__()

        self.in_chan = in_chan
        self.latent_dim = latent_dim

        self.lin1 = nn.Sequential(
            nn.Linear(self.latent_dim, 256),
            nn.ReLU(),
        )
        self.lin2 = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.lin3 = nn.Sequential(
            nn.Linear(256, 4096),
            nn.ReLU(),
        )

        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(256, 256, 4, 2, padding=1),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.ConvTranspose2d(256, 256, 4, 2, padding=1),
            nn.ReLU(),
        )
        self.conv3 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, padding=1),
            nn.ReLU(),
        )
        self.conv4 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, padding=1),
            nn.ReLU(),
        )
        self.conv5 = nn.ConvTranspose2d(64, self.in_chan, 7, 1, padding=3)

    def forward(self, z):
        batch_size = z.shape[0]

        x = self.lin1(z)
        x = self.lin2(x)
        x = self.lin3(x)
        x = x.view(batch_size, 256, 4, 4)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = torch.sigmoid(self.conv5(x))  # normalized output image between 0. and 1.

        return x


# dSprites dataset :
@gin.configurable
class ConvEncoderMNIST(nn.Module):
    
    def __init__(self, in_chan : int = 1, latent_dim : int = 10):
        super().__init__()

        self.in_chan = in_chan
        self.latent_dim = latent_dim

        self.conv1 = nn.Conv2d(self.in_chan, 32, 4, 2, padding=1)   
        self.conv2 = nn.Conv2d(32, 32, 4, 2, padding=2)
        self.conv3 = nn.Conv2d(32, 32, 4, 2, padding=1)

        self.lin1 = nn.Linear(512, 256)
        self.lin2 = nn.Linear(256, 256)

        self.mu_logvar_gen = nn.Linear(256, self.latent_dim * 2)

    def forward(self, x):
        batch_size = x.shape[0]

        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))

        x = x.contiguous().view((batch_size, -1))
        x = torch.relu(self.lin1(x))
        x = torch.relu(self.lin2(x))

        mu_logvar = self.mu_logvar_gen(x)
        mu, logvar = torch.chunk(mu_logvar, chunks=2, dim=-1)
          
        return mu, logvar


@gin.configurable
class ConvDecoderMNIST(nn.Module):
    
    def __init__(self, in_chan : int = 1, latent_dim : int = 10):
        super().__init__()

        self.in_chan = in_chan
        self.latent_dim = latent_dim

        self.lin1 = nn.Linear(self.latent_dim, 256)
        self.lin2 = nn.Linear(256, 256)
        self.lin3 = nn.Linear(256, 512)

        self.conv1 = nn.ConvTranspose2d(32, 32, 4, 2, padding=1)
        self.conv2 = nn.ConvTranspose2d(32, 32, 4, 2, padding=2)
        self.conv3 = nn.ConvTranspose2d(32, self.in_chan, 4, 2, padding=1)

    def forward(self, z):
        batch_size = z.size(0)

        x = torch.relu(self.lin1(z))
        x = torch.relu(self.lin2(x))
        x = torch.relu(self.lin3(x))
        x = x.view(batch_size, 32, 4, 4)

        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.sigmoid(self.conv3(x))

        return x


# MODEL

@gin.configurable
class BetaVAE(pl.LightningModule):

    def __init__(
            self, 
            encoder : Callable[[], nn.Module],
            decoder : Callable[[], nn.Module],
            beta : float = 1.,
            warmup : int = 1,
            lr : float = 1e-4,
            normalize_loss : bool = False,
            n_ex_val: int = 8,
        ):
        super().__init__()

        self.encoder = encoder()
        self.decoder = decoder()

        self.latent_dim = self.encoder.latent_dim

        self.lr = lr
        self.beta = beta
        self.warmup = warmup

        self.normalize_loss = normalize_loss
        # self.reconstruction_loss = loss_fn()        

        self.automatic_optimization = False

        # for validation step
        self.eval_number = 0
        self.n_examples = n_ex_val
        self.validation_step_outputs = {}

        # initialize weights
        self.encoder.apply(weights_init)
        self.decoder.apply(weights_init)

    def configure_optimizers(self):
        vae_param = list(self.encoder.parameters())
        vae_param += list(self.decoder.parameters())

        vae_opt = torch.optim.Adam(vae_param, self.lr, (.9, .999))

        return vae_opt

    def forward(self, x):
        return self.decode(self.encode(x))
    
    def encode(self, x):
        z, _ = self.encoder(x)  # z = mu
        # z, _ = self.reparametrize(mu, sigma)
        return z
    
    def decode(self, z):
        return self.decoder(z)
    
    # @staticmethod
    # def reparametrize(mean, std):
    #     var = std * std
    #     logvar = torch.log(var)
    #     z = torch.randn_like(mean) * std + mean
    #     kl = (mean * mean + var - logvar - 1).sum(dim=-1).mean(dim=0)
    #     return z, kl

    def compute_reconstruction(self, input, target):
        loss = torch.nn.functional.binary_cross_entropy(input, target, reduction="none").mean(dim=0).sum()
        if self.normalize_loss:
            img_size = input.shape[-1] * input.shape[-2]
            loss /= img_size
        return loss
    
    @staticmethod
    def reparametrize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        z = torch.randn_like(mu) * std + mu
        # kl = (-0.5 * torch.sum(1 + logvar - mu.pow(2) - torch.exp(logvar), dim=-1)).mean(dim=0)
        kl = (- 0.5 * (1 + logvar - mu.pow(2) - torch.exp(logvar)).mean(dim=0)).sum()
        return z, kl

    def get_beta(self):
        if self.global_step < self.warmup:
            return 0.
        else:
            return min(self.beta, self.beta * (self.global_step - self.warmup) / self.warmup)
    
    def get_beta_linear_annealing(self):
        if self.warmup == 0 or self.global_step > self.warmup:
            annealed = 1.
        else:
            annealed = min(1., self.global_step / self.warmup)
        return self.beta * annealed

    def training_step(self, batch, batch_idx):
        opt = self.optimizers()
        x, _ = batch
        x = x.to(self.device)

        mu, sigma = self.encoder(x)
        z, kl = self.reparametrize(mu, sigma)
        y = self.decoder(z)

        loss_rec = self.compute_reconstruction(y, x)

        # beta = self.get_beta()
        beta = self.get_beta_linear_annealing()
        loss = loss_rec + beta * kl

        # optimization
        opt.zero_grad()
        loss.backward()
        opt.step()

        # tensorboard logging
        self.log("loss_rec", loss_rec)
        self.log("loss_kl", kl)
        self.log("beta", beta)
        self.log("loss_vae", loss)

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        x, labels = batch
        x = x.to(self.device)

        mu, sigma = self.encoder(x)
        z, _ = self.reparametrize(mu, sigma)
        y = self.decoder(z)

        loss_rec = self.compute_reconstruction(y, x)

        if self.trainer is not None:
            self.log("validation", loss_rec)

            if self.n_examples > 0:
                x_ex = self.validation_step_outputs.get("x", [])
                if len(x_ex) == 0 or len(x_ex) < self.n_examples:
                    n_ex = self.n_examples - len(x_ex)
                    x_curr = [x[i].unsqueeze(0) for i in range(n_ex)]
                    self.validation_step_outputs["x"] =  x_ex + x_curr
                    y_curr = [y[i].unsqueeze(0) for i in range(n_ex)]
                    self.validation_step_outputs["y"] =  self.validation_step_outputs.get("y", []) + y_curr
                    # labels_curr = [labels[i] for i in range(n_ex)]
                    # self.validation_step_outputs["labels"] =  self.validation_step_outputs.get("labels", []) + labels_curr

    def on_validation_epoch_end(self):

        x = self.validation_step_outputs.get("x", [])
        if len(x) > 0:
            x = torch.cat(x, dim=0)
            y = torch.cat(self.validation_step_outputs["y"], dim=0)
            # labels = torch.cat(self.validation_step_outputs["labels"], dim=0)

            # if len(labels.shape) > 1:
            labels = None
        
            f_gt = plot_img(x, labels)
            f_pred = plot_img(y, labels)
            
            self.logger.experiment.add_figure("eval_ground_truth", f_gt, self.eval_number)
            self.logger.experiment.add_figure("eval_reconstruction", f_pred, self.eval_number)
        
        self.validation_step_outputs = {}
        self.eval_number += 1
