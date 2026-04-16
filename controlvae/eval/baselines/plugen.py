import gin
import torch
import torch.nn as nn
import torch.distributions as D
import pytorch_lightning as pl

from controlvae.eval.baselines.NICE import NiceFlow
from controlvae.helpers.data_visualization import plot_class_distribution_per_control_dim

# batch = 32
# n_epoch = 1000 --> n_steps = 250000

@gin.configurable
class PluGeN(pl.LightningModule):

    def __init__(
            self, 
            latent_dim = 512,
            attributes = ['shape', 'scale', 'orientation', 'position_x', 'position_y'],
            n_classes_per_attributes = [3, 6, 40, 32, 32],
            sigma_init = 0.4,
            sigma_decay = 0.999,
            lr = 1e-4,
            use_grad_clip = True,
            var_ratio_filepath=None,
            n_ex_val = 1000,
        ):
        super().__init__()

        self.latent_dim = latent_dim
        self.all_attributes = attributes
        self.control_dim = len(attributes)
        self.style_dim = self.latent_dim - self.control_dim

        self.flow = NiceFlow(input_dim=self.latent_dim, n_layers=4, n_couplings=4, hidden_dim=512)
        
        self.sigma_init = sigma_init  # cf. paper sigma0
        self.sigma_decay = sigma_decay  # cf. paper gamma

        self.n_classes_per_attributes = n_classes_per_attributes

        self.var_ratio_filepath = var_ratio_filepath
        self.var_ratio = torch.FloatTensor([0.5] * self.control_dim)
        if self.var_ratio_filepath is not None:
            self.var_ratio = torch.load(self.var_ratio_filepath)

        self.use_grad_clip = use_grad_clip
        self.lr = lr

        self.automatic_optimization = False

        # for validation step
        self.n_examples = n_ex_val
        self.validation_step_outputs = {}

    def configure_optimizers(self):
        params = list(self.flow.parameters())
        opt = torch.optim.Adam(params, lr=self.lr)
        return opt
    
    def normalize_attr(self, x, invert=False):
        max_values = torch.tensor(self.n_classes_per_attributes).unsqueeze(0).to(self.device) - 1
        if not invert:
            # normalize between -1 and 1
            x = x / max_values
            x = 2 * x - 1
        else:
            x = (0.5 * (x + 1))
            x = max_values * x 
        return x
    
    def get_cs_distributions(self, a):
        # progress = self.global_step / 50
        # progress = self.current_epoch / 50 if self.current_epoch <= 50 else 1
        progress = self.current_epoch
        current_sigma = self.sigma_init * (self.sigma_decay**progress) * torch.ones_like(a, device=a.device)

        for i in range(self.control_dim):
            for n in range(self.n_classes_per_attributes[i]):
                v = self.var_ratio[i].to(self.device)
                sigma_n = current_sigma[:, i] * torch.sqrt(sum(v>0) * v[n]).to(self.device)

                current_sigma[:, i] = torch.where(
                    abs(a[:, i] - (-1 + n * (2.0 / (self.n_classes_per_attributes[i] - 1)))) < 1e-3,
                    sigma_n,
                    current_sigma[:, i],
                )

        # Define control distribution
        c_dist = D.Normal(a, current_sigma)

        # define style distribution
        s_dist = D.Normal(
            torch.zeros((a.shape[0], self.style_dim)).to(a.device),
            torch.ones((a.shape[0], self.style_dim)).to(a.device)
        )

        return c_dist, s_dist
    
    def compute_nll(self, cs, c_dist, s_dist):
        c = cs[:, :self.control_dim]
        s = cs[:, self.control_dim:]

        c_logp = c_dist.log_prob(c)

        s_logp = s_dist.log_prob(s)

        log_likelihood = ((c_logp.sum(1, keepdim=True) + s_logp.sum(1, keepdim=True))).mean()

        return -log_likelihood
    
    def training_step(self, batch, batch_idx):
        opt = self.optimizers()

        # stylegan embeddings w[:, 0, 0:1, :]
        z, y = batch
        z, y = z.to(self.device), y.to(self.device)

        a  = self.normalize_attr(y)

        # forward pass to get control representation
        cs, log_detJ = self.flow(z)

        # Get the distribution samples
        c_dist, s_dist = self.get_cs_distributions(a)

        # compute negative log likelihood
        nll = self.compute_nll(cs, c_dist, s_dist)
        loss = nll - log_detJ

        # optimization
        opt.zero_grad()
        loss.backward()
        # gradient clipping:
        if self.use_grad_clip:
            torch.nn.utils.clip_grad_norm_(list(self.flow.parameters()), 1.)
        opt.step()

        # tensorboard
        self.log("flow_loss", loss)
        self.log("nll_loss", nll)
        self.log("log_detJ", log_detJ)

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        if self.trainer is not None:
            
            # stylegan embeddings w[:, 0, 0:1, :]
            z, y = batch
            z, y = z.to(self.device), y.to(self.device)

            a  = self.normalize_attr(y)

            # forward pass to get control representation
            cs, log_detJ = self.flow(z)

            # Get the distribution samples
            c_dist, s_dist = self.get_cs_distributions(a)

            # compute negative log likelihood
            nll = self.compute_nll(cs, c_dist, s_dist)
            loss = nll - log_detJ

            self.log('validation', loss)

            if self.n_examples > 0:
                for k in range(self.control_dim):
                    ex_ck = self.validation_step_outputs.get(f"c{k}", [])
                    n_ex_ck = 0
                    if len(ex_ck) > 0:
                        for n in ex_ck:
                            n_ex_ck += n.shape[0]

                    if len(ex_ck) == 0 or n_ex_ck < self.n_examples:
                        n_ex = self.n_examples - n_ex_ck
                        
                        self.validation_step_outputs[f"c{k}"] = self.validation_step_outputs.get(f"c{k}", []) + [cs[:n_ex, k].squeeze()]
                        self.validation_step_outputs[f"a{k}"] = self.validation_step_outputs.get(f"a{k}", []) + [y[:n_ex, k].squeeze()]

    def on_validation_epoch_end(self):

        if self.n_examples > 0:
            # mus = torch.zeros((self.n_controls, max(self.n_classes_per_factor)))
            # sigmas = torch.ones((self.n_controls, max(self.n_classes_per_factor)))

            for k in range(self.control_dim):
                ck_list = self.validation_step_outputs.get(f"c{k}", [])
                if len(ck_list) == 0:
                    continue
                ck = torch.cat(ck_list)
                ak = torch.cat(self.validation_step_outputs.get(f"a{k}"))
                f = plot_class_distribution_per_control_dim(ck, ak, self.n_classes_per_attributes[k], cdim=k, figsize=(8, 3), min_range=-1.5, max_range=1.5)
                self.logger.experiment.add_figure(f"control distributions/c_{k} - {self.all_attributes[k]}", f, self.global_step)
        
            #     n_classes = self.n_classes_per_factor[k]
            #     for n in range(n_classes):
            #         ck_n = ck[ak==n]
            #         if ck_n.numel() > 1:
            #             mus[k, n] = ck_n.mean()
            #             sigmas[k, n] = ck_n.std(unbiased=True)  # Unbiased estimator (divides by N-1)
            
            # self.cdim_mus.copy_(mus)
            # self.cdim_sigmas.copy_(sigmas)
        
        self.validation_step_outputs = {}
