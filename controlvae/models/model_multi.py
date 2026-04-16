import gin
import torch
import torch.nn as nn
import pytorch_lightning as pl

from typing import Callable, List, Union

from controlvae.helpers.data_visualization import plot_class_distribution_per_control_dim


@gin.configurable
class ControlVAEMulti(pl.LightningModule):

    def __init__(
            self,
            control_extractor : Callable[[], nn.Module],
            latent_projector : Callable[[], nn.Module],
            attributes : List[str] = ['shape', 'scale', 'orientation', 'position_x', 'position_y'],
            n_classes_per_factor : List[int] = [3, 6, 40, 32, 32],
            class_values : List[List[int]] = None,
            quantized : List[bool] = [False, False, False, False, False],
            bins_values: List[Union[List[None], torch.Tensor]] = [],
            lr : float = 1e-4,
            beta_kl_c : float = 1.,
            beta_kl_k : float = 0.,
            warmup_kl_c : int = 1,
            warmup_kl_k : int = 1,
            use_contrast : bool = True,
            beta_contrast : float = 1.,
            warmup_contrast : int = 1,
            temperature : float = 1.,
            n_ex_val: int = 0,
            n_samples_per_group : int = None,
            version : str = 'vlneg',
            dataset_name : str = '',
        ):
        super().__init__()

        self.control_extractor = control_extractor()
        self.latent_projector = latent_projector()

        self.control_dim = self.control_extractor.control_dim

        self.all_attributes = attributes
        self.n_controls = len(self.all_attributes)

        self.n_classes_per_factor = n_classes_per_factor
        self.quantized = quantized
        self.bins_values = [torch.tensor(v) for v in bins_values]
        
        self.class_values = class_values

        self.register_buffer("cdim_mus", torch.zeros((self.n_controls, max(self.n_classes_per_factor))))
        self.register_buffer("cdim_sigmas", torch.ones((self.n_controls, max(self.n_classes_per_factor))))


        # for ELBO
        self.warmup_kl_c = warmup_kl_c
        self.warmup_kl_k = warmup_kl_k
        self.beta_kl_c = beta_kl_c
        self.beta_kl_k = beta_kl_k
        

        # for contrastive loss
        self.use_contrast = use_contrast
        self.warmed_up_contrast = False
        self.warmup_contrast = warmup_contrast
        self.temperature = temperature
        
        self.beta_contrast = beta_contrast    

        self.n_samples_per_group = n_samples_per_group
        self.version = version

        self.dataset_name = dataset_name # TODO: fix compute var set for real-world dataset
        
        self.lr = lr
        self.automatic_optimization = False

        # for validation step
        self.n_examples = n_ex_val
        self.validation_step_outputs = {}

    def configure_optimizers(self):
        params = list(self.control_extractor.parameters())
        params += list(self.latent_projector.parameters())

        opt = torch.optim.Adam(params, self.lr, (.9, .999))

        return opt
    
    ###
    
    def convert_class_values_to_indices(self, a):
        new_a = []
        for i in range(self.n_controls):
            if len(self.class_values[i]) > 0:
                classes_i = torch.tensor(self.class_values[i]).to(a.device)
                a_i = a[:, i]
                a_ids = torch.searchsorted(classes_i.contiguous(), a_i.contiguous())
            else:
                a_ids = a[:, i]
            new_a.append(a_ids.unsqueeze(1))
        new_a = torch.cat(new_a, dim=1)
        return new_a

    def process_attributes(self, attr):
        attr = attr.to(self.device)
        if self.class_values is not None:
            attr = self.convert_class_values_to_indices(attr)

        # assign class value to quantized attributes
        for k in range(self.n_controls):
            if self.quantized[k]:
                data = attr[:, k]
                classes = torch.bucketize(data, self.bins_values[k].to(attr.device))
                attr[:, k] = classes.reshape(-1, attr.shape[-1])

        attr = attr.to(torch.int32)
        
        return attr
    
    
    ### cf. ELBO:

    @staticmethod
    def reparametrize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        z = torch.randn_like(mu) * std + mu
        return z
    
    @staticmethod
    def compute_kl(mu1, logvar1):
        kl = (- 0.5 * (1 + logvar1 - mu1.pow(2) - torch.exp(logvar1))).sum(1).mean()
        return kl
    
    @staticmethod
    def compute_reconstruction_loss(x, x_hat, method='bce'):
        if method == 'bce':
            loss = torch.nn.functional.binary_cross_entropy(x_hat, x, reduction="none").sum(1).mean()
        elif method == 'mse':
            loss = torch.nn.functional.mse_loss(x, x_hat, reduction="none").sum(1).mean()
        else:
            raise NotImplementedError(f'no implementation for method {method}')
        return loss


    ### cf. Contrastive loss:
    
    def compute_control_embedding_distance(self, c1, c2):
        return torch.abs(c1 - c2)
    
    
    def compute_variation_sets(self, c, g):
        var_sets = {}

        for k in range(self.n_controls):
            mask = (g[:,0] == k)
            g_k = g[mask]
            if g_k.shape[0] == 0:
                continue
            c_k = c[mask]

            unique_groups = torch.unique(g_k[:,1])  
            set_list = []
            for i in range(unique_groups.shape[0]):
                mask_group_i = g_k[:,1] == unique_groups[i]
                c_group_i = c_k[mask_group_i]

                if self.dataset_name == 'styleflow':
                    c_group_i_other = c_group_i[1:,:] 
                    c_group_i_ref = c_group_i[0,:].repeat(c_group_i_other.shape[0], 1)
                    var_set_i = self.compute_control_embedding_distance(c_group_i_other, c_group_i_ref)

                    set_list.append(var_set_i)
                else:
                    if self.n_samples_per_group is not None:
                        n_samples_in_groups = self.n_samples_per_group + 1
                    else:
                        n_samples_in_groups = self.n_classes_per_factor[k]

                    all_c_group_i = list(torch.split(c_group_i, n_samples_in_groups, dim=0))
                    n_same_group = len(all_c_group_i)
                    if n_same_group > 1:
                        print(f"warning same group was sampled {n_same_group} times in the batch (this may occur when using a weighted balanced sampler in the dataloader)")

                    for j in range(n_same_group):
                        c_group_i_j = all_c_group_i[j]
                        c_group_i_j_other = c_group_i_j[1:,:] 
                        c_group_i_j_ref = c_group_i_j[0,:].repeat(c_group_i_j_other.shape[0], 1)
                        var_set_i = self.compute_control_embedding_distance(c_group_i_j_other, c_group_i_j_ref)

                        set_list.append(var_set_i)

            var_sets[k] = torch.cat(set_list, dim=0)
        
        return var_sets
    
    def sample_contrastive_samples_variation_set(self, v_k, v, control_dims_batch, j):
        n_controls = control_dims_batch.shape[0]

        neg_set_k = []

        if self.version == 'vlnegK2':
            neg_set_other_dims = {}
            n_dim_shuffled = n_controls - 1
            remain_dims = torch.arange(self.n_controls, self.control_dim, device=self.device)
            indices_remain_dims = self.select_random_indices(n_dim_shuffled, remain_dims.shape[0])
            select_dims = remain_dims[indices_remain_dims]

        
        n_samples_per_other_cdim = v_k.shape[0] // (n_controls - 1)
        rest = v_k.shape[0] % (n_controls - 1)
        cdims_indices = torch.cat([torch.arange(j), torch.arange(j+1, n_controls)]).to(self.device)
        cdims_indices_shuffle = cdims_indices[torch.randperm(n_controls - 1)]
    
        for i in range(n_controls - 1):
            n_samples_cdim = n_samples_per_other_cdim
            if rest > 0:
                n_samples_cdim += 1
                rest -= 1
            if n_samples_cdim == 0 and rest == 0:
                break
            l = control_dims_batch[cdims_indices_shuffle[i].item()].item()
            selected_indices = self.select_random_indices(n_samples_cdim, v[l].shape[0])
            if self.version == 'vlneg':
                neg_set_k.append(v[l][selected_indices])
            elif self.version == 'vlnegK':
                neg_set_k.append(v[l][selected_indices][:,:self.n_controls])
            elif self.version == 'vlnegK2':
                neg_set_k.append(v[l][selected_indices][:,:self.n_controls])
                selected_cdim = select_dims[i].item()
                selected_indices_others = self.select_random_indices(v_k.shape[0], v[l].shape[0])
                neg_set_other_dims[selected_cdim] = v[l][selected_indices_others][:,selected_cdim]
            else:
                raise NotImplementedError(f'no method implemented to sample negatives for version {self.version}')
        
        neg_set_k = torch.cat(neg_set_k, dim=0)
        if self.version == 'vlneg':
            neg_set = neg_set_k
        elif self.version == 'vlnegK':
            neg_set = v_k.clone()
            neg_set[:,:self.n_controls] = neg_set_k
        elif self.version == 'vlnegK2':
            neg_set = v_k.clone()
            neg_set[:,:self.n_controls] = neg_set_k
            for n in range(n_dim_shuffled):
                selected_cdim = select_dims[n].item()
                neg_set[:, selected_cdim] = neg_set_other_dims[selected_cdim]
        
        return neg_set
    
    def select_random_indices(self, n_samples, n_available):
        if n_samples <= n_available:
            indices = torch.randperm(n_available)[:n_samples]
        else:
            indices = torch.cat([torch.arange(n_available), torch.randint(0, n_available, size=[n_samples - n_available])])
        return indices.to(self.device)
    
    def compute_contrastive_loss(self, query_set, positive_set, negative_set, k):
        l_pos = torch.sum(query_set * positive_set, dim=1, keepdim=True)
        l_neg = torch.matmul(query_set, negative_set.T.detach())
                
        logits = torch.cat([l_pos, l_neg], dim=1)

        logits /= self.temperature

        # Log average cosine similarities
        self.log(f"cosine_similarity/pos c{k}", l_pos.mean(), prog_bar=True, on_step=True)
        self.log(f"cosine_similarity/neg c{k}", l_neg.mean(), prog_bar=True, on_step=True)
        self.log(f"cosine_similarity/pos_min c{k}", l_pos.min())
        self.log(f"cosine_similarity/neg_max c{k}", l_neg.max())
        # Optional: log histograms to inspect distributions
        self.logger.experiment.add_histogram(f"cosine_similarity/pos_dist c{k}", l_pos, self.global_step)
        self.logger.experiment.add_histogram(f"cosine_similarity/neg_dist c{k}", l_neg.view(-1), self.global_step)

        # Labels: positive key is at index 0
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=self.device)
        loss = torch.nn.functional.cross_entropy(logits, labels)

        return loss

    ###

    @staticmethod
    def get_beta(beta, current_step, warmup_steps):
        warmed_up = False
        current_beta = 0.
        if current_step >= warmup_steps:
            warmed_up = True
            current_beta = min(beta, beta * (current_step - warmup_steps) / warmup_steps)
        return current_beta, warmed_up

    def training_step(self, batch, batch_idx):
    
        opt = self.optimizers()
        
        z, f, g = batch
        z, f, g = z.to(self.device), f.to(self.device), g.to(self.device)

        if self.z_min is not None and self.z_max is not None:
            z = self.normalize_latents(z)

        controls_dim_in_batch = torch.unique(g[:,0])
        
        # init
        loss = None

        loss_rec_z = None
        beta_kl_c = None
        kl_controls = None
        beta_kl_k = None
        kl_controls_K = None
        kl_controls_rest = None

        loss_contrastive = None

        # 1 - COMPUTE ELBO Latent VAE (cf. TwoStageVAE)
        # encode control
        mu_c, logvar_c = self.control_extractor(z)
        c = self.reparametrize(mu_c, logvar_c)

        # decode control
        z_hat = self.latent_projector(c)
        loss_rec_z = self.compute_reconstruction_loss(z, z_hat, method='mse')

        # compute KL
        kl_controls_K = self.compute_kl(mu_c[:,:self.n_controls], logvar_c[:,:self.n_controls])
        kl_controls_rest =self.compute_kl(mu_c[:,self.n_controls:], logvar_c[:,self.n_controls:])


        # 2 - COMPUTE CONTRASTIVE LOSS BETWEEN GENERATED POSITIVES / NEGATIVES AND GENERATED QUERY        
        if self.use_contrast and self.warmed_up_contrast:
            
            loss_contrastive = torch.zeros(controls_dim_in_batch.shape[0]).to(self.device)

            # build groups from batch examples and compute variation sets
            v = self.compute_variation_sets(c, g)
                        
            for j in range(controls_dim_in_batch.shape[0]):
                k = controls_dim_in_batch[j].item()

                v_k = v[k]
                
                # random split into query and pos sets
                if v_k.shape[0] % 2 > 0:  # need to pair each query to a positive
                    v_k = torch.cat([v_k, v_k[-1:].clone()], dim=0)
                n_v_k = v_k.shape[0]
                indices_k = torch.randperm(n_v_k)[:n_v_k // 2]
                m_k = torch.ones(n_v_k, dtype=torch.bool, device=self.device)
                m_k[indices_k] = False

                q_set = v_k[m_k]
                pos_set = v_k[~m_k]

                neg_set = self.sample_contrastive_samples_variation_set(v_k, v, controls_dim_in_batch, j)

                self.log(f"number of samples in variation space v{k}", n_v_k)

                # project variation sets on hypersphere before computing contrastive loss
                q = torch.nn.functional.normalize(q_set, dim=1)
                pos = torch.nn.functional.normalize(pos_set, dim=1)
                neg = torch.nn.functional.normalize(neg_set, dim=1)

                loss_contrastive[j] = self.compute_contrastive_loss(q, pos, neg, k)

                self.log(f"loss_contrastive per cdim/c{k}", loss_contrastive[j].item())

            loss_contrastive = torch.mean(loss_contrastive)

        # FULL LOSS
        loss = loss_rec_z

        beta_kl_c, _ = self.get_beta(self.beta_kl_c, self.global_step, self.warmup_kl_c)
        beta_kl_k, _ = self.get_beta(self.beta_kl_k, self.global_step, self.warmup_kl_k)
        kl_controls = (beta_kl_k * kl_controls_K + beta_kl_c * kl_controls_rest)
        loss += kl_controls

        if self.use_contrast:
            beta_contrast, self.warmed_up_contrast = self.get_beta(self.beta_contrast, self.global_step, self.warmup_contrast)
            if self.warmed_up_contrast and loss_contrastive is not None:
                loss += (beta_contrast * loss_contrastive)
    

        # OPTIMIZATION
        opt.zero_grad()
        loss.backward()
        opt.step()

        # LOG
        if loss is not None:
            self.log("loss", loss)

        if loss_rec_z is not None:
            self.log("loss reconstruction z", loss_rec_z)
        
        if kl_controls is not None:
            self.log("kl_c", kl_controls)
            if kl_controls_K is not None:
                self.log("kl_K", kl_controls_K)
            if kl_controls_rest is not None:
                self.log("kl_rest", kl_controls_rest) 
            
        if beta_kl_c is not None:
            self.log("beta kl controls", beta_kl_c)
        if beta_kl_k is not None:
            self.log("beta kl K", beta_kl_k)

        if loss_contrastive is not None:
            self.log("loss contrastive", loss_contrastive)                


    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        if self.trainer is not None:
            
            z, f, g = batch
            z, f, g = z.to(self.device), f.to(self.device), g.to(self.device)

            controls_dim_in_batch = torch.unique(g[:,0])

            a = self.process_attributes(f)

            # Evaluate reconstruction error
            c, _ = self.control_extractor(z)

            z_hat = self.latent_projector(c)
            loss_rec_z = self.compute_reconstruction_loss(z, z_hat, method='mse')
            self.log('validation', loss_rec_z)

            # compute reconstruction from ck+noise
            # to assess control latents informativness
            eps = torch.randn((c.shape[0], self.control_dim - self.n_controls)).to(self.device)
            c_noise = torch.cat([c[:, :self.n_controls], eps], dim=1)
            z_noise_hat = self.latent_projector(c_noise)
            loss_rec_z_cnoise = self.compute_reconstruction_loss(z_hat, z_noise_hat, method='mse')
            self.log('val loss reconstruction z from ck + noise', loss_rec_z_cnoise)
            
            if self.n_examples > 0:
                for j in range(controls_dim_in_batch.shape[0]):
                    k = controls_dim_in_batch[j].item()

                    ex_ck = self.validation_step_outputs.get(f"c{k}", [])
                    n_ex_ck = 0
                    if len(ex_ck) > 0:
                        for n in ex_ck:
                            n_ex_ck += n.shape[0]

                    if len(ex_ck) == 0 or n_ex_ck < self.n_examples:
                        n_ex = self.n_examples - n_ex_ck
                        
                        self.validation_step_outputs[f"c{k}"] = self.validation_step_outputs.get(f"c{k}", []) + [c[:n_ex, k].squeeze()]
                        self.validation_step_outputs[f"a{k}"] = self.validation_step_outputs.get(f"a{k}", []) + [a[:n_ex, k].squeeze()]

    def on_validation_epoch_end(self):
        if self.n_examples > 0:
            # mus = torch.zeros((self.n_controls, max(self.n_classes_per_factor)))
            # sigmas = torch.ones((self.n_controls, max(self.n_classes_per_factor)))

            for k in range(self.n_controls):
                ck_list = self.validation_step_outputs.get(f"c{k}", [])
                if len(ck_list) == 0:
                    continue
                ck = torch.cat(ck_list)
                ak = torch.cat(self.validation_step_outputs.get(f"a{k}"))
                f = plot_class_distribution_per_control_dim(ck, ak, self.n_classes_per_factor[k], cdim=k, figsize=(8, 3))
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
