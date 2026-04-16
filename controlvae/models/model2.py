import gin
import torch
import torch.nn as nn
import pytorch_lightning as pl

from typing import Callable, List, Union

from controlvae.helpers.data_visualization import plot_class_distribution_per_control_dim


@gin.configurable
class ControlVAE2(pl.LightningModule):

    def __init__(
            self,
            control_extractor : Callable[[], nn.Module],
            latent_projector : Callable[[], nn.Module],
            pretrained_encoders : List = [],
            pretrained_gmm_params : List = [],
            cdim : int = 0,
            attributes : List[str] = ['shape'],
            n_classes_per_factor : List[int] = [3],
            class_values : List[List[int]] = None,
            quantized : List[bool] = [False],
            bins_values: List[Union[List[None], torch.Tensor]] = [],
            lr : float = 1e-4,
            beta_kl_c : float = 1.,
            warmup_kl_c : int = 1,
            beta_kl_k : float = 0.,
            warmup_kl_k : int = 1,
            use_contrast : bool = True,
            beta_contrast : float = 1.,
            warmup_contrast : int = 1,
            temperature : float = 0.07,
            n_ex_val: int = 0,
            same_class: bool = False, 
            
        ):
        super().__init__()

        self.control_extractor = control_extractor()
        self.latent_projector = latent_projector()

        self.pretrained_encoders = pretrained_encoders
        self.pretrained_gmm_params = pretrained_gmm_params

        self.control_dim = self.control_extractor.control_dim
        self.cdim = cdim

        if self.cdim > 0:
            assert len(self.pretrained_encoders) > 0

        self.all_attributes = attributes
        self.n_controls = len(self.all_attributes)

        self.n_classes_per_factor = n_classes_per_factor
        self.quantized = quantized
        self.bins_values = [torch.tensor(v) for v in bins_values]
        
        self.class_values = class_values

        self.register_buffer("cdim_mus", torch.zeros(self.n_classes_per_factor[0]))
        self.register_buffer("cdim_sigmas", torch.ones(self.n_classes_per_factor[0]))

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

        self.same_class = same_class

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
        if len(attr.shape) == 1:
            attr = attr.unsqueeze(1)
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

    def infer_control(self, z):
        with torch.no_grad():
            c, _ = self.control_extractor(z)

            if self.cdim > 0:
                ck_prior = torch.zeros_like(c[:,:self.cdim]).to(self.device)
                
                for i, enc in enumerate(self.pretrained_encoders):
                    enc.eval()
                    enc.to(self.device)
                    ck_prior[:,i] = enc(z)[0][:,i].detach()

                c_all = torch.cat([ck_prior, c[:,self.cdim:]], dim=1)
            
            else:
                c_all = c

        return c_all
    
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
    def compute_kl_per_dim(mu, logvar):
        # shape (B, D, T)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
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
    
    def pad_by_random_sampling(self, indices, max_len):
        indices_filled = torch.empty(len(indices), max_len, dtype=indices[0].dtype, device=self.device)

        for i, li in enumerate(indices):
            len_i = li.numel()
            indices_filled[i, :len_i] = li

            if len_i < max_len:
                # sample with replacement from existing values
                idx = torch.randint(len_i, (max_len - len_i,), device=self.device)
                indices_filled[i, len_i:] = li[idx]

        return indices_filled
    
    def partition_reference_embeddings(self, c, a, lut, classes):
        n_classes = classes.size(0)
        
        a = a.flatten()
        # map each sample to its class index
        class_indices = lut[a]
        valid_samples = class_indices >= 0
        a = a[valid_samples]
        c = c[valid_samples]
        class_indices = class_indices[valid_samples]

        # sort by class
        sort_idx = torch.argsort(class_indices)
        c_sorted = c[sort_idx]
        class_indices_sorted = class_indices[sort_idx]
        a_sorted = a[sort_idx]

        # find class boundaries
        counts = torch.bincount(class_indices_sorted, minlength=n_classes)
        max_len = counts.max().item()
        max_per_class = (max_len // 2) + max_len % 2
        cum_counts = torch.cumsum(counts, 0)
        starts = torch.cat([torch.tensor([0], device=c.device), cum_counts[:-1]])

        # partition each classes
        counts_part = counts // 2 + counts % 2
        end_query = starts + counts_part
        idx_query = [torch.arange(si, ei, device=self.device) for si, ei in zip(starts.tolist(), end_query.tolist())]
        idx_query_balanced = self.pad_by_random_sampling(idx_query, max_per_class)
        a_query = a_sorted[idx_query_balanced]
        c_query = c_sorted[idx_query_balanced]

        idx_pos = [torch.arange(si, ei, device=self.device) for si, ei in zip(end_query.tolist(), cum_counts.tolist())]
        idx_pos_balanced = self.pad_by_random_sampling(idx_pos, max_per_class)
        a_pos = a_sorted[idx_pos_balanced]
        c_pos = c_sorted[idx_pos_balanced]

        return c_query, a_query, c_pos, a_pos
    
    def shuffle_cross_class(self, a):
        batch_size = a.size(0)

        # mask[i, j] = True if j can be assigned to i
        mask = a.unsqueeze(1) != a.unsqueeze(0)  # (B, B)

        # random scores
        rand = torch.rand(batch_size, batch_size, device=self.device)

        # invalidate same-class entries
        rand = rand.masked_fill(~mask, -1e9)

        # pick one valid index per row
        idx = rand.argmax(dim=1)  # (B,)

        return idx
    
    def compute_variation_sets(self, c, a, cdim=0):
        # batch_size = c.shape[0]
        control_dim = c.shape[1]

        # process available classes in the current batch
        batch_classes, counts = a.unique(return_counts=True)
        batch_classes = batch_classes[counts > 1]
        counts = counts[counts > 1]
        n_classes = batch_classes.size(0)

        # create fast class-to-index mapping (GPU LUT)
        max_class = a.max().item()
        lut = torch.full((max_class + 1,), -1, device=a.device, dtype=torch.long)
        lut[batch_classes] = torch.arange(n_classes, device=a.device)

        # partition into 2 complementary sets to sample reference embeddings
        c_query, a_query, c_pos, a_pos = self.partition_reference_embeddings(c, a, lut, batch_classes) # (C, M, D)

        # sample query and positive reference  
        c_ref_query = c_query.reshape(-1, control_dim)
        a_ref_query = a_query.flatten()
        c_ref_pos = c_pos.reshape(-1, control_dim)

        # compute variation sets 
        idx_other_classes = self.shuffle_cross_class(a_ref_query) # (B,)

        # UPDATE!!
        if self.same_class:
            idx_pos_other_classes = idx_other_classes
        else:
            a_ref_pos = a_pos.flatten()
            idx_pos_other_classes = self.shuffle_cross_class(a_ref_pos) # (B, )

        cq_ref_neg = c_ref_query[idx_other_classes] # (B, D)
        cp_ref_neg = c_ref_pos[idx_pos_other_classes] # (B, D)

        v_ref_query = self.compute_control_embedding_distance(c_ref_query, cp_ref_neg) # (B, D)
        v_ref_pos = self.compute_control_embedding_distance(c_ref_pos, cq_ref_neg)

        c_ref_neg_query = cq_ref_neg.clone()
        c_ref_neg_query[:,cdim] = c_ref_pos[:,cdim]

        c_ref_neg_pos = cp_ref_neg.clone()
        c_ref_neg_pos[:,cdim] = c_ref_query[:,cdim]

        c_ref_neg = torch.cat([c_ref_neg_query, c_ref_neg_pos], dim=0)
        c_ref_query_pos = torch.cat([c_ref_query, c_ref_pos], dim=0)
        v_ref_neg = self.compute_control_embedding_distance(c_ref_query_pos, c_ref_neg) # (2*B, D)

        return v_ref_query, v_ref_pos, v_ref_neg
    
    
    def select_random_indices(self, n_samples, n_available):
        if n_samples <= n_available:
            indices = torch.randperm(n_available)[:n_samples]
        else:
            indices = torch.cat([torch.arange(n_available), torch.randint(0, n_available, size=[n_samples - n_available])])
        return indices.to(self.device)
    
    def compute_contrastive_loss(self, query_set, positive_set, negative_set):
        l_pos = torch.sum(query_set * positive_set, dim=1, keepdim=True)
        l_neg = torch.matmul(query_set, negative_set.T.detach())

        logits = torch.cat([l_pos, l_neg], dim=1)

        logits /= self.temperature

        # Log average cosine similarities
        self.log("cosine_similarity/pos", l_pos.mean(), prog_bar=True, on_step=True)
        self.log("cosine_similarity/neg", l_neg.mean(), prog_bar=True, on_step=True)
        self.log("cosine_similarity/pos_min", l_pos.min())
        self.log("cosine_similarity/neg_max", l_neg.max())
        # # Optional: log histograms to inspect distributions
        # self.logger.experiment.add_histogram("cosine_similarity/pos_dist", l_pos, self.global_step)
        # self.logger.experiment.add_histogram("cosine_similarity/neg_dist", l_neg.view(-1), self.global_step)

        # Labels: positive key is at index 0
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=self.device)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        
        # compute accuracy 
        predicted_class = torch.argmax(logits, dim=-1)
        accuracy = (predicted_class == labels).float().mean()

        return loss, accuracy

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
        
        z, y = batch
        z = z.to(self.device)

        if self.use_contrast:
            a = self.process_attributes(y)
        
        # init
        loss = None

        loss_rec_z = None
        beta_kl_c = None
        beta_kl_k = None
        kl_controls = None

        loss_contrastive = None

        # 1 - COMPUTE ELBO Latent VAE (cf. TwoStageVAE)
        # encode control
        mu_c, logvar_c = self.control_extractor(z)
        c = self.reparametrize(mu_c, logvar_c)

        if self.cdim > 0:
            with torch.no_grad():
                ck_prior = torch.zeros_like(c[:,:self.cdim]).to(self.device)
                
                for i, enc in enumerate(self.pretrained_encoders):
                    enc.eval()
                    enc.to(self.device)
                    ck_prior[:,i] = enc(z)[0][:,i].detach()

            c_all = torch.cat([ck_prior, c[:,self.cdim:]], dim=1)
        else:
            c_all = c

        # decode control
        z_hat = self.latent_projector(c_all)
        loss_rec_z = self.compute_reconstruction_loss(z, z_hat, method='mse')

        # compute KL 
        kl_per_dim = self.compute_kl_per_dim(mu_c, logvar_c)
        beta_kl_k, _ = self.get_beta(self.beta_kl_k, self.global_step, self.warmup_kl_k)
        beta_kl_c, _ = self.get_beta(self.beta_kl_c, self.global_step, self.warmup_kl_c)
        beta = torch.ones(self.control_dim, device=mu_c.device)
        beta[self.cdim:self.cdim+1] = beta_kl_k
        beta[self.cdim+1:] = beta_kl_c
        beta = beta.view(1,-1)
        kl_controls = (beta * kl_per_dim).sum(dim=1).mean()


        # 2 - COMPUTE CONTRASTIVE LOSS BETWEEN GENERATED POSITIVES / NEGATIVES AND GENERATED QUERY        
        if self.use_contrast and self.warmed_up_contrast:
            
            # remove control dims already optimized from previous modeling steps S_{<k}
            c = c[:,self.cdim:]
            # build groups from batch examples and compute variation sets
            q_set, pos_set, neg_set = self.compute_variation_sets(c, a, cdim=0)

            self.log(f"number of samples in positive variation space for c{self.cdim}", pos_set.shape[0])
            self.log(f"number of samples in negative variation space for c{self.cdim}", neg_set.shape[0])

            # project variation sets on hypersphere before computing contrastive loss
            q = torch.nn.functional.normalize(q_set, dim=1)
            pos = torch.nn.functional.normalize(pos_set, dim=1)
            neg = torch.nn.functional.normalize(neg_set, dim=1)

            loss_contrastive, accuracy = self.compute_contrastive_loss(q, pos, neg)
            

        # FULL LOSS
        loss = 0.

        loss += loss_rec_z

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
            self.log("kl", kl_controls)
            
        if beta_kl_c is not None:
            self.log("beta kl c", beta_kl_c)

        if beta_kl_k is not None:
            self.log("beta kl k", beta_kl_k)

        if loss_contrastive is not None:
            self.log("loss contrastive", loss_contrastive)  
            self.log(f"loss contrastive accuracy", accuracy)              


    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        if self.trainer is not None:
            
            z, y = batch
            z = z.to(self.device)

            a = self.process_attributes(y)

            # Evaluate reconstruction error
            c, _ = self.control_extractor(z)

            ck_prior = torch.zeros_like(c[:,:self.cdim]).to(self.device)
            for i, enc in enumerate(self.pretrained_encoders):
                enc.eval()
                enc.to(self.device)
                ck_prior[:,i] = enc(z)[0][:,i].detach()

            c_all = torch.cat([ck_prior, c[:,self.cdim:]], dim=1)

            z_hat = self.latent_projector(c_all)
            loss_rec_z = self.compute_reconstruction_loss(z, z_hat, method='mse')
            self.log('validation', loss_rec_z)

            # compute reconstruction from ck+noise
            # to assess control latents informativness
            n_controls = self.cdim + 1
            eps = torch.randn((c_all.shape[0], self.control_dim - n_controls)).to(self.device)
            c_noise = torch.cat([c_all[:, :n_controls], eps], dim=1)
            z_noise_hat = self.latent_projector(c_noise)
            loss_rec_z_cnoise = self.compute_reconstruction_loss(z_hat, z_noise_hat, method='mse')
            self.log('val loss reconstruction z from ck + noise', loss_rec_z_cnoise)
            
            if self.n_examples > 0:
                for k in range(n_controls):
                    ex_ck = self.validation_step_outputs.get(f"c{k}", [])
                    n_ex_ck = 0
                    if len(ex_ck) > 0:
                        for n in ex_ck:
                            n_ex_ck += n.shape[0]

                    if len(ex_ck) == 0 or n_ex_ck < self.n_examples:
                        n_ex = self.n_examples - n_ex_ck
                        
                        self.validation_step_outputs[f"c{k}"] = self.validation_step_outputs.get(f"c{k}", []) + [c_all[:n_ex, k].squeeze()]
                        self.validation_step_outputs[f"a{k}"] = self.validation_step_outputs.get(f"a{k}", []) + [a[:n_ex, 0].squeeze()]

    def on_validation_epoch_end(self):
        n_controls = self.cdim + 1

        n_ex = len(self.validation_step_outputs.get("c0", []))
        if n_ex > 0:
            for k in range(n_controls):
                ck = torch.cat(self.validation_step_outputs.get(f"c{k}"))
                ak = torch.cat(self.validation_step_outputs.get(f"a{k}"))
                f = plot_class_distribution_per_control_dim(ck, ak, self.n_classes_per_factor[0], cdim=k, figsize=(8, 3))
                self.logger.experiment.add_figure(f"control distributions c_{k} - {self.all_attributes[0]}", f, self.global_step)
        
                if k == self.cdim:
                    n_classes = self.n_classes_per_factor[0]
                    mus = torch.zeros(n_classes)
                    sigmas = torch.ones(n_classes)
                    for n in range(n_classes):
                        ck_n = ck[ak==n]
                        if ck_n.numel() > 1:
                            mus[n] = ck_n.mean()
                            sigmas[n] = ck_n.std(unbiased=True)  # Unbiased estimator (divides by N-1)
                    self.cdim_mus.copy_(mus)
                    self.cdim_sigmas.copy_(sigmas)
        
        self.validation_step_outputs = {}
