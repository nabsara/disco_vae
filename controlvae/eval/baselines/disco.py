import gin
import torch
import torch.nn as nn
import pytorch_lightning as pl
import random


# dSprites dataset :
@gin.configurable
class DisCoConvEncoderDSprites(nn.Module):
    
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

        self.fc = nn.Linear(256, self.latent_dim)

    def forward(self, x):
        batch_size = x.shape[0]

        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = torch.relu(self.conv4(x))

        x = x.contiguous().view((batch_size, -1))
        x = torch.relu(self.lin1(x))
        x = torch.relu(self.lin2(x))
        z = self.fc(x)
        return z


# 3DShapes dataset
@gin.configurable
class DisCoConvEncoder3DShapes(nn.Module):
    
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

        self.fc = nn.Linear(256, self.latent_dim)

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

        z = self.fc(x)
        return z
    

@gin.configurable
class DisCo(pl.LightningModule):

    def __init__(
            self, 
            generator, 
            navigator, 
            encoder,
            control_dim : int = 5,
            latent_dim : int = 10,
            lr : float = 1e-4,
        ):
        super().__init__()

        self.generator = generator
        self.generator.eval()

        self.navigator = navigator()
        self.encoder = encoder()
        
        # the D candidate directions modeled by the navigator, 
        # refered to as 'used_dim' in official code because the
        # number of controls is unknown
        self.control_dim = control_dim  
        self.latent_dim = latent_dim 

        self.N = 32  # number of positives
        self.K = 64  # number of negatives

        self.cross_entropy = nn.BCEWithLogitsLoss()

        self.shift_scale = 6.
        self.min_shift = 0.5
        self.thresh = 0.95

        self.lr = lr
        self.automatic_optimization = False

    def configure_optimizers(self):
        params = list(self.navigator.parameters())
        params += list(self.encoder.parameters())

        opt = torch.optim.Adam(params, self.lr, (.9, .999))

        return opt
    
    @staticmethod
    def entropy(p):
        p = nn.functional.softmax(p)
        return -torch.mean(torch.sum(p * torch.log(p+1e-5), 1))
    
    @staticmethod
    def entropy_paper(query, k_pos):
        batch_size, n_pos = query.shape[0], k_pos.shape[0]
        c = (torch.sum(query, dim=0) + torch.sum(k_pos, dim=0)) / (batch_size + n_pos)
        p = nn.functional.softmax(c, dim=0)
        return - torch.mean(torch.sum(p * torch.log(p+1e-5), 0))

    def make_specific_shift(self, target_indices, n_samples):
        target_indices = target_indices.repeat(n_samples)
        shifts =  torch.randn(target_indices.shape, device=self.device)

        shifts = self.shift_scale * shifts
        shifts[(shifts < self.min_shift) & (shifts > 0)] = self.min_shift
        shifts[(shifts > -self.min_shift) & (shifts < 0)] = -self.min_shift
        
        z_shift = torch.zeros([n_samples] + [self.latent_dim], device=self.device)
        for i, (index, val) in enumerate(zip(target_indices, shifts)):
            z_shift[i][index] += val
        
        return z_shift
    
    def make_negative_shift(self, target_indice, n_samples):
        
        r = [*range(0, target_indice), *range(target_indice+1, self.control_dim)]
        negative_indices = torch.randint(0, self.control_dim, [n_samples], device=self.device)
        
        shifts =  torch.randn(negative_indices.shape, device=self.device)

        shifts = self.shift_scale * shifts
        shifts[(shifts < self.min_shift) & (shifts > 0)] = self.min_shift
        shifts[(shifts > -self.min_shift) & (shifts < 0)] = -self.min_shift
        
        z_shift = torch.zeros([n_samples] + [self.latent_dim], device=self.device)
        for i, (index, val) in enumerate(zip(negative_indices, shifts)):
            if index == target_indice:
                index = random.choice(r)
            z_shift[i][index] += val
        
        return z_shift
    
    def training_step(self, batch, batch_idx):
        opt = self.optimizers()

        z, _ = batch
        z = z.to(self.device)

        batch_size = z.shape[0]

        self.generator.eval()
        self.generator.zero_grad()
        self.navigator.train()
        self.encoder.train()

        target_indice = torch.randint(0, self.control_dim, [1], device='cuda') # the selected direction to be positive

        imgs = self.generator(z)

        shifts_1 = self.make_specific_shift(target_indice, batch_size)
        shifts_1 = self.navigator(shifts_1)
        imgs_shifted_1 = self.generator(z + shifts_1)

        z_positive = torch.randn(self.N, self.latent_dim).to(self.device)
        imgs_positive = self.generator(z_positive)

        shifts_2 = self.make_specific_shift(target_indice, self.N)
        shifts_2 = self.navigator(shifts_2)
        imgs_shifted_2 = self.generator(z_positive + shifts_2)

        # NB: if generated images are normalized between -1 and 1 
        # because the encoder expects images between 0 and 1:
        # imgs_feature = self.encoder((imgs+1) / 2).view(batch_size, -1)
        # imgs_feature_positive = self.encoder((imgs_positive+1) / 2).view(self.N, -1)
        # imgs_shifted_feature_1 = self.encoder((imgs_shifted_1+1) / 2).view(batch_size, -1)
        # imgs_shifted_feature_2 = self.encoder((imgs_shifted_2+1) / 2).view(self.N, -1)
        
        imgs_feature = self.encoder(imgs).view(batch_size, -1)
        imgs_feature_positive = self.encoder(imgs_positive).view(self.N, -1)
        imgs_shifted_feature_1 = self.encoder(imgs_shifted_1).view(batch_size, -1)
        imgs_shifted_feature_2 = self.encoder(imgs_shifted_2).view(self.N, -1)

        q = torch.abs(imgs_shifted_feature_1 - imgs_feature)
        k = torch.abs(imgs_shifted_feature_2 - imgs_feature_positive)

        q = nn.functional.normalize(q, dim=1)
        k = nn.functional.normalize(k, dim=1)

        # then generate queue
        z_negative = torch.randn(self.K, self.latent_dim).to(self.device)
        imgs_negative = self.generator(z_negative)
        # imgs_feature_negative = self.encoder((imgs_negative+1) / 2).view(self.K, -1)
        imgs_feature_negative = self.encoder(imgs_negative).view(self.K, -1)

        shift_negative = self.make_negative_shift(target_indice, self.K)
        shift_negative = self.navigator(shift_negative)
        imgs_shifted_negative = self.generator(z_negative + shift_negative)
        imgs_shifted_feature_negative = self.encoder(imgs_shifted_negative).view(self.K, -1)

        queue = torch.abs(imgs_shifted_feature_negative - imgs_feature_negative).permute(1,0)
        queue = nn.functional.normalize(queue, dim=0)

        l_pos = torch.einsum('nc,ck->nk', [q, k.permute(1,0)])
        l_neg = torch.einsum('nc,ck->nk', [q, queue.detach()])

        logits = torch.cat([l_pos, l_neg], dim=1)

        # apply hard nagative flipping
        labels =torch.zeros_like(logits).to(self.device)
        labels[logits > self.thresh] = logits[logits > self.thresh].detach() 
        labels[:,range(self.N)] = 1

        logits_loss = self.cross_entropy(logits, labels.float())

        # entropy loss
        entropy_loss = self.entropy(q)
        # entropy_paper_loss = self.entropy_paper(q, k)

        # total loss
        loss = logits_loss +  entropy_loss

        # OPTIMIZATION
        opt.zero_grad()
        loss.backward()
        opt.step()

        # LOG
        self.log("loss", loss)
        self.log("logits_loss", logits_loss)
        self.log("entropy_loss", entropy_loss)
        # self.log("entropy_paper_loss", entropy_paper_loss)

    def validation_step(self, batch, batch_idx):
        if self.trainer is not None:
            z, _ = batch
            z = z.to(self.device)
            batch_size = z.shape[0]

            x_gen = self.generator(z)
            # w = self.encoder((x_gen+1) / 2).view(batch_size, -1)
            w = self.encoder(x_gen).view(batch_size, -1)

            acc = torch.zeros(self.control_dim)

            for c in range(self.control_dim):
                target_indice = torch.tensor([c]).to(self.device)
                eps = self.make_specific_shift(target_indice, batch_size)
                z_shifts = self.navigator(eps)
                z_shifted = z + z_shifts
                x_shifts = self.generator(z_shifted)
                # w_shifts = self.encoder((x_shifts+1) / 2).view(batch_size, -1)
                w_shifts = self.encoder(x_shifts).view(batch_size, -1)
                v_c = torch.abs(w_shifts - w)
                predicted_class = torch.argmax(torch.nn.functional.softmax(v_c, dim=-1), dim=-1)
                acc[c] = (predicted_class == c).float().mean()
                        
            self.log("validation", acc.mean())  # total accuracy of p(c|v) 
