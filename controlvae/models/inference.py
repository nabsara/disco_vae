import torch

from controlvae.models.networks import LatentEncoder, LatentDecoder


class DisCoVAE:

    def __init__(
            self, 
            ckpt_paths,
            latent_dim, 
            depth,
            hidden_dim,
            device="cpu",
    ):
        self.device = device
        self.encoders = []
        self.gmm_params = []

        self.n_controls = len(ckpt_paths)

        for ckpt_path in ckpt_paths:
            encoder = LatentEncoder(
                latent_dim=latent_dim,
                control_dim=latent_dim,
                depth=depth,
                hidden_dim=hidden_dim,
            )

            ckpt = torch.load(ckpt_path, map_location="cpu")

            # extract encoder weights
            filtered_state_dict = {
                k.split("control_extractor.")[-1]: v
                for k, v in ckpt["state_dict"].items()
                if k.startswith("control_extractor")
            }

            encoder.load_state_dict(filtered_state_dict, strict=True)
            encoder.eval()

            self.encoders.append(encoder.to(device))

            # store GMM params
            mus = ckpt["state_dict"]["cdim_mus"]
            sigmas = ckpt["state_dict"]["cdim_sigmas"]

            self.gmm_params.append((mus, sigmas))

        self.decoder = LatentDecoder(
            latent_dim=latent_dim,
            control_dim=latent_dim,
            depth=depth,
            hidden_dim=hidden_dim,
        )

        # extract decoder weights
        filtered_state_dict = {
            k.split("latent_projector.")[-1]: v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("latent_projector")
        }
        self.decoder.load_state_dict(filtered_state_dict, strict=True)
        self.decoder.eval().to(device)
    
    def get_gmm_mus_cvae(self):
        all_mus = [t[0] for t in self.gmm_params]
        n_max = torch.tensor([t.shape[0] for t in all_mus]).max()
        gmm_mus = torch.zeros((len(all_mus), n_max))
        for k in range(len(all_mus)):
            gmm_mus[k, :all_mus[k].shape[0]] = all_mus[k]
        return gmm_mus

    @torch.no_grad()
    def infer_control(self, z):
        z = z.to(self.device)
        c, _ = self.encoders[-1](z)

        if self.n_controls > 1:
            ck_prior = torch.zeros_like(c[:,:self.n_controls]).to(self.device)
            
            for i, enc in enumerate(self.encoders[:-1]):
                ck_prior[:,i] = enc(z)[0][:,i]

            c_all = torch.cat([ck_prior, c[:,self.n_controls:]], dim=1)
        
        else:
            c_all = c

        return c_all    
    
    @torch.no_grad()
    def decode_control(self, c):
        c = c.to(self.device)
        z = self.decoder(c)
        return z
