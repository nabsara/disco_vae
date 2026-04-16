import gin
import os
import torch
from typing import Union

from controlvae.models.vaes.beta_vae import BetaVAE, ConvDecoder, ConvDecoder3DShapes

from controlvae.models.model2 import ControlVAE2
from controlvae.models.model_multi import ControlVAEMulti
from controlvae.models.networks import LatentEncoder

from diffae.experiment import LitModel
from diffae.templates import ffhq256_autoenc

from controlvae.eval.baselines.plugen import PluGeN
from controlvae.eval.baselines.disco import DisCo
from controlvae.eval.baselines.twostagevae import TwoStageVAE


@gin.configurable
def load_pretrained_betavae(ckpt_path : str, config_path : str, device : Union[str, torch.device] ='cpu'):
    gin.parse_config_file(config_path)
    checkpoint = torch.load(ckpt_path, map_location=device)
    pretrained = BetaVAE()
    pretrained.load_state_dict(checkpoint["state_dict"])
    pretrained.eval()
    return pretrained


def load_cvae(ckpt_path : str, config_path : str, multi : bool = False, device : Union[str, torch.device] = 'cpu', cvae_ckpt = [], version = 'v2'):
    gin.parse_config_file(config_path)
    checkpoint = torch.load(ckpt_path, map_location=device)
    if multi:
        pretrained = ControlVAEMulti()
    else:
        encoders = []
        gmm_params = []
        # load pretrained encoders
        if len(cvae_ckpt) > 0:
            latent_dim = gin.query_parameter('%LATENT_DIM')
            depth = gin.query_parameter('%DEPTH')
            hidden_dim = gin.query_parameter('%HIDDEN_DIM')

            for k in range(len(cvae_ckpt)):
                encoder_k = LatentEncoder(
                    latent_dim=latent_dim,
                    control_dim=latent_dim,
                    depth=depth,
                    hidden_dim=hidden_dim
                )
                cvae_ckpt_k = torch.load(cvae_ckpt[k], map_location="cpu")
                filtered_state_dict = {k.split('control_extractor.')[-1]: v for k, v in cvae_ckpt_k["state_dict"].items() if k.startswith("control_extractor")}
                encoder_k.load_state_dict(filtered_state_dict, strict=True)
                encoder_k.eval()
                encoders.append(encoder_k)

                gmm_params.append((cvae_ckpt_k["state_dict"]["cdim_mus"], cvae_ckpt_k["state_dict"]["cdim_sigmas"]))
        # instantiate model
        if version == 'v1':
            print(gin.config_str())
            raise NotImplementedError(f'[DEPRECATED] - version {version} has been removed, please use v2.')
            # pretrained = ControlVAE(pretrained_encoders=encoders, pretrained_gmm_params=gmm_params)   
        elif version == 'v2':
            pretrained = ControlVAE2(pretrained_encoders=encoders, pretrained_gmm_params=gmm_params)
        else:
            raise NotImplementedError(f'No model for version {version}')
        # pretrained = ControlVAE()
    pretrained.load_state_dict(checkpoint["state_dict"])
    pretrained.eval()
    return pretrained


def load_pretrained_diffae(ckpt_path, device = 'cuda'):
    from torch.serialization import safe_globals
    import pytorch_lightning.callbacks.model_checkpoint

    model_config = ffhq256_autoenc()
    model = LitModel(model_config)
    with safe_globals([pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint]):
        state = torch.load(os.path.join(ckpt_path, f'checkpoints/{model_config.name}/last.ckpt'), map_location='cpu')
    model.load_state_dict(state['state_dict'], strict=False)
    model.ema_model.eval()
    model.ema_model.to(device)
    return model


def load_baselines(ckpt_path : str, config_path : str, name : str = 'plugen', device : Union[str, torch.device] ='cpu', vae_ckpt = None):
    gin.parse_config_file(config_path)
    checkpoint = torch.load(ckpt_path, map_location=device)
    if name == 'plugen':
        pretrained = PluGeN()
    elif name == 'disco':
        dataset_name = gin.query_parameter('%DATASET_NAME')
        latent_dim = gin.query_parameter('%LATENT_DIM')
        if dataset_name == 'dsprites':
            decoder = ConvDecoder(in_chan=1, latent_dim=latent_dim)
        elif dataset_name == 'shapes3d':
            decoder = ConvDecoder3DShapes(in_chan=3, latent_dim=latent_dim)
        vae_checkpoint = torch.load(vae_ckpt, map_location="cpu")
        filtered_state_dict = {k.split('decoder.')[-1]: v for k, v in vae_checkpoint["state_dict"].items() if k.startswith("decoder")}
        decoder.load_state_dict(filtered_state_dict, strict=True)
        decoder.eval()
        pretrained = DisCo(generator=decoder)
    elif name == 'twostagevae':
        pretrained = TwoStageVAE()
    else:
        raise NotImplementedError(f'No method implemented for {name}')
    pretrained.load_state_dict(checkpoint["state_dict"])
    pretrained.eval()
    return pretrained
