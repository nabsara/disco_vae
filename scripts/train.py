import gin
import os
import click
import pickle
import torch
import pytorch_lightning as pl
from pathlib import Path


from controlvae.datasets.image_dataset import load_image_data
from controlvae.datasets.grouped_factors_datasetv2 import load_groups_datav2

from controlvae.models.networks import LatentEncoder
from controlvae.models.model_multi import ControlVAEMulti
from controlvae.models.model2 import ControlVAE2


def search_for_run(run_path, mode="last"):
    if run_path is None: return None
    if ".ckpt" in run_path: return run_path
    ckpts = map(str, Path(run_path).rglob("*.ckpt"))
    ckpts = filter(lambda e: mode in os.path.basename(str(e)), ckpts)
    ckpts = sorted(ckpts)
    if len(ckpts): return ckpts[-1]
    else: return None


@click.command()
@click.option('-d', '--db_path', default="", help='dataset path')
@click.option('-n', '--name', default="", help='Name of the run')
@click.option('-c', '--config', default="cvae_dsprites", help='Name of the gin configuration file to use')
@click.option('-s', '--save_path', default="", help='path to save models checkpoints')
@click.option('--max_steps', default=300_000, help='Maximum number of training steps')
@click.option('--val_every', default=10_000, help='Checkpoint model every n steps')
@click.option('--gpu', default=-1, help='GPU to use')
@click.option('--ckpt', default=None, help='Path to previous checkpoint of the run')
@click.option('--build_cache', is_flag=True, help='wether to load dataset in cache memory for training')
@click.option('--ckpt_steps', default=10000, help='save checkpoints every n steps')
@click.option('-p', '--cvae_ckpt', multiple=True, default=[], help='path to control vae checkpoint that learned control variable c_{k-1}')
@click.option('--groups', is_flag=True, help='config cvae multi controls from grouped dataset')
@click.option('--balance', is_flag=True, help='to enforce balanced classes in data loader sampling')
@click.option('--version', default='v2')
def main(
        db_path, 
        name, 
        config, 
        save_path, 
        max_steps, 
        val_every,     
        gpu, 
        ckpt, 
        build_cache, 
        ckpt_steps,
        cvae_ckpt,
        groups,
        balance,
        version
    ):
    
    # load config
    config_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "controlvae/configs/controlvaes", f"{config}.gin")
    print('loading config file : ', config_file)
    gin.parse_config_files_and_bindings([config_file], []) 

    # load data
    if groups:
        with gin.unlock_config():
            gin.bind_parameter("grouped_factors_datasetv2.load_groups_datav2.data_path", db_path)
            gin.bind_parameter("grouped_factors_datasetv2.load_groups_datav2.cache", build_cache)
            gin.bind_parameter("grouped_factors_datasetv2.load_groups_datav2.balance_classes", balance)
        train, val = load_groups_datav2()
    else:
        with gin.unlock_config():
            gin.bind_parameter("image_dataset.load_image_data.data_path", db_path)
            gin.bind_parameter("image_dataset.load_image_data.cache", build_cache)
        train, val = load_image_data()

    os.makedirs(os.path.join(save_path, name), exist_ok=True)

    # instantiate model
    bins_values = []
    bins_filepath = os.path.join(db_path, "bins_values.pkl")
    if os.path.isfile(bins_filepath):
        with open(bins_filepath, "rb") as f:
            bins = pickle.load(f)
            attr = gin.query_parameter('%ATTRIBUTES')
            for a in attr:
                if a in bins.keys():
                    bins_values.append(torch.tensor(bins[a]).tolist())
                else:
                    bins_values.append([])
    
    if groups:
        with gin.unlock_config():
            gin.bind_parameter("model_multi.ControlVAEMulti.bins_values", bins_values)
        
        # instantiate model
        model = ControlVAEMulti()
    else:
        with gin.unlock_config():
            if version == 'v1':
                # gin.bind_parameter("model.ControlVAE.bins_values", bins_values)
                raise NotImplementedError(f'[DEPRECATED] - version {version} has been removed, please use v2.')
            elif version == 'v2':
                gin.bind_parameter("model2.ControlVAE2.bins_values", bins_values)
            else:
                raise NotImplementedError(f'no implementation for version {version}')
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
            # model = ControlVAE(pretrained_encoders=encoders, pretrained_gmm_params=gmm_params)
            raise NotImplementedError(f'[DEPRECATED] - version {version} has been removed, please use v2.')
        elif version == 'v2':
            model = ControlVAE2(pretrained_encoders=encoders, pretrained_gmm_params=gmm_params)
        else:
            raise NotImplementedError(f'No model for version {version}')
        # intialize weights with last pretrained encoder_{k-1}
        if len(cvae_ckpt) > 0:
            if model.cdim != len(cvae_ckpt):
                raise ValueError(f'The target control dim is cdim={model.cdim} but loaded previous encoders.')
            print(f'Loading pretrained weights for convtrolVAE from checkpoint={cvae_ckpt[-1]}...')
            cvae_ckpt_last = torch.load(cvae_ckpt[-1], map_location="cpu")
            # filtered_state_dict = {k: v for k, v in cvae_ckpt_last["state_dict"].items() if k.startswith("latent_projector")}
            filtered_state_dict = {
                k: v for k, v in cvae_ckpt_last["state_dict"].items() if k not in ["cdim_mus", "cdim_sigmas"]
            }
            # print(filtered_state_dict.keys())
            model.load_state_dict(filtered_state_dict, strict=False)

    # model checkpoints
    callbacks_ckpt = []
    if val is not None:
        validation_checkpoint = pl.callbacks.ModelCheckpoint(
            monitor="validation", filename="best")
        callbacks_ckpt.append(validation_checkpoint)
    last_checkpoint = pl.callbacks.ModelCheckpoint(filename="last")
    callbacks_ckpt.append(last_checkpoint)

    checkpoint_n_steps = pl.callbacks.ModelCheckpoint(
        filename="{step:07}",
        save_top_k=-1,                     
        every_n_train_steps=int(ckpt_steps),          
        save_weights_only=False           
    )
    callbacks_ckpt.append(checkpoint_n_steps)

    val_check = {}
    if val is not None:
        if len(train) >= val_every:
            val_check["val_check_interval"] = val_every
        else:
            nepoch = val_every // len(train)
            val_check["check_val_every_n_epoch"] = nepoch
    else:
        val_check["val_check_interval"] = val_every

    # select GPU
    accelerator =  "cuda" if torch.cuda.is_available() and gpu >= 0 else None
    if accelerator == "cuda":
        device = gpu
    print(f'device - selected gpu: {accelerator}:{device}')


    # instantiate trainer
    trainer = pl.Trainer(
        logger=pl.loggers.TensorBoardLogger(save_path, name=name),
        accelerator=accelerator,
        devices=device,
        callbacks=callbacks_ckpt,
        max_epochs=100000,
        max_steps=max_steps,
        profiler="simple",
        enable_progress_bar=True,
        **val_check,
    )

    run = search_for_run(ckpt)
    if run is not None:
        step = torch.load(run, map_location='cpu')["global_step"]
        print("Restarting from step : ", step)
        trainer.fit_loop.epoch_loop._batches_that_stepped = step

    with open(os.path.join(os.path.join(save_path, name), "config.gin"), "w") as config_out:
        config_out.write(gin.operative_config_str())

    # train model
    trainer.fit(model, train, val, ckpt_path=run)


if __name__ == "__main__":
    torch.set_float32_matmul_precision('medium')
    main()
