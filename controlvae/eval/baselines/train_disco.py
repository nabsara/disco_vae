import gin
import os
import click
import pickle
import torch
import pytorch_lightning as pl
from pathlib import Path

from controlvae.datasets.image_dataset import load_image_data
from controlvae.eval.baselines.disco import DisCo
from controlvae.models.vaes.beta_vae import ConvDecoder, ConvDecoder3DShapes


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
@click.option('-c', '--config', default="disco_dsprites", help='Name of the gin configuration file to use')
@click.option('--vae_ckpt', default="", help='path to pretrained vae checkpoint')
@click.option('-s', '--save_path', default="", help='path to save models checkpoints')
@click.option('--max_steps', default=300_000, help='Maximum number of training steps')
@click.option('--val_every', default=10_000, help='Checkpoint model every n steps')
@click.option('--gpu', default=-1, help='GPU to use')
@click.option('--ckpt', default=None, help='Path to previous checkpoint of the run')
@click.option('--build_cache', is_flag=True, help='wether to load dataset in cache memory for training')
@click.option('--ckpt_steps', default=1000, help='save checkpoints every n steps')
def main(
        db_path, 
        name, 
        config, 
        vae_ckpt,
        save_path, 
        max_steps, 
        val_every,     
        gpu, 
        ckpt, 
        build_cache, 
        ckpt_steps,
    ):
    
    # load config
    config_file = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "configs/disco", f"{config}.gin")
    print('loading config file : ', config_file)
    gin.parse_config_files_and_bindings([config_file], []) 

    # load data
    with gin.unlock_config():
        gin.bind_parameter("image_dataset.load_image_data.data_path", db_path)
        gin.bind_parameter("image_dataset.load_image_data.cache", build_cache)
    train, val = load_image_data()

    os.makedirs(os.path.join(save_path, name), exist_ok=True)

    # instantiate model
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
    model = DisCo(generator=decoder)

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
    main()
