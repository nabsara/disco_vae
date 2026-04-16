import os
import gin
import click
import gin
import pathlib
import torch
import pytorch_lightning as pl

from controlvae.datasets.simple_dataset import load_dsprites_data, load_shapes3d_data
from controlvae.models.vaes.beta_vae import BetaVAE


def search_for_run(run_path, mode="last"):
    if run_path is None: return None
    if ".ckpt" in run_path: return run_path
    ckpts = map(str, pathlib.Path(run_path).rglob("*.ckpt"))
    ckpts = filter(lambda e: mode in os.path.basename(str(e)), ckpts)
    ckpts = sorted(ckpts)
    if len(ckpts): return ckpts[-1]
    else: return None


@click.command()
@click.option('-d', '--db_path', default="", help='dataset path')
@click.option('-n', '--name', default="", help='Name of the run')
@click.option('-c', '--config', default="v2", help='Name of the gin configuration file to use')
@click.option('-s', '--save_path', default="", help='path to save models checkpoints')
@click.option('--max_steps', default=300_000, help='Maximum number of training steps')
@click.option('--val_every', default=1000, help='Checkpoint model every n steps')
@click.option('--gpu', default=-1, help='GPU to use')
@click.option('--ckpt', default=None, help='Path to previous checkpoint of the run')
@click.option('--dataset', default='dsprites', help='dataset name')
def main(db_path, name, config, save_path, max_steps, val_every, gpu, ckpt, dataset):
    
    # load config
    config_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "controlvae/configs/vaes", f"{config}.gin")
    print('loading config file : ', config_file)
    gin.parse_config_files_and_bindings([config_file], []) 

    # load data
    if dataset == "dsprites":
        with gin.unlock_config():
            gin.bind_parameter("simple_dataset.load_dsprites_data.data_path", db_path)
        
        train, val = load_dsprites_data()
    
    elif dataset == "shapes3d":
        with gin.unlock_config():
            gin.bind_parameter("simple_dataset.load_shapes3d_data.data_path", db_path)

        train, val = load_shapes3d_data()

    os.makedirs(os.path.join(save_path, name), exist_ok=True)

    model = BetaVAE()

    # model checkpoints
    callbacks_ckpt = []
    if val is not None:
        validation_checkpoint = pl.callbacks.ModelCheckpoint(monitor="validation", filename="best")
        callbacks_ckpt.append(validation_checkpoint)
    last_checkpoint = pl.callbacks.ModelCheckpoint(filename="last")
    callbacks_ckpt.append(last_checkpoint)

    val_check = {}
    if val is not None:
        if len(train) >= val_every:
            val_check["val_check_interval"] = val_every
        else:
            nepoch = val_every // len(train)
            val_check["check_val_every_n_epoch"] = nepoch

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
