# DisCoVAE: Disentangling pretrained latent spaces with customized controls using contrastive learning

Paper link: [arXiv](TODO) . (*will be updated soon*)


## Abstract

Deep generative models have recently achieved high-quality results but still lack customizable control abilities. Existing methods mainly rely on using labels as additional inputs to directly condition the generation process. This also constrains the model to be retrained entirely and might ignore the high-level features already captured in the latent space. In this paper, we propose a new approach that allows one to reshape the latent space of pretrained generative models based on user-specified groups of samples. Our method relies on a variational autoencoder trained with an additional supervised contrastive learning regularization. This leads to a new control space,  which  disentangles  the  features  of  interest  based  on the underlying variations found inside the custom groups. We propose  an  iterative  approach  that  can  disentangle  a  single labeled  feature  at  a  time  from  the  remaining  latent  factors without  additional  supervision,  which  enables  to  build  the control  space  gradually.  We  show  that  our  method  outperforms  state-of-art  disentanglement  approaches  on  reference datasets,  while  also  enabling  high-quality  image  synthesis with fine-grained continuous controls on real-world datasets.


<p align="center">
  <img src="docs/assets/imgs/discovae_traversals.png" alt="Image 1" width="800"/>
</p>



# Install

Create a virtual environment with Python 3.12.9 and install the dependencies with:
```bash
(myenv)$ pip install -r requirements.txt
```

- To use GPU, install the torch version compatible with your cudnn version using:
```bash
$ pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```
(change the `index-url` if necessary)

# Datasets

- [DSprites](https://github.com/google-deepmind/dsprites-dataset)
- [3DShapes](https://github.com/google-deepmind/3d-shapes)
- FFHQ: subset annotated with StyleGAN2, dataset can be downloaded from  [https://github.com/RameenAbdal/StyleFlow?tab=readme-ov-file#training-new-model](https://github.com/RameenAbdal/StyleFlow?tab=readme-ov-file#training-new-model)

## Data processing

### DSprites 

```bash
python scripts/prepare_data_groups.py -i /pathtodata/ -o /pathtodata/processed --values 3,6,40,32,32 -s 40 -b 64 --vae_ckpt /pathto/checkpoints/last.ckpt --vae_config /pathto/config.gin --dataset_name dsprites --gpu 0
```

### 3DShapes

```bash
python scripts/prepare_data_groups.py -i /pathtodata/ -o /pathtodata/processed --values 10,10,10,8,4,15 -s 40 -b 64 --vae_ckpt /pathto/checkpoints/last.ckpt --vae_config /pathto/config.gin --dataset_name shapes3d --gpu 0
```

### FFHQ

*will be updated soon*


# Pretrained Generative models

## Pretrained VAE

- train simple VAE on dSprites dataset:
```bash
python scripts/train_vae.py -d /pathtodata/ -n vae_dsprites -c beta_vae_dsprites -s /pathto/exp/vaes/dsprites --gpu 6
```

## DiffAE

Official implementation with pretrained models: [https://github.com/konpatp/diffae](https://github.com/konpatp/diffae)


# Train DisCoVAE

*detailed examples will be updated soon*


```bash
python scripts/train.py --help
```

# Evaluation

```bash
python scripts/train_classifiers.py --help
```
```bash
python scripts/evaluate.py --help
```
```bash
python scripts/compute_fid.py --help
```
```bash
python scripts/evaluate_each_control_ffhq.py --help
```


# Inference - Attributes Editing

```bash
python scripts/generate_traversals_ffhq.py --help
```

