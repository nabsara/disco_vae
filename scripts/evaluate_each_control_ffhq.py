import os
import gin
import click
import json
import shutil
import torch
import numpy as np
from tqdm import tqdm
from torchvision.utils import save_image
from PIL import Image
import open_clip
import torchvision.transforms as T

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from controlvae.datasets.image_dataset import LatentImagesAttributesDataset, ATTR_STYLEFLOW, N_CLASSES_STYLEFLOW
from controlvae.helpers.models_loader import load_pretrained_betavae, load_cvae, load_pretrained_diffae
from controlvae.eval.classifiers import MultiHeadClassifier


INPUT_PATH = '.../data/stylegan2-ffhq'
DATA_PATH = '.../data/stylegan2-ffhq/processed'
DATASET_NAME = 'styleflow' 
ATTRIBUTES = ['gender', 'glasses', 'yaw', 'pitch', 'baldness', 'beard', 'age', 'smile'] 

VAE_CKPT = '.../diffae'
VAE_CONFIG = ''

CLASSIFIER_PATH = '.../pretrained/classifiers/ffhq/zclip_e20/classifier_styleflow_attr_all.pth'


BATCH_SIZE = 32 
N_WORKERS = 8
VAL_RATIO = 0.2 


# MULTI CONTROL MODEL
CVAE_ATTRIBUTES = ['gender', 'glasses', 'age', 'smile', 'yaw', 'baldness', 'pitch', 'beard']
CDIM = 7

MODEL_PATH = '.../exp/tmlr/ffhq/c7'
CKPT = os.path.join(MODEL_PATH, 'discovae_ffhq_c7_beard.ckpt')
CONFIG = os.path.join(MODEL_PATH, 'discovae_ffhq_c7_beard_config.gin')
CVAE_CKPTS = [
    '.../exp/c0/discovae_ffhq_c0_gender.ckpt',
    '.../exp/c1/discovae_ffhq_c1_glasses.ckpt',
    '.../exp/c2/discovae_ffhq_c2_age.ckpt',
    '.../exp/c3/discovae_ffhq_c3_smile.ckpt',
    '.../exp/c4/discovae_ffhq_c4_yaw.ckpt',
    '.../exp/c5/discovae_ffhq_c5_baldness.ckpt',
    '.../exp/c6/discovae_ffhq_c6_pitch.ckpt',
]


# 1 CONTROL MODEL
# CVAE_ATTRIBUTES = ['gender']
# CDIM = 0

# MODEL_PATH = '.../exp/tmlr/ffhq/c0'
# CKPT = os.path.join(MODEL_PATH, 'discovae_ffhq_c0_gender.ckpt')
# CONFIG = os.path.join(MODEL_PATH, 'discovae_ffhq_c0_gender_config.gin')
# CVAE_CKPTS = []


DEVICE = 'cuda'

SAVE_PATH = os.path.join(MODEL_PATH, 'evaluation')


def write_results(metric, result_dict, filepath):

    if os.path.exists(filepath):
        with open(filepath,'r') as f:
            new_dict = json.load(f)
    else:
        new_dict = {}

    new_dict[metric] = result_dict

    with open(filepath,'w') as f:
        json.dump(new_dict,f)


def load_test_data(data_path, attributes, dataset_name, batch_size, n_workers, val_ratio = 0.05):
    if dataset_name == 'styleflow':
        z_sto_key = True
    else:
        z_sto_key = False
    dataset = LatentImagesAttributesDataset(
        db_path=data_path,
        attributes=attributes,
        dataset_name=dataset_name,
        z_sto_key=z_sto_key
    )
    dataset_size = len(dataset)
    indices = list(range(dataset_size))

    _, test_ids = train_test_split(indices, test_size=int(val_ratio * dataset_size), random_state=42)
    
    test_dataset = torch.utils.data.Subset(dataset, test_ids)

    print("test dataset size : ", len(test_dataset))

    test_loader = DataLoader(test_dataset, batch_size, shuffle=False,num_workers=n_workers)

    print("test dataloader size : ", len(test_loader))
    return test_loader

def create_save_paths(save_path, name, suffix_list):
    paths = {
        suffix: os.path.join(save_path, f'{name}_{suffix}')
        for suffix in suffix_list
    }
    for p in paths.values():
        os.makedirs(p, exist_ok=True)
    return paths

def save_images(x, output_dir, prefix='img'):
    os.makedirs(output_dir, exist_ok=True)
    x = x.cpu().detach()
    # x = x.repeat(1, 3, 1, 1)  # Convert (1, H, W) → (3, H, W)
    for i in range(x.size(0)):
        save_image(x[i], os.path.join(output_dir, f'{prefix}_{i:05d}.png'), normalize=True)

def save_pil_image(x, img_name):
    img = x.squeeze().numpy()  # (H, W)
    img = Image.fromarray((img * 255).astype('uint8')).convert('RGB')
    img.save(f'img_{img_name}.png')


def compute_feat_extract_gmm_accuracy(c, y, cdim_mus, attributes, n_classes_per_factor, attributes_indices):
    all_accuracy = {}
    n_controls = len(cdim_mus)
    for k in range(n_controls):
        attr_name = attributes[k]
        # Expand c to shape (n_samples, 1) and mus to (1, n_classes)
        c_k = c[:,k].unsqueeze(1)  # (n_samples, 1)
        mus_k = cdim_mus[k,:n_classes_per_factor[attr_name]].unsqueeze(0)  # (1, n_classes)

        # Compute L2 distance between each sample and each class mean
        dists = torch.abs(c_k - mus_k)  # (n_samples, n_classes)

        # Get predicted class (closest mean)
        pred = torch.argmin(dists, dim=1)  # (n_samples,)

        # Accuracy
        acc = (pred == y[:,attributes_indices[attr_name]]).float().mean().item()
        all_accuracy[attr_name] = acc
    return all_accuracy


def random_swap_multi(n, num_samples):
    indices = np.arange(num_samples)
    swaps = [np.random.permutation(indices) for _ in range(n)] 
    return np.asarray(list(zip(*swaps)))


def swap_control_attributes(c, cdims, a, cvae_index_map): 
    c_swap = c.clone()
    swap_indices = torch.from_numpy(random_swap_multi(n=len(cdims), num_samples=c.shape[0])).to(c.device)
    c_target = []
    for i in range(len(cdims)):
        # a = attributes[cdims[i]]
        c_swap[:,cvae_index_map[a]] = c[swap_indices[:,i],cvae_index_map[a]]
        # c_swap[:,cdims[i]] = c[swap_indices[:,i],cdims[i]]

        c_target_i = c[swap_indices[:,i]]
        c_target.append(c_target_i)
    
    # c_target = torch.cat(c_target, dim=0)
    if len(c_target) > 1:
        c_target = torch.stack(c_target, dim=0)
    else:
        c_target = c_target[0]
        
    return c_swap, swap_indices, c_target


def eval_classif(x, y, attributes, classifier_model, criterion):
    outputs = classifier_model(x)
    y = y.long()
    loss = 0.
    correct_predictions = {a: 0. for a in attributes}
    if len(attributes) > 1:
        for i, a in enumerate(attributes):
            loss += criterion(outputs[a], y[:,i])

            _, predicted = torch.max(outputs[a], 1)
            correct_predictions[a] += (predicted == y[:,i]).sum().item() 
        loss /= len(attributes)
    else:
        y = y.squeeze()
        loss = criterion(outputs, y)

        _, predicted = torch.max(outputs, 1)
        correct_predictions[attributes[0]] = (predicted == y).sum().item()
    return loss, correct_predictions


def get_gmm_mus_plugen(n_classes):
    gmm_mus = torch.zeros((len(n_classes), max(n_classes)))
    for k in range(len(n_classes)):
        v = torch.arange(n_classes[k])
        v = v / (n_classes[k] - 1)
        v = 2 * v - 1
        gmm_mus[k,:n_classes[k]] = v
    return gmm_mus


def get_gmm_mus_cvae(cvae):
    all_mus = [t[0] for t in cvae.pretrained_gmm_params] + [cvae.cdim_mus]
    n_max = torch.tensor([t.shape[0] for t in all_mus]).max()
    gmm_mus = torch.zeros((len(all_mus), n_max))
    for k in range(len(all_mus)):
        gmm_mus[k, :all_mus[k].shape[0]] = all_mus[k]
    return gmm_mus


@click.command()
@click.option('-i', '--input_path', default=INPUT_PATH, help='path to ground truth data')
@click.option('-d', '--data_path', default=DATA_PATH, help='path to data')
@click.option('--dataset_name', default=DATASET_NAME, help='name of the reference disentanglement_lib dataset')
@click.option('-a', '--attributes', multiple=True, default=ATTRIBUTES, help='list of attributes to evaluate')
@click.option('-b', '--batch_size', default=BATCH_SIZE, help='batch size')
@click.option('--n_workers', default=N_WORKERS, help='nb of workers')
@click.option('--val_ratio', default=VAL_RATIO, help='val ratio used in cvae training')
@click.option('-s', '--save_path', default=SAVE_PATH, help='path to save dir')
@click.option('--vae_ckpt', default=VAE_CKPT, help='path to pretrained vae checkpoint')
@click.option('--vae_config', default=VAE_CONFIG, help='path to pretrained vae config')
@click.option('--ckpt_path', default=CKPT, help='path to controlvae checkpoint')
@click.option('--config_path', default=CONFIG, help='path to controlvae config')
@click.option('-p', '--cvae_ckpt', multiple=True, default=CVAE_CKPTS, help='path to control vae checkpoint that learned control variable c_{k-1}')
@click.option('--device', default=DEVICE, help='device to load models')
@click.option('--classifier_path', default=CLASSIFIER_PATH, help='path to pretrained CLAP classifier')
@click.option('--classify', is_flag=True, help="compute classification accuracy scores")
@click.option('--use_clip', is_flag=True, help='use clip embeddings')
@click.option('--use_diffae', is_flag=True, help='use pretrained diffae')
@click.option('--use_plugen', is_flag=True, help='use plugen')
@click.option('--cvae_attributes', multiple=True, default=CVAE_ATTRIBUTES, help='cvae attributes order')
@click.option('--version', default='v1')
@click.option('--cdim', default=CDIM, help='target control dim')
def eval(input_path, data_path, dataset_name, attributes, batch_size, n_workers, val_ratio, save_path, use_diffae, vae_ckpt, vae_config, ckpt_path, config_path, cvae_ckpt, use_plugen, device, classifier_path, classify, use_clip, cvae_attributes, version, cdim):
    torch.set_grad_enabled(False)
    attributes = list(attributes)
    cvae_attributes = list(cvae_attributes)
    if len(cvae_attributes) == 0:
        cvae_attributes = attributes
    print(cvae_attributes)
    cvae_index_map = {val: idx for idx, val in enumerate(cvae_attributes)}
    
    cvae_ckpt = list(cvae_ckpt)


    attr_eval = cvae_attributes[cdim]
    print('-----')
    print(f'evaluating attribute : {attr_eval}')
    print(f'target dim : {cdim}')
    print('-----')
    
    # create save paths directories
    print(save_path)
    os.makedirs(save_path, exist_ok=True)

    suffix = []
    if classify:
        backbone = False
        suffix =  ['edit_swap']
        
    paths = create_save_paths(
        save_path, 
        name=f'imgs_{attr_eval}_{cdim}', 
        suffix_list=['rec'] + suffix
    )

    if dataset_name == 'styleflow':
        in_chan = None
        n_classes_per_factor = N_CLASSES_STYLEFLOW
        attributes_indices = ATTR_STYLEFLOW
        dataset = None
        n_classes = list(N_CLASSES_STYLEFLOW.values())
        if not use_clip:
            backbone = True
    else:
        raise NotImplementedError(f'No implementation for dataset: {dataset_name}')
    random_state = np.random.RandomState(0)

    # load pretrained vae
    if use_diffae:
        gen_model = load_pretrained_diffae(vae_ckpt, device)
    else:
        gen_model = load_pretrained_betavae(vae_ckpt, vae_config)
        gin.clear_config()
    gen_model = gen_model.to(device)

    # load model
    model = load_cvae(ckpt_path, config_path, multi=False, device='cpu', cvae_ckpt=cvae_ckpt, version=version)
    infer_control = model.infer_control
    decode_control = model.latent_projector
    cdims_mus = get_gmm_mus_cvae(model)
    cdims_mus = cdims_mus.to(device)
    model_control_dims = model.control_dim
    model = model.to(device)

    # load data
    test_loader = load_test_data(data_path, attributes, dataset_name, batch_size, n_workers, val_ratio)
    
    # EVAL CONTROL
    metadata = {}

    loss_rec_z = 0.

    print(f"loading pretrained classifier : {classifier_path}")
    classifier_model = MultiHeadClassifier(in_chan, attributes, n_classes_per_factor, use_clip, backbone).to(device)
    classifier_model.load_state_dict(torch.load(classifier_path, weights_only=True))
    classifier_model.eval()

    if use_clip:
        # load CLIP model
        clip_model, _, preprocess_clip = open_clip.create_model_and_transforms(
            model_name='ViT-B-32',
            pretrained='laion2b_s34b_b79k',
            device=device
        )
        clip_model.eval()

        transform_clip = T.Compose([
            T.Resize(224),
            T.CenterCrop(224),
            T.Normalize(mean=[0.4815, 0.4578, 0.4082], std=[0.2686, 0.2613, 0.2758])
        ])

    criterion = torch.nn.CrossEntropyLoss()
    total_predictions = 0

    accuracy_gmm_feat_extract = {attr_name: 0. for attr_name in cvae_attributes} 

    total_loss_rec = 0.
    correct_pred_rec = {attr_name: 0. for attr_name in attributes}

    total_loss_edit = 0.
    correct_pred_edit = {attr_eval: {attr_name: 0. for attr_name in attributes}} 

    n = 0
    
    with torch.no_grad():
        for data in tqdm(test_loader):
            
            if dataset_name == 'styleflow':
                z, z_sto, y, m = data
                z_sto = z_sto.to(device)
            else:
                z, y = data
                z_sto = None

            z, y = z.to(device), y.to(device)

            # extract control
            c = infer_control(z)
            if isinstance(c, tuple):
                c = c[0]

            # eval reconstruction
            z_rec = decode_control(c)
            loss_rec_z_batch = torch.nn.functional.mse_loss(z_rec, z).mean().item()
            loss_rec_z += loss_rec_z_batch
            if use_diffae:
                x_rec = gen_model.render(z_sto, z_rec, T=250)
            else:
                x_rec = gen_model.decode(z_rec)

            # # FEAT EXTRACTION
            # GMM classification score
            acc_gmm_batch = compute_feat_extract_gmm_accuracy(c, y, cdims_mus, cvae_attributes, n_classes_per_factor, attributes_indices)
            for attr_name in cvae_attributes:
                accuracy_gmm_feat_extract[attr_name] += acc_gmm_batch[attr_name]

            # CLASSIFY
            if use_clip:
                x_rec_clip = torch.stack([transform_clip(img) for img in x_rec])
                z_rec_clip = clip_model.encode_image(x_rec_clip)
                z_rec_clip = z_rec_clip / z_rec_clip.norm(dim=-1, keepdim=True)  # normalize
                loss_rec, pred_rec = eval_classif(z_rec_clip, y, attributes, classifier_model, criterion)
            else:
                loss_rec, pred_rec = eval_classif(x_rec, y, attributes, classifier_model, criterion)
            total_loss_rec += loss_rec.item()
            for attr_name in attributes:
                correct_pred_rec[attr_name] += pred_rec[attr_name]

            
            cdims = [cdim]
            c_swap, swap_indices, _ = swap_control_attributes(c, cdims, attr_eval, cvae_index_map)
            z_swap = decode_control(c_swap)
            if use_diffae:
                x_swap = gen_model.render(z_sto, z_swap, T=250)
            else:
                x_swap = gen_model.decode(z_swap)

            y_swap = y.clone()
            y_swap[:,attributes_indices[attr_eval]] = y[swap_indices.squeeze()][:,attributes_indices[attr_eval]]


            if use_clip:
                x_swap_clip = torch.stack([transform_clip(img) for img in x_swap])
                z_swap_clip = clip_model.encode_image(x_swap_clip)
                z_swap_clip = z_swap_clip / z_swap_clip.norm(dim=-1, keepdim=True)  # normalize
                loss_edit, pred_edit = eval_classif(z_swap_clip, y_swap, attributes, classifier_model, criterion)
            else:
                loss_edit, pred_edit = eval_classif(x_swap, y_swap, attributes, classifier_model, criterion)
            total_loss_edit += loss_edit.item()
            for attr_name in attributes:
                correct_pred_edit[attr_eval][attr_name] += pred_edit[attr_name]


            y_swap = y_swap.long()
                
            total_predictions += y.size(0)
            
            x_swap = x_swap.cpu().detach()

            x_rec = x_rec.cpu().detach()

            
            # SAVE IMAGES FOR FID
            for i in range(z.shape[0]):

                # rec control vae images
                save_image(x_rec[i], os.path.join(paths['rec'], f'{dataset_name}_rec_{n:05d}.png'), normalize=True)

                if classify:
                    # edit swap images
                    save_image(x_swap[i], os.path.join(paths[f'edit_swap'], f'{dataset_name}_swap_{n:05d}.png'), normalize=True)


                n += 1

    metadata["eval_data_path"] = save_path
    metadata["n_samples"] = n 
    metadata["inputs"] = {
        "dataset_name": dataset_name,
        "data_path": data_path,
        "attributes": attributes,
        "gen_model": {"vae_ckpt": vae_ckpt, "vae_config": vae_config},
        "control_model": {"ckpt_path": ckpt_path, "config_path": config_path, "cvae_ckpt": cvae_ckpt},
    }
    metadata["metrics"] = {
        "loss_rec_z" : round(loss_rec_z/len(test_loader), 4),
    }

    metadata["inputs"]["classifier_path"] = classifier_path
    classifier_results = {
        "gmm_feat_extraction_accuracy": {a: round(accuracy_gmm_feat_extract[a] / len(test_loader), 4) for a in cvae_attributes }, 
        "classif_rec" : {
            "accuracy": {a: round(correct_pred_rec[a] / total_predictions, 4) for a in attributes},
            "loss" : round(total_loss_rec / len(test_loader), 4),
        },
    }
    classifier_results["classif_edit"] = {
        "accuracy": {f'{attr_eval}_c{cdim}': {a: round(correct_pred_edit[f'{attr_eval}'][a] / total_predictions, 4) for a in attributes}},
        "loss" : round(total_loss_edit / len(test_loader), 4),
    }

    metadata["metrics"].update(classifier_results)
            
    print(metadata["metrics"])

    with open(os.path.join(save_path, f'metadata_evaluation_results_edit_control_{attr_eval}_cdim{cdim}.json'), 'w') as f:
        json.dump(metadata, f, indent=4)


if __name__ == '__main__':
    eval()
