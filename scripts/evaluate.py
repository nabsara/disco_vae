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

from controlvae.datasets.image_dataset import LatentImagesAttributesDataset, ATTR_DSPRITES, N_CLASSES_DSPRITES, ATTR_SHAPES3D, N_CLASSES_SHAPES3D, ATTR_STYLEFLOW, N_CLASSES_STYLEFLOW
from controlvae.helpers.models_loader import load_pretrained_betavae, load_cvae, load_pretrained_diffae, load_baselines
from controlvae.eval.classifiers import MultiHeadClassifier, FactorClassifier


# Example: FFHQ
INPUT_PATH = '.../data/stylegan2-ffhq'
DATA_PATH = '.../data/stylegan2-ffhq/processed' 
DATASET_NAME = 'styleflow' # 'dsprites' # 'shapes3d'
ATTRIBUTES = ['gender', 'glasses', 'yaw', 'pitch', 'baldness', 'beard', 'age', 'smile'] # ['shape', 'scale', 'orientation', 'position_x', 'position_y']  # ['floor_color', 'wall_color', 'object_color', 'object_size', 'object_type', 'azimuth']

VAE_CKPT = '.../diffae' # '.../pretrained/vae_dsprites.ckpt' # '.../pretrained/vae_3dshapes.ckpt'
VAE_CONFIG = '' # '.../pretrained/vae_dsprites_config.gin' # '.../pretrained/vae_3dshapes_config.gin'

CLASSIFIER_PATH = '.../pretrained/classifiers/ffhq/zclip_e20/classifier_styleflow_attr_all.pth' # '.../pretrained/classifiers/dsprites/classifier_dsprites_attr_all.pth' # '/.../pretrained/classifiers/shapes3d/classifier_shapes3d_attr_all.pth'


BATCH_SIZE = 32 # 32 # 64  
N_WORKERS = 8
VAL_RATIO = 0.2 # 0.2 # 0.05  

DISENTANGLEMENT_METRICS = [] # ['betavae', 'factorvae', 'dci', 'mig']


# CVAE_ATTRIBUTES = ['scale', 'position_x', 'position_y', 'shape', 'orientation'] # ['shape', 'scale', 'position_x', 'position_y', 'orientation'] # ['gender', 'glasses', 'baldness', 'beard', 'smile', 'age', 'yaw', 'pitch'] # ['floor_color', 'wall_color', 'object_color', 'object_size', 'object_type', 'azimuth']
# CVAE_ATTRIBUTES = []  # not necessary if same order as ATTRIBUTES
CVAE_ATTRIBUTES = ['gender', 'glasses', 'age', 'smile', 'yaw', 'baldness', 'pitch', 'beard']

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


def compute_disentanglement_metrics(dataset, metrics_list, _representation, filepath_disentanglement, seed=0):
    results = {}
    if 'betavae' in metrics_list:
        print('Computing beta vae score...')
        with gin.unlock_config():
            from disentanglement_lib.metrics.beta_vae import compute_beta_vae_sklearn
            gin.bind_parameter("beta_vae_sklearn.batch_size", 64)
            gin.bind_parameter("beta_vae_sklearn.num_train", 10000)
            gin.bind_parameter("beta_vae_sklearn.num_eval", 5000)
        result_dict = compute_beta_vae_sklearn(dataset,_representation,random_state=np.random.RandomState(seed),artifact_dir=None)
        print("beta VAE score:" + str(result_dict))
        write_results("beta_vae_score", result_dict, filepath_disentanglement)
        results["beta_vae_score"] = result_dict
        gin.clear_config()

    # dci score
    if 'dci' in metrics_list:
        print('Computing dci score...')
        with gin.unlock_config():
            from disentanglement_lib.metrics.dci import compute_dci
            gin.bind_parameter("dci.num_train", 10000)
            gin.bind_parameter("dci.num_test", 5000)
        result_dict = compute_dci(dataset,_representation,random_state=np.random.RandomState(seed),artifact_dir=None)
        print("dci score:" + str(result_dict))
        write_results("dci_score", result_dict, filepath_disentanglement)
        results["dci_score"] = result_dict
        gin.clear_config()

    if 'factorvae' in metrics_list:
        with gin.unlock_config():
            from disentanglement_lib.metrics.factor_vae import compute_factor_vae
            gin.bind_parameter("factor_vae_score.num_variance_estimate",10000)
            gin.bind_parameter("factor_vae_score.num_train",10000)
            gin.bind_parameter("factor_vae_score.num_eval",5000)
            gin.bind_parameter("factor_vae_score.batch_size",64)
            gin.bind_parameter("prune_dims.threshold",0.05)
        result_dict = compute_factor_vae(dataset,_representation,random_state=np.random.RandomState(seed),artifact_dir=None)
        print("factor VAE score:" + str(result_dict))
        write_results("factor_VAE_score", result_dict, filepath_disentanglement)
        results["factor_VAE_score"] = result_dict
        gin.clear_config()

    if 'mig' in metrics_list:
        with gin.unlock_config():
            from disentanglement_lib.metrics.mig import compute_mig
            from disentanglement_lib.metrics.utils import _histogram_discretize
            gin.bind_parameter("mig.num_train",10000)
            gin.bind_parameter("discretizer.discretizer_fn",_histogram_discretize)
            gin.bind_parameter("discretizer.num_bins",20)
        result_dict = compute_mig(dataset,_representation,random_state=np.random.RandomState(seed),artifact_dir=None)
        print("MIG score:" + str(result_dict))
        write_results("MIG", result_dict, filepath_disentanglement)
        results["MIG"] = result_dict
        gin.clear_config()
    
    return results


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


def swap_control_attributes(c, cdims, attributes, cvae_index_map): 
    c_swap = c.clone()
    swap_indices = torch.from_numpy(random_swap_multi(n=len(cdims), num_samples=c.shape[0])).to(c.device)
    c_target = []
    for i in range(len(cdims)):
        a = attributes[cdims[i]]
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
@click.option('--multi', is_flag=True, help='use version cvae_multi')
@click.option('-m', '--disentanglement_metrics', multiple=True, default=DISENTANGLEMENT_METRICS, help='list of disentanglement metrics to compute')
@click.option('--eval_vae', is_flag=True, help='whether to apply evaluation on the pretrained latent space also')
@click.option('--device', default=DEVICE, help='device to load models')
@click.option('--classifier_path', default=CLASSIFIER_PATH, help='path to pretrained CLAP classifier')
@click.option('--classify', is_flag=True, help="compute classification accuracy scores")
@click.option('--use_clip', is_flag=True, help='use clip embeddings')
@click.option('--use_diffae', is_flag=True, help='use pretrained diffae')
@click.option('--use_plugen', is_flag=True, help='use plugen')
@click.option('--save_gt', is_flag=True, help='save groudth truths test images as png in save dir')
@click.option('--save_gen', is_flag=True, help='save groudth truths test images as png in save dir')
@click.option('--cvae_attributes', multiple=True, default=CVAE_ATTRIBUTES, help='cvae attributes order')
@click.option('--use_twostagevae', is_flag=True, help='use twostagevae')
@click.option('--use_disco', is_flag=True, help='use disco')
@click.option('--seed', default=0, help='seed to compute disentanglement metrics')
@click.option('--version', default='v1')
def eval(input_path, data_path, dataset_name, attributes, batch_size, n_workers, val_ratio, save_path, use_diffae, vae_ckpt, vae_config, ckpt_path, config_path, cvae_ckpt, use_plugen, multi, disentanglement_metrics, eval_vae, device, classifier_path, classify, use_clip, save_gt, save_gen, cvae_attributes, use_twostagevae, use_disco, seed, version):
    torch.set_grad_enabled(False)
    attributes = list(attributes)
    cvae_attributes = list(cvae_attributes)
    if len(cvae_attributes) == 0:
        cvae_attributes = attributes
    print(cvae_attributes)
    cvae_index_map = {val: idx for idx, val in enumerate(cvae_attributes)}
    
    cvae_ckpt = list(cvae_ckpt)
    
    # create save paths directories
    print(save_path)
    os.makedirs(save_path, exist_ok=True)

    suffix = []
    if classify:
        backbone = False
        if len(attributes) == 1:
            suffix = [f'edit_swap_{attributes[0]}', f'synth_{attributes[0]}']
        else:
            suffix = [f'edit_swap_{i+1}' for i in range(len(attributes))]
            # suffix.append('synth_all')
    if save_gt:
        suffix.append('gt')
        if dataset_name == 'styleflow': # TODO: refacto
            img_ffhq_256_path = '/.../data/stylegan2-ffhq/ffhq_images_256'
    if save_gen:
        suffix.append('vae')
    if not eval_vae and not use_disco:
        paths = create_save_paths(
            save_path, 
            name='imgs', 
            suffix_list=['rec'] + suffix
        )

    # load gt dataset
    if dataset_name == 'dsprites':
        from disentanglement_lib.data.ground_truth.dsprites import DSprites
        
        in_chan = 1
        n_classes_per_factor = N_CLASSES_DSPRITES
        attributes_indices = ATTR_DSPRITES
        
        if len(attributes) > 1:
            factor_indices = [1, 2, 3, 4, 5]
        elif len(attributes) == 1:
            factor_indices = [ATTR_DSPRITES[attributes[0]]+1]
            
        dataset = DSprites(
            db_path=os.path.join(input_path, 'dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz'),
            latent_factor_indices=factor_indices,
        )
        n_classes = list(N_CLASSES_DSPRITES.values())
    
    elif dataset_name == 'shapes3d':
        from disentanglement_lib.data.ground_truth.shapes3d import Shapes3D

        in_chan = 3
        n_classes_per_factor = N_CLASSES_SHAPES3D
        attributes_indices = ATTR_SHAPES3D

        if len(attributes) > 1:
            factor_indices = list(range(6))
        elif len(attributes) == 1:
            factor_indices = [ATTR_SHAPES3D[a] for a in attributes]
            
        dataset = Shapes3D(
            db_path=os.path.join(input_path, '3dshapes.h5'),
            latent_factor_indices=factor_indices,
            factor_sizes=[N_CLASSES_SHAPES3D[a] for a in attributes]
        )
        n_classes = list(N_CLASSES_SHAPES3D.values())

    elif dataset_name == 'styleflow':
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
    if not eval_vae:
        if use_plugen:
            model = load_baselines(ckpt_path, config_path, name='plugen', device='cpu')
            infer_control = model.flow
            decode_control = model.flow.inv_flow
            cdims_mus = get_gmm_mus_plugen(n_classes)
            cdims_mus = cdims_mus.to(device)
            model_control_dims = model.latent_dim
        elif use_twostagevae:
            model = load_baselines(ckpt_path, config_path, name='twostagevae', device='cpu')
            infer_control = model.control_extractor
            decode_control = model.latent_projector
        elif use_disco:
            model = load_baselines(ckpt_path, config_path, name='disco', device='cpu', vae_ckpt=vae_ckpt)             
        else:
            model = load_cvae(ckpt_path, config_path, multi=multi, device='cpu', cvae_ckpt=cvae_ckpt, version=version)
            if multi:
                infer_control = model.control_extractor
            else:
                infer_control = model.infer_control
            decode_control = model.latent_projector
            if multi:
                cdims_mus = model.cdim_mus
            else:
                cdims_mus = get_gmm_mus_cvae(model)
            cdims_mus = cdims_mus.to(device)
            model_control_dims = model.control_dim
        model = model.to(device)
        

        # load data
        test_loader = load_test_data(data_path, attributes, dataset_name, batch_size, n_workers, val_ratio)
    

    # 1. compute disentanglement metrics
    if len(disentanglement_metrics) > 0:
        if eval_vae:
            filepath_disentanglement_vae = os.path.join(save_path, f'disentanglement_metrics_pretrained_vae_{seed}.json')

            def _representation_vae(x):
                x = torch.from_numpy(x).float().cuda()
                x = x.permute(0, 3, 1, 2)
                z = gen_model.encode(x.contiguous()).squeeze()
                return z.detach().cpu().numpy()
            
            results_disentanglement_vae = compute_disentanglement_metrics(dataset, disentanglement_metrics, _representation_vae, filepath_disentanglement_vae, seed=seed)
            print(results_disentanglement_vae)
        else:
            filepath_disentanglement = os.path.join(save_path, f'disentanglement_metrics_{seed}.json')
            
            if use_disco:
                def _representation(x):
                    x = torch.from_numpy(x).float().cuda()
                    x = x.permute(0, 3, 1, 2)
                    z = gen_model.encode(x.contiguous())
                    x = model.generator(z)
                    c = model.encoder(x)
                    c = c.squeeze()
                    return c.detach().cpu().numpy()
            else:
                def _representation(x):
                    x = torch.from_numpy(x).float().cuda()
                    x = x.permute(0, 3, 1, 2)
                    z = gen_model.encode(x.contiguous())
                    # c, _ = infer_control(z)
                    c = infer_control(z)
                    if isinstance(c, tuple):
                        c = c[0]
                    c = c.squeeze()
                    return c.detach().cpu().numpy()
            
            results_disentanglement_model = compute_disentanglement_metrics(dataset, disentanglement_metrics, _representation, filepath_disentanglement, seed=seed)

    if not eval_vae and not use_disco:
        # Evaluate generation quality
        # - MSE z z_rec
        # - save images for FID x x_rec
        # Evaluate control abilities by swapping attributes for both 
        # - feature extraction
        # - editing 
        # - conditional synthesis
        # compute attribute prediction accuracy from pretrained classifier
        # + save images to evaluate generation quality (FID) 
        metadata = {}

        loss_rec_z = 0.

        if classify:
            print(f"loading pretrained classifier : {classifier_path}")
            if len(attributes) > 1:
                classifier_model = MultiHeadClassifier(in_chan, attributes, n_classes_per_factor, use_clip, backbone).to(device)
            else:
                classifier_model = FactorClassifier(num_classes=n_classes_per_factor[attributes[0]], in_chan=in_chan).to(device)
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
                def load_image_clip(path):
                    img = Image.open(path).convert('RGB')  # ensure RGB
                    return preprocess_clip(img).unsqueeze(0).to(device)  # shape: (1, 3, 224, 224)


            criterion = torch.nn.CrossEntropyLoss()
            total_predictions = 0

            accuracy_gmm_feat_extract = {attr_name: 0. for attr_name in attributes}

            total_loss_rec_vae = 0.
            correct_pred_rec_vae = {attr_name: 0. for attr_name in attributes}

            total_loss_rec = 0.
            correct_pred_rec = {attr_name: 0. for attr_name in attributes}

            if len(attributes) == 1:
                total_loss_edit = 0.
                correct_pred_edit = 0.
            else:
                total_loss_edit = {f'total_loss_edit_swap_{i+1}': 0. for i in range(len(attributes))}
                correct_pred_edit = {f'correct_pred_edit_swap_{i+1}': {attr_name: 0. for attr_name in attributes} for i in range(len(attributes))}

            total_loss_synth = 0.
            correct_pred_synth = {attr_name: 0. for attr_name in attributes}
        
        n = 0

        with torch.no_grad():
            for data in tqdm(test_loader):
                
                if dataset_name == 'styleflow':
                    z, z_sto, y, m = data
                    z_sto = z_sto.to(device)
                else:
                    z, y = data
                    z_sto = None

                # get ground truth images
                if save_gt: 
                    x_gt = None
                    if dataset_name in ['dsprites', 'shapes3d']:
                        if len(attributes) == 1:
                            y = y.unsqueeze(1)
                        imgs = dataset.sample_observations_from_factors(y.numpy(), random_state)
                        x_gt = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(device)

                
                z, y = z.to(device), y.to(device)


                # images rec from pretrained vae
                if save_gen:
                    if use_diffae:
                        x_vae = gen_model.render(z_sto, z, T=250)
                    else:
                        x_vae = gen_model.decode(z)
                        

                # extract control
                # c, _ = infer_control(z)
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
                                    

                if classify:
                    # FEAT EXTRACTION
                    # GMM classification score
                    acc_gmm_batch = compute_feat_extract_gmm_accuracy(c, y, cdims_mus, cvae_attributes, n_classes_per_factor, attributes_indices)
                    for attr_name in attributes:
                        accuracy_gmm_feat_extract[attr_name] += acc_gmm_batch[attr_name]

                    # CLASSIFY
                    if save_gen:
                        if use_clip:
                            # x_vae_clip = preprocess_clip(x_vae)
                            x_vae_clip = torch.stack([transform_clip(img) for img in x_vae])
                            z_vae_clip = clip_model.encode_image(x_vae_clip)
                            z_vae_clip = z_vae_clip / z_vae_clip.norm(dim=-1, keepdim=True)  # normalize
                            loss_rec_vae, pred_rec_vae = eval_classif(z_vae_clip, y, attributes, classifier_model, criterion)
                        else:
                            loss_rec_vae, pred_rec_vae = eval_classif(x_vae, y, attributes, classifier_model, criterion)
                        total_loss_rec_vae += loss_rec_vae.item()
                        for attr_name in attributes:
                            correct_pred_rec_vae[attr_name] += pred_rec_vae[attr_name]

                    if use_clip:
                        x_rec_clip = torch.stack([transform_clip(img) for img in x_rec])
                        # x_rec_clip = preprocess_clip(x_rec)
                        z_rec_clip = clip_model.encode_image(x_rec_clip)
                        z_rec_clip = z_rec_clip / z_rec_clip.norm(dim=-1, keepdim=True)  # normalize
                        loss_rec, pred_rec = eval_classif(z_rec_clip, y, attributes, classifier_model, criterion)
                    else:
                        loss_rec, pred_rec = eval_classif(x_rec, y, attributes, classifier_model, criterion)
                    total_loss_rec += loss_rec.item()
                    for attr_name in attributes:
                        correct_pred_rec[attr_name] += pred_rec[attr_name]

                    # swap attributes in batch
                    if len(attributes) == 1:
                        # EDIT
                        cdims = [0]
                        c_swap, swap_indices, _ = swap_control_attributes(c, cdims, attributes, cvae_index_map)
                        z_swap = decode_control(c_swap)
                        if use_diffae:
                            x_swap = gen_model.render(z_sto, z_swap, T=250)
                        else:
                            x_swap = gen_model.decode(z_swap)

                        y_swap = y[swap_indices]

                        if use_clip:
                            # x_swap_clip = preprocess_clip(x_swap)
                            x_swap_clip = torch.stack([transform_clip(img) for img in x_swap])
                            z_swap_clip = clip_model.encode_image(x_swap_clip)
                            z_swap_clip = z_swap_clip / z_swap_clip.norm(dim=-1, keepdim=True)  # normalize
                            loss_edit, pred_edit = eval_classif(z_swap_clip, y_swap, attributes, classifier_model, criterion)
                        else:
                            loss_edit, pred_edit = eval_classif(x_swap, y_swap, attributes, classifier_model, criterion)
                        total_loss_edit += loss_edit.item()
                        correct_pred_edit[attributes[0]] += pred_edit

                    else:
                        # EDIT
                        all_cdims = torch.arange(len(attributes))
                        x_swap = []
                        
                        for j in range(len(attributes)):
                            # edit swap j
                            rand_ind = torch.randperm(all_cdims.shape[0])[:j+1]
                            selected_cdims = all_cdims[rand_ind].tolist()

                            c_swap_j, swap_indices_j, _ = swap_control_attributes(c, selected_cdims, attributes, cvae_index_map)
                            z_swap_j = decode_control(c_swap_j)
                            if use_diffae:
                                x_swap_j = gen_model.render(z_sto, z_swap_j, T=250)
                            else:
                                x_swap_j = gen_model.decode(z_swap_j)
                            x_swap.append(x_swap_j)

                            y_swap_j = y.clone()
                            for l, cdim_j in enumerate(selected_cdims):
                                y_swap_j[:,cdim_j] = y[:,cdim_j][swap_indices_j[:,l]]

                            if use_clip:
                                # x_swap_j_clip = preprocess_clip(x_swap_j)
                                x_swap_j_clip = torch.stack([transform_clip(img) for img in x_swap_j])
                                z_swap_j_clip = clip_model.encode_image(x_swap_j_clip)
                                z_swap_j_clip = z_swap_j_clip / z_swap_j_clip.norm(dim=-1, keepdim=True)  # normalize
                                loss_edit, pred_edit = eval_classif(z_swap_j_clip, y_swap_j, attributes, classifier_model, criterion)
                            else:
                                loss_edit, pred_edit = eval_classif(x_swap_j, y_swap_j, attributes, classifier_model, criterion)
                            total_loss_edit[f'total_loss_edit_swap_{j+1}'] += loss_edit.item()
                            for attr_name in attributes:
                                correct_pred_edit[f'correct_pred_edit_swap_{j+1}'][attr_name] += pred_edit[attr_name]
                        
                        x_swap = torch.stack(x_swap)
                        y_swap = y_swap_j.long() # last one with all permutations to use for synth

                    # SYNTH
                    c0 = torch.zeros_like(c).to(device)
                    for k in range(len(cvae_attributes)):
                        attr_name = cvae_attributes[k]
                        c0[:,k] = cdims_mus[k][y_swap[:,attributes_indices[attr_name]]]
                    z_synth = decode_control(c0)
                    if use_diffae:
                        x_synth = gen_model.render(z_sto, z_synth, T=250)
                    else:
                        x_synth = gen_model.decode(z_synth)

                    if use_clip:
                        # x_synth_clip = preprocess_clip(x_synth)
                        x_synth_clip = torch.stack([transform_clip(img) for img in x_synth])
                        z_synth_clip = clip_model.encode_image(x_synth_clip)
                        z_synth_clip = z_synth_clip / z_synth_clip.norm(dim=-1, keepdim=True)  # normalize
                        loss_synth, pred_synth = eval_classif(z_synth_clip, y_swap, attributes, classifier_model, criterion)
                    else:
                        loss_synth, pred_synth = eval_classif(x_synth, y_swap, attributes, classifier_model, criterion)
                    total_loss_synth += loss_synth.item()
                    for attr_name in attributes:
                        correct_pred_synth[attr_name] += pred_synth[attr_name]
                        
                    total_predictions += y.size(0)
                    
                    x_swap = x_swap.cpu().detach()
                    x_synth = x_synth.cpu().detach()

                    if dataset_name == 'dsprites':
                        if len(attributes) == 1:
                            x_swap = x_swap.repeat(1, 3, 1, 1)
                        else:
                            x_swap = x_swap.repeat(1, 1, 3, 1, 1)
                        x_synth = x_synth.repeat(1, 3, 1, 1)

                
                x_rec = x_rec.cpu().detach()

                if save_gt and x_gt is not None:
                    x_gt = x_gt.cpu().detach()
                if save_gen:
                    x_vae = x_vae.cpu().detach()
        
                if dataset_name == 'dsprites':
                    if save_gt:
                        x_gt = x_gt.repeat(1, 3, 1, 1)  # Convert (1, H, W) → (3, H, W)
                    if save_gen:
                        x_vae = x_vae.repeat(1, 3, 1, 1)
                    x_rec = x_rec.repeat(1, 3, 1, 1)

                # SAVE IMAGES FOR FID
                for i in range(z.shape[0]):

                    if save_gt :
                        if dataset_name == 'styleflow':
                            img_path = os.path.join(img_ffhq_256_path, m['img'][i])
                            shutil.copy(img_path, paths['gt'])
                        else:
                            # gt images
                            save_image(x_gt[i], os.path.join(paths['gt'], f'{dataset_name}_gt_{n:05d}.png'), normalize=True)

                    if save_gen:
                    # rec pretrained vae images
                        save_image(x_vae[i], os.path.join(paths['vae'], f'{dataset_name}_vae_{n:05d}.png'), normalize=True)

                    # rec control vae images
                    save_image(x_rec[i], os.path.join(paths['rec'], f'{dataset_name}_rec_{n:05d}.png'), normalize=True)

                    if classify:
                        # edit swap images
                        if len(attributes) == 1:
                            save_image(x_swap[i], os.path.join(paths[f'edit_swap_{attributes[0]}'], f'{dataset_name}_swap_{n:05d}.png'), normalize=True)
                            # synth images
                            save_image(x_synth[i], os.path.join(paths[f'synth_{attributes[0]}'], f'{dataset_name}_synth_{n:05d}.png'), normalize=True)
                        else:
                            for j in range(len(attributes)):
                                save_image(x_swap[j,i,...], os.path.join(paths[f'edit_swap_{j+1}'], f'{dataset_name}_swap_{j+1}_{n:05d}.png'), normalize=True) 
                            save_image(x_synth[i], os.path.join(paths[f'synth_all'], f'{dataset_name}_synth_{n:05d}.png'), normalize=True)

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

        if len(disentanglement_metrics) > 0:
            # if eval_vae:
            #     disentanglement_results = {"pretrained_vae": results_disentanglement_vae}
            # else:
            disentanglement_results = {"model": results_disentanglement_model}
            metadata["metrics"].update(disentanglement_results)
            
        if classify:
            metadata["inputs"]["classifier_path"] = classifier_path
            classifier_results = {
                "gmm_feat_extraction_accuracy": {a: round(accuracy_gmm_feat_extract[a] / len(test_loader), 4) for a in attributes},
                "classif_rec" : {
                    "accuracy": {a: round(correct_pred_rec[a] / total_predictions, 4) for a in attributes},
                    "loss" : round(total_loss_rec / len(test_loader), 4),
                },
                "classif_synth" : {
                    "accuracy": {a: round(correct_pred_synth[a] / total_predictions, 4) for a in attributes},
                    "loss" : round(total_loss_synth / len(test_loader), 4),
                }
            }
            if len(attributes) == 1:
                classifier_results["classif_edit"] = {
                    "accuracy": {a: round(correct_pred_edit[a] / total_predictions, 4) for a in attributes},
                    "loss" : round(total_loss_edit / len(test_loader), 4),
                }
            else:
                classifier_results["classif_edit"] = {
                    "accuracy": {f'accuracy_edit_swap_{i+1}': {a: round(correct_pred_edit[f'correct_pred_edit_swap_{i+1}'][a] / total_predictions, 4) for a in attributes} for i in range(len(attributes))},
                    "loss" : {f'loss_edit_swap_{i+1}': round(total_loss_edit[f'total_loss_edit_swap_{i+1}'] / len(test_loader), 4) for i in range(len(attributes))},
                }
            if save_gen:
                classifier_results["classif_rec_vae"] = {
                    "accuracy": {a: round(correct_pred_rec_vae[a] / total_predictions, 4) for a in attributes},
                    "loss" : round(total_loss_rec_vae / len(test_loader), 4),
                }
            metadata["metrics"].update(classifier_results)
                
        print(metadata["metrics"])

        with open(os.path.join(save_path, 'metadata_evaluation_results_edit_eval4.json'), 'w') as f:
            json.dump(metadata, f, indent=4)


if __name__ == '__main__':
    eval()
