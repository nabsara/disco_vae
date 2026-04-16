import os
import click
import json
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
from PIL import Image

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

from controlvae.datasets.image_dataset import LatentImagesAttributesDataset, ATTR_DSPRITES, N_CLASSES_DSPRITES, ATTR_SHAPES3D, N_CLASSES_SHAPES3D, ATTR_STYLEFLOW, N_CLASSES_STYLEFLOW
from controlvae.eval.classifiers import MultiHeadClassifier, FactorClassifier
from disentanglement_lib.data.ground_truth.dsprites import DSprites
from disentanglement_lib.data.ground_truth.shapes3d import Shapes3D


# ### DSPRITES
# INPUT_PATH = '/.../data/dsprites/'
# DATA_PATH = '/.../data/dsprites/processed'
# DATASET_NAME = 'dsprites'
# # ATTRIBUTES = ['shape', 'scale', 'orientation', 'position_x', 'position_y']

# SAVE_PATH = '/.../exp/aaai/classifiers/dsprites'

### SHAPES3D
# INPUT_PATH = '/.../data/shapes3d'
# DATA_PATH = '/.../data/shapes3d/processed'
# DATASET_NAME = 'shapes3d'
# ATTRIBUTES = ['floor_color', 'wall_color', 'object_color', 'object_size', 'object_type', 'azimuth']

# SAVE_PATH = '/.../exp/aaai/classifiers/shapes3d'

### STYLEFLOW FFHQ
INPUT_PATH = ''
DATA_PATH = '/.../data/stylegan2-ffhq/processed_ffhq_z_clip'
# DATA_PATH = '/.../data/stylegan2-ffhq/ffhq_images_256'
DATASET_NAME = 'styleflow'
ATTRIBUTES = ['gender', 'glasses', 'yaw', 'pitch', 'baldness', 'beard', 'age', 'smile']

SAVE_PATH = '/.../exp/aaai/classifiers/ffhq/zclip_e50'


BATCH_SIZE = 64
N_WORKERS = 0
VAL_RATIO = 0.2 # 0.05
N_EPOCHS = 20
DEVICE = 'cuda'


class AttributeDataset(Dataset):
    def __init__(self, image_dir, attributes_path):
        self.image_dir = image_dir
        self.attributes = torch.load(attributes_path)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # from [-1, 1]
        ])

    def __len__(self):
        return self.attributes.shape[0]

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, f"{str(idx).zfill(6)}.png")
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        
        labels = self.attributes[idx]

        return image, labels
    

def evaluate_classifier(model, dloader, dataset, attr_names, dataset_name, device):
    model.eval()
    correct_predictions = 0
    total_predictions = 0
    total_loss = 0
    criterion = nn.CrossEntropyLoss()
    random_state = np.random.RandomState(0)

    if len(attr_names) > 1:
        correct_predictions = {a: 0. for a in attr_names}
    else:
        correct_predictions = 0.

    with torch.no_grad():
        for data in dloader:
            if dataset_name == 'styleflow':
                x, y = data
                x = x.to(device) # z_clip 
            else:
                _, y = data
                
                if len(attr_names) == 1:
                    y = y.unsqueeze(1)
                imgs = dataset.sample_observations_from_factors(y.numpy(), random_state)
                x = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(device)
            
            outputs = model(x)
            y = y.to(device)
            y = y.long()
            if len(attr_names) > 1:
                loss = 0.
                for i, a in enumerate(attr_names):
                    loss += criterion(outputs[a], y[:,i])

                    _, predicted = torch.max(outputs[a], 1)
                    correct_predictions[a] += (predicted == y[:,i]).sum().item() 
            else:
                y = y.squeeze()
                loss = criterion(outputs, y)

                _, predicted = torch.max(outputs, 1)
                correct_predictions += (predicted == y).sum().item()

            total_predictions += y.size(0)

            total_loss += loss.item()

    if len(attr_names)> 1:
        validation_accuracy = 0.
        accuracy_per_factor = {}
        for a in attr_names:
            validation_accuracy += correct_predictions[a]
            accuracy_per_factor[a] = correct_predictions[a] / total_predictions
            print(f"accuracy for {a}: ", accuracy_per_factor[a]) 
        validation_accuracy /= total_predictions
        validation_accuracy /= len(attr_names)
    else:
        validation_accuracy = correct_predictions / total_predictions
    print(f"Accuracy: {validation_accuracy}")

    total_loss = total_loss / len(dloader)
    
    results = {'cross_entropy_loss': total_loss, 'accuracy': validation_accuracy}
    if len(attr_names) > 1:
        results['accuracy_per_factor'] = accuracy_per_factor
    return results


def load_classifier_train_val_test_data(data_path, attributes, dataset_name, batch_size, n_workers, val_ratio = 0.05, use_clip = False):
    if dataset_name == 'styleflow' and not use_clip:
        dataset = AttributeDataset(data_path, '/.../data/stylegan2-ffhq/attributes/attributes_styleflow_processed.pth')
    else:
        dataset = LatentImagesAttributesDataset(
            db_path=data_path,
            attributes=attributes,
            dataset_name=dataset_name,
            use_clip=use_clip
        )
    dataset_size = len(dataset)
    indices = list(range(dataset_size))

    classif_ids, test_ids = train_test_split(indices, test_size=int(val_ratio * dataset_size), random_state=42)

    classif_dataset = torch.utils.data.Subset(dataset, classif_ids)
    classif_dataset_size = len(classif_dataset)
    print(f"nb of examples to train the classifier (train/val) : {classif_dataset_size} / {dataset_size}")

    train_val_indices = list(range(classif_dataset_size))
    train_ids, valid_ids = train_test_split(train_val_indices, test_size=int(0.05 * classif_dataset_size), random_state=42)

    train_dataset = torch.utils.data.Subset(classif_dataset, train_ids)
    val_dataset = torch.utils.data.Subset(classif_dataset, valid_ids)
    test_dataset = torch.utils.data.Subset(dataset, test_ids)

    print("dataset sizes : ", len(train_dataset), len(val_dataset), len(test_dataset))

    train_loader = DataLoader(train_dataset, batch_size, shuffle=True, num_workers=n_workers)
    val_loader = DataLoader(val_dataset, batch_size, shuffle=False,num_workers=n_workers)
    test_loader = DataLoader(test_dataset, batch_size, shuffle=False,num_workers=n_workers)

    print("dataloader sizes : ", len(train_loader), len(val_loader), len(test_loader))
    return train_loader, val_loader, test_loader


def train_classifier(input_path, data_path, dataset_name, attributes, classifier_path, batch_size, n_workers, val_ratio, use_clip, num_epochs, device, verbose):
    # load data
    train_loader, val_loader, test_loader = load_classifier_train_val_test_data(data_path, attributes, dataset_name, batch_size, n_workers, val_ratio, use_clip)
    
    backbone = False
    if dataset_name == 'dsprites':
        in_chan = 1
        n_classes_per_factor = N_CLASSES_DSPRITES
        
        if len(attributes) > 1:
            factor_indices = [1, 2, 3, 4, 5]
        elif len(attributes) == 1:
            factor_indices = [ATTR_DSPRITES[attributes[0]]+1]
            
        dataset = DSprites(
            db_path=os.path.join(input_path, 'dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz'),
            latent_factor_indices=factor_indices,
        )
    elif dataset_name == 'shapes3d':
        in_chan = 3
        n_classes_per_factor = N_CLASSES_SHAPES3D

        if len(attributes) > 1:
            factor_indices = list(range(6))
        elif len(attributes) == 1:
            factor_indices = [ATTR_SHAPES3D[a] for a in attributes]
            
        dataset = Shapes3D(
            db_path=os.path.join(input_path, '3dshapes.h5'),
            latent_factor_indices=factor_indices,
            factor_sizes=[N_CLASSES_SHAPES3D[a] for a in attributes]
        )
    elif dataset_name == 'styleflow':
        in_chan = None
        n_classes_per_factor = N_CLASSES_STYLEFLOW
        dataset = None
        if not use_clip:
            backbone = True
    else:
        raise NotImplementedError(f'No method for dataset_name={dataset_name}')
    random_state = np.random.RandomState(0)

    # define classifier
    if len(attributes) > 1:
        classifier_model = MultiHeadClassifier(in_chan, attributes, n_classes_per_factor, use_clip, backbone).to(device)
    else:
        classifier_model = FactorClassifier(num_classes=n_classes_per_factor[attributes[0]], in_chan=in_chan).to(device)
    
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    n_params = round(count_parameters(classifier_model)/1e3)
    print(f"Number of parameters in the model: {n_params}k")

    if use_clip:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = torch.optim.Adam(classifier_model.parameters(), lr=1e-3, weight_decay=1e-4)
    else:
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(classifier_model.parameters(), lr=0.001)

    # Training loop
    for epoch in tqdm(range(num_epochs)):
        classifier_model.train()
        running_loss = 0.0
        for data in train_loader:
            if dataset_name == 'styleflow':
                x, y = data
                x = x.to(device) # z_clip 
            else:
                _, y = data

                if len(attributes) == 1:
                    y = y.unsqueeze(1)
                imgs = dataset.sample_observations_from_factors(y.numpy(), random_state)
                x = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(device)

            optimizer.zero_grad()
            outputs = classifier_model(x)
            y = y.to(device)
            y = y.long()
            if len(attributes) > 1:
                loss = 0.
                for i, a in enumerate(attributes):
                    loss += criterion(outputs[a], y[:,i])
            else:
                y = y.squeeze()
                loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # if epoch % (num_epochs // 10) == 0 and verbose:
        if verbose:
            print(
                f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(train_loader)}"
            )

    classifier_model.eval()

    print("Training complete. Training accuracy")
    results_train = evaluate_classifier(classifier_model, train_loader, dataset, attributes, dataset_name, device=device)

    print("Validation")
    results_val = evaluate_classifier(classifier_model, val_loader, dataset, attributes, dataset_name, device=device)
    
    print("Test")
    results_test = evaluate_classifier(classifier_model, test_loader, dataset, attributes, dataset_name, device=device)

    print(f"saving classfier in {classifier_path}")
    torch.save(classifier_model.state_dict(), classifier_path)

    return classifier_path, n_params, results_train, results_val, results_test


@click.command()
@click.option('-i', '--input_path', default=INPUT_PATH, help='path to ground truth data')
@click.option('-d', '--data_path', default=DATA_PATH, help='path to lmdb dataset')
@click.option('-n', '--dataset_name', default=DATASET_NAME, help='name of dataset')
@click.option('-a', '--attributes', multiple=True, default=ATTRIBUTES, help='list of descriptors')
@click.option('--save_path', default=SAVE_PATH, help='path to classifier checkpoint if already trained')
@click.option('-b', '--batch_size', default=BATCH_SIZE, help='batch size')
@click.option('--n_workers', default=N_WORKERS, help='nb of workers')
@click.option('--val_ratio', default=VAL_RATIO, help='val ratio used in cvae training')
@click.option('--use_clip', is_flag=True, help='use clip embeddings')
@click.option('-e', '--n_epochs', default=N_EPOCHS, help='nb of epochs')
@click.option('--device', default=DEVICE, help='device cpu or cuda')
@click.option('--verbose', is_flag=True, help='print log')
def main(input_path, data_path, dataset_name, attributes, save_path, batch_size, n_workers, val_ratio, use_clip, n_epochs, device, verbose):
    os.makedirs(save_path, exist_ok=True)
    if len(attributes) == 1:
        a = attributes[0]
    else:
        a = 'all'
    filename = f"classifier_{dataset_name}_attr_{a}"
    classifier_path = os.path.join(save_path, f'{filename}.pth')
    
    # train classifier
    print("DATA Training" + 100 * "==")
    classifier_path, n_params, results_train, results_val, results_test = train_classifier(
        input_path, 
        data_path, 
        dataset_name, 
        attributes, 
        classifier_path, 
        batch_size=batch_size,
        n_workers=n_workers,
        val_ratio=val_ratio,
        use_clip=use_clip,
        num_epochs=n_epochs,
        device=device,
        verbose=verbose
    )

    results_training = {
        'data_path': data_path,
        'model_path': classifier_path,
        'n_parameters': n_params,
        'train': results_train,
        'val': results_val,
        'test': results_test,
    }

    results_train_filepath = os.path.join(save_path, f"results_{filename}.json")
    with open(results_train_filepath, 'w') as f:
        json.dump(results_training, f, indent=4)


if __name__ == '__main__':
    main()