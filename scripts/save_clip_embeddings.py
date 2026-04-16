import os
import click
import lmdb
import torch
import numpy as np
from tqdm import tqdm
from PIL import Image

import open_clip

from controlvae.datasets.data_example import DataExample



IMAGE_DIR = '/.../data/stylegan2-ffhq/ffhq_images_256'
ATTRITBUTES_PATH = '/.../data/stylegan2-ffhq/attributes/attributes_styleflow_processed.pth'
SAVE_PATH = '/.../data/stylegan2-ffhq/processed_ffhq_z_clip'

DB_SIZE = 40

BATCH = 32

DEVICE = 'cuda'


@click.command()
@click.option('-i', '--image_dir', default=IMAGE_DIR, help='path to directory with FFHQ 256 images')
@click.option('-a', '--attributes_path', default=ATTRITBUTES_PATH, help='path to processed attributes .pth')
@click.option('-s', '--save_path', default=SAVE_PATH, help='path to save dir')
@click.option('--db_size', default=DB_SIZE, help='size of database in GB')
@click.option('-b', '--batch_size', default=BATCH, help='batch size')
@click.option('--device', default=DEVICE, help='device')
def main(image_dir, attributes_path, save_path, db_size, batch_size, device):
    os.makedirs(save_path, exist_ok=True)
    print(save_path)

    attributes = torch.load(attributes_path)

    env = lmdb.open(
        save_path,
        map_size=db_size * 1024**3,
        map_async=True,
        writemap=True,
        readahead=False,
        readonly=False,
    )

    # load CLIP model
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name='ViT-B-32',
        pretrained='laion2b_s34b_b79k',
        device=device
    )
    model.eval()

    def load_image(path):
        img = Image.open(path).convert('RGB')  # ensure RGB
        return preprocess(img).unsqueeze(0).to(device)  # shape: (1, 3, 224, 224)

    cur_index = 0
    n = 0

    with torch.no_grad():
        model.eval()

        x_batch =[]

        files_list = sorted(os.listdir(image_dir))
        n_examples = len(files_list)
        
        for idx in tqdm(range(n_examples)):

            fname = files_list[idx]
            if fname.endswith('.png'):
                # assert fname == f"{str(n).zfill(6)}.png"

                img_path = os.path.join(image_dir, fname)
                x = load_image(img_path)

                x_batch.append(x)

                if len(x_batch) == batch_size or idx == n_examples - 1:
                    x = torch.cat(x_batch, dim=0).to(device)

                    z_clip = model.encode_image(x)
                    z_clip = z_clip / z_clip.norm(dim=-1, keepdim=True)  # normalize

                    for j in range(x.shape[0]):
                        # create instance of our lmdb database
                        key = f"{cur_index:08d}"
                        data_ex = DataExample()

                        # save data
                        data_ex.put_array("attr", attributes[n], dtype=np.int16)
                        data_ex.put_array("z_clip", z_clip[j].detach().cpu().numpy(), dtype=np.float32)

                        data_ex.put_metadata({"key": key, "img": f"{str(n).zfill(6)}.png", "img_dir": image_dir})
                        
                        # save DataExample instance to lmdb database
                        with env.begin(write=True) as txn:
                            txn.put(key.encode(), bytes(data_ex))

                        n += 1
                        cur_index += 1
                    
                    x_batch = []
                    
    env.close()


if __name__ == '__main__':
    main()
