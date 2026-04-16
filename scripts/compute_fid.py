import click
import os
import json
from tqdm import tqdm
from cleanfid import fid


INPUT_PATH = '.../exp/model_name/evaluation/imgs_gt'
EVAL_PATH = '.../exp/model_name/evaluation'


@click.command()
@click.option('-i', '--input_path', default=INPUT_PATH, help='path to ground truth images directory /.../imgs_gt')
@click.option('-p', '--eval_path', default=EVAL_PATH, help='path to evaluation with all images directories to compare /.../evaluation')
def compute_fid(input_path, eval_path):
    results = {}
    
    dirs = [
        d for d in os.listdir(eval_path)
        if os.path.isdir(os.path.join(eval_path, d)) and d.startswith("imgs_") and d[-2:] != 'gt'
    ]

    for d in tqdm(dirs):
        d_path = os.path.join(eval_path, d)
        fid_score = fid.compute_fid(input_path, d_path)
        results[d] = round(fid_score, 4)
    
    print(results)

    with open(os.path.join(eval_path, 'results_fid.json'), 'w') as f:
        json.dump(results, f, indent=4)


if __name__ == '__main__':
    compute_fid()
