import os
import click
import torch


ATTR_PATH = '.../data/shapes3d/processed/attributes.pth'
SAVE_PATH = '.../data/shapes3d/processed/'


@click.command()
@click.option('-d', '--attributes_path', default=ATTR_PATH, help='path to attributes.pth')
@click.option('-s', '--save_path', default=SAVE_PATH, help='path to save var_ratio.pth')
def main(attributes_path, save_path):
    os.makedirs(save_path, exist_ok=True)

    all_a = torch.load(attributes_path)

    values = [len(torch.unique(all_a[:, i])) for i in range(all_a.shape[1])]

    var_ratio = []
    for i in range(len(values)):
        curr_var_ratio = torch.zeros(values[i])
        
        unique_values, counts = torch.unique(all_a[:,i], return_counts=True)
        ratios = counts / all_a.shape[0]
        
        for j in range(unique_values.shape[0]):
            curr_var_ratio[j] = ratios[j]
        
        var_ratio += [curr_var_ratio]
    
    print(var_ratio)
    torch.save(var_ratio, os.path.join(save_path, "var_ratio.pth"))


if __name__ == '__main__':
    main()
