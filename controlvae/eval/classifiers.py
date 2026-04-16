import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class FactorClassifier(nn.Module):
    def __init__(self, num_classes, in_chan = 1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_chan, 16, 4, stride=2, padding=1),  # 32x32
            nn.ReLU(),
            nn.Conv2d(16, 32, 4, stride=2, padding=1), # 16x16
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), # 8x8
            nn.ReLU(),
        )
        self.fc = nn.Linear(64 * 8 * 8, num_classes)

    def forward(self, x):
        x = self.conv(x)
        x = x.reshape(x.size(0), -1)
        return self.fc(x)


class MultiHeadClassifier(nn.Module):
    def __init__(self, in_chan, attr_names, n_classes_per_factor, use_clip = False, backbone = False):
        super().__init__()
        self.attr_names = attr_names

        self.use_clip = use_clip
        if use_clip:
            emb_dim = 512

            self.proj_head = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(emb_dim, 128),
                    nn.ReLU(),
                    nn.Dropout(p=0.4),
                    nn.Linear(128, n_classes_per_factor[a]),
                )
                for a in attr_names
            ])

        elif backbone:
            self.encoder = models.resnet18(pretrained=True)

            self.proj_head = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(1000, 128),
                    nn.ReLU(),
                    nn.Dropout(p=0.3),
                    nn.Linear(128, n_classes_per_factor[a]),
                )
                for a in attr_names
            ])
        else:
            self.encoder = nn.Sequential(
                nn.Conv2d(in_chan, 16, 4, stride=2, padding=1),  # 32x32
                nn.ReLU(),
                nn.Conv2d(16, 32, 4, stride=2, padding=1), # 16x16
                nn.ReLU(),
                nn.Conv2d(32, 64, 4, stride=2, padding=1), # 8x8
                nn.ReLU(),
                nn.Flatten(),
            )
            # self.flatten = nn.Flatten()
            emb_dim = 64 * 8 * 8 
        
            self.proj_head = nn.ModuleList([
                nn.Linear(emb_dim, n_classes_per_factor[a])
                for a in attr_names
            ])

    def forward(self, x):
        
        if not self.use_clip:
            x = self.encoder(x)
            # x = self.flatten(x)

        out = {}
        for i, h in enumerate(self.proj_head):
            out[self.attr_names[i]] = h(x)
        
        return out
