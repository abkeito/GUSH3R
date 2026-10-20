# Multi-HMR
# Copyright (c) 2024-present NAVER Corp.
# CC BY-NC-SA 4.0 license

import torch
from torch import nn

class Dinov2Backbone(nn.Module):
    def __init__(self, name='dinov2_vitb14', pretrained=False, *args, **kwargs):
        super().__init__()
        self.name = name
        self.encoder = torch.hub.load('facebookresearch/dinov2', self.name, pretrained=pretrained)
        self.patch_size = self.encoder.patch_size
        self.embed_dim = self.encoder.embed_dim

    def forward(self, x, intermediate_layers=None):
        assert x.ndim == 4

        if intermediate_layers is None:
            return self.encoder.get_intermediate_layers(x)[0]

        layers = tuple(intermediate_layers)
        features = self.encoder.get_intermediate_layers(
            x, n=list(layers)
        )
        return features[-1], features

