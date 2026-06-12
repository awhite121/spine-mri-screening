from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class CNNEncoder(nn.Module):
    """ResNet18 encoder that returns one embedding per slice."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        base = models.resnet18(weights=weights)
        self.encoder = nn.Sequential(*list(base.children())[:-1])
        self.out_dim = base.fc.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        return features.flatten(1)


class MultiSliceTransformer(nn.Module):
    """Encode K MRI slices with ResNet18 and aggregate using a Transformer encoder."""

    def __init__(self, num_classes: int = 2, embed_dim: int = 512, num_heads: int = 8, num_layers: int = 2, k: int = 15):
        super().__init__()
        self.cnn = CNNEncoder(pretrained=True)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, k + 1, embed_dim))
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, slices, channels, height, width)
        b, k, c, h, w = x.shape
        x = x.view(b * k, c, h, w)
        features = self.cnn(x).view(b, k, -1)
        cls = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls, features], dim=1) + self.pos_embed[:, : k + 1]
        encoded = self.transformer(tokens)
        return self.classifier(encoded[:, 0])


class XYLocalizer(nn.Module):
    """Simple ResNet18 regression head for normalized x/y coordinate prediction."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 2),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
