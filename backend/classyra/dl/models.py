"""The network definitions. Every forward pass returns raw logits of shape (batch, outputs)."""

from pathlib import Path

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, features: int, hidden: list[int], outputs: int, dropout: float, batch_norm: bool):
        super().__init__()
        layers, width = [], features
        for size in hidden:
            layers.append(nn.Linear(width, size))
            if batch_norm:
                layers.append(nn.BatchNorm1d(size))
            layers += [nn.ReLU(), nn.Dropout(dropout)]
            width = size
        layers.append(nn.Linear(width, outputs))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class SmallCNN(nn.Module):
    """Convolution blocks that halve the picture each time, then global average pooling."""

    def __init__(self, outputs: int, base: int, blocks: int, dropout: float):
        super().__init__()
        layers, channels = [], 3
        for i in range(blocks):
            width = min(base * 2**i, 512)
            layers += [nn.Conv2d(channels, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
                       nn.MaxPool2d(2)]
            channels = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(channels, outputs))

    def forward(self, x):
        return self.head(self.features(x))


class TextCNN(nn.Module):
    def __init__(self, vocabulary: int, embed: int, filters: int, outputs: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, embed, padding_idx=0)
        self.convolutions = nn.ModuleList(nn.Conv1d(embed, filters, k, padding=k - 1) for k in (3, 4, 5))
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(filters * 3, outputs)

    def forward(self, ids):
        x = self.embedding(ids).transpose(1, 2)
        pooled = [torch.relu(convolution(x)).amax(dim=2) for convolution in self.convolutions]
        return self.output(self.dropout(torch.cat(pooled, dim=1)))


class BiLSTM(nn.Module):
    def __init__(self, vocabulary: int, embed: int, hidden: int, outputs: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, embed, padding_idx=0)
        self.lstm = nn.LSTM(embed, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden * 2, outputs)

    def forward(self, ids):
        lengths = (ids != 0).sum(dim=1).clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(self.embedding(ids), lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        states, _ = nn.utils.rnn.pad_packed_sequence(self.lstm(packed)[0], batch_first=True)
        # Padded positions are zero, so the sum divided by the length is the mean over real tokens.
        return self.output(self.dropout(states.sum(dim=1) / lengths.unsqueeze(1)))


def weights_file(name: str) -> Path:
    """Where torchvision would have cached the weights. Classyra only reads this file; it never downloads."""
    from torchvision.models import get_model_weights

    return Path(torch.hub.get_dir()) / "checkpoints" / get_model_weights(name).DEFAULT.url.rsplit("/", 1)[-1]


def torchvision_model(name: str, outputs: int, pretrained: bool, freeze: bool) -> nn.Module:
    from torchvision.models import get_model

    model = get_model(name, weights=None)
    if pretrained:
        model.load_state_dict(torch.load(weights_file(name), map_location="cpu", weights_only=True))
    if freeze:
        for parameter in model.parameters():
            parameter.requires_grad = False
    if name.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, outputs)
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, outputs)
    return model


def describe(model: nn.Module) -> dict:
    """Parameter counts and the layers that own parameters."""
    layers = []
    for name, module in model.named_modules():
        count = sum(p.numel() for p in module.parameters(recurse=False))
        if count:
            layers.append({"name": name or "model", "type": type(module).__name__, "parameters": count})
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "layers": layers,
    }
