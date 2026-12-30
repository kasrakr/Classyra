"""The PyTorch architectures Classyra can train.

To add one: write an `nn.Module` in `models.py` (or your own module) that returns raw logits of shape
(batch, outputs), and add one `Architecture` here. Forms, checks, training and evaluation read this list.
Nothing here imports torch, so the API can list models without loading it.

Input the module receives, by modality:
  tabular  float32 (batch, features), the columns after the saved preprocessing
  image    float32 (batch, 3, size, size), normalized pixels
  text     int64   (batch, max_length), token ids; 0 is padding and 1 is an unknown token

`outputs` is 1 for binary tasks, the number of classes for multiclass and the number of labels for multilabel.
"""

from collections.abc import Callable
from dataclasses import dataclass

from classyra.errors import AppError
from classyra.prep.catalog import flag, number, select

TASKS = ("binary", "multiclass", "multilabel")
LOSSES = {"binary": "BCEWithLogitsLoss", "multiclass": "CrossEntropyLoss", "multilabel": "BCEWithLogitsLoss"}


@dataclass(frozen=True)
class Architecture:
    key: str
    name: str
    modality: str
    build: Callable  # (params, shape, outputs) -> nn.Module
    input_structure: str
    params: tuple = ()
    tasks: tuple = TASKS
    version: str = "1"
    pretrained: str | None = None  # torchvision weights name, when pretrained weights can be used
    constraints: tuple = ()

    @property
    def losses(self) -> dict:
        return {task: LOSSES[task] for task in self.tasks}


def _mlp(p, shape, outputs):
    from classyra.dl.models import MLP
    return MLP(shape["features"], [int(v) for v in p["hidden_layers"].split("-")], outputs, p["dropout"],
               p["batch_norm"])


def _cnn(p, shape, outputs):
    from classyra.dl.models import SmallCNN
    return SmallCNN(outputs, p["base_channels"], p["blocks"], p["dropout"])


def _vision(name):
    def build(p, shape, outputs):
        from classyra.dl.models import torchvision_model
        return torchvision_model(name, outputs, p["pretrained"], p["freeze_backbone"])
    return build


def _textcnn(p, shape, outputs):
    from classyra.dl.models import TextCNN
    return TextCNN(shape["vocabulary"], p["embed_dim"], p["filters"], outputs, p["dropout"])


def _bilstm(p, shape, outputs):
    from classyra.dl.models import BiLSTM
    return BiLSTM(shape["vocabulary"], p["embed_dim"], p["hidden"], outputs, p["dropout"])


_DROPOUT = number("dropout", "Dropout", 0.2, 0.0, 0.9)
_LENGTH = number("max_length", "Tokens kept per text", 128, 8, 2048, True)
_EMBED = number("embed_dim", "Embedding size", 64, 8, 512, True)
_VISION = (flag("pretrained", "Start from ImageNet weights already on this computer"),
           flag("freeze_backbone", "Train only the new output layer"))
_VISION_NOTES = ("Pretrained weights are never downloaded; the weights file must already be in the torch cache.",)

MODELS = {m.key: m for m in (
    Architecture("dl_mlp", "Multi-layer perceptron (PyTorch)", "tabular", _mlp, "A feature vector per row",
                 (select("hidden_layers", "Hidden layers", "128-64",
                         [("64", "64"), ("128-64", "128, 64"), ("256-128", "256, 128"), ("256-128-64", "256, 128, 64")]),
                  _DROPOUT, flag("batch_norm", "Batch normalization"))),
    Architecture("dl_cnn", "Small CNN (from scratch)", "image", _cnn, "3×H×W normalized pixels",
                 (number("base_channels", "Channels in the first block", 32, 4, 128, True),
                  number("blocks", "Convolution blocks", 4, 1, 6, True), _DROPOUT)),
    Architecture("dl_resnet18", "ResNet-18 (torchvision)", "image", _vision("resnet18"), "3×H×W normalized pixels",
                 _VISION, pretrained="ResNet18_Weights", constraints=_VISION_NOTES),
    Architecture("dl_mobilenet_v3_small", "MobileNetV3 small (torchvision)", "image", _vision("mobilenet_v3_small"),
                 "3×H×W normalized pixels", _VISION, pretrained="MobileNet_V3_Small_Weights", constraints=_VISION_NOTES),
    Architecture("dl_textcnn", "TextCNN", "text", _textcnn, "Token ids of a fixed length",
                 (_EMBED, number("filters", "Filters per width (3, 4, 5)", 64, 4, 512, True), _DROPOUT, _LENGTH)),
    Architecture("dl_bilstm", "Bidirectional LSTM", "text", _bilstm, "Token ids of a fixed length",
                 (_EMBED, number("hidden", "Hidden units per direction", 64, 8, 512, True), _DROPOUT, _LENGTH)),
)}


def require(key: str) -> Architecture:
    model = MODELS.get(key)
    if model is None:
        raise AppError(422, "unknown_model", f"There is no architecture called {key}.")
    return model


def catalog() -> list[dict]:
    fields = ("key", "name", "modality", "tasks", "version", "input_structure", "losses", "constraints", "params")
    return [{f: getattr(m, f) for f in fields} for m in MODELS.values()]
