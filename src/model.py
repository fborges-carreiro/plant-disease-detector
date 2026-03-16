"""Definição do modelo com transfer learning."""

import torch.nn as nn
from torchvision import models

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def build_model(num_classes: int) -> nn.Module:
    """Constrói o modelo com transfer learning.

    Args:
        num_classes: Número de classes (doenças) a classificar.

    Returns:
        Modelo PyTorch pronto para treinamento.
    """
    weights_map = {
        "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
        "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
        "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.DEFAULT),
    }

    if config.MODEL_NAME not in weights_map:
        raise ValueError(f"Modelo '{config.MODEL_NAME}' não suportado. Use: {list(weights_map.keys())}")

    model_fn, weights = weights_map[config.MODEL_NAME]
    model = model_fn(weights=weights if config.PRETRAINED else None)

    # Congelar camadas base
    for param in model.parameters():
        param.requires_grad = False

    # Substituir classificador final
    if config.MODEL_NAME == "resnet50":
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )
    elif config.MODEL_NAME == "efficientnet_b0":
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )
    elif config.MODEL_NAME == "mobilenet_v2":
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )

    return model
