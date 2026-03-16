"""Carregamento e augmentação de dados para treinamento."""

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def get_train_transforms():
    """Transformações com data augmentation para treino."""
    return transforms.Compose([
        transforms.RandomResizedCrop(config.IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.MEAN, std=config.STD),
    ])


def get_val_transforms():
    """Transformações para validação/teste (sem augmentation)."""
    return transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE + 32),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.MEAN, std=config.STD),
    ])


def load_dataset():
    """Carrega o dataset e divide em treino, validação e teste.

    Returns:
        tuple: (train_loader, val_loader, test_loader, class_names)
    """
    train_dataset = datasets.ImageFolder(root=str(config.DATASET_DIR), transform=get_train_transforms())
    val_dataset = datasets.ImageFolder(root=str(config.DATASET_DIR), transform=get_val_transforms())
    class_names = train_dataset.classes

    total = len(train_dataset)
    train_size = int(config.TRAIN_SPLIT * total)
    val_size = int(config.VAL_SPLIT * total)

    indices = torch.randperm(total).tolist()
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]

    train_set = Subset(train_dataset, train_indices)
    val_set = Subset(val_dataset, val_indices)
    test_set = Subset(val_dataset, test_indices)

    train_loader = DataLoader(train_set, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True)

    return train_loader, val_loader, test_loader, class_names
