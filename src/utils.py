"""Funções auxiliares: early stopping, métricas e visualização."""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch


class EarlyStopping:
    """Interrompe o treinamento quando a métrica de validação para de melhorar."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
            return False

        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


def compute_metrics(model, data_loader, device, class_names):
    """Calcula accuracy, F1-score e confusion matrix.

    Returns:
        dict com accuracy, f1_macro, report (texto) e confusion_matrix (np.array).
    """
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = (all_preds == all_labels).mean() * 100
    f1 = f1_score(all_labels, all_preds, average="macro") * 100
    report = classification_report(all_labels, all_preds, target_names=class_names, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)

    return {"accuracy": accuracy, "f1_macro": f1, "report": report, "confusion_matrix": cm}


def plot_confusion_matrix(cm, class_names, save_path="confusion_matrix.png"):
    """Salva a confusion matrix como imagem."""
    fig, ax = plt.subplots(figsize=(max(12, len(class_names) * 0.5), max(10, len(class_names) * 0.4)))
    sns.heatmap(cm, annot=len(class_names) <= 20, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de Confusão")
    plt.xticks(rotation=90, fontsize=6)
    plt.yticks(fontsize=6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix salva em: {save_path}")


def plot_training_history(history, save_path="training_history.png"):
    """Salva gráficos de loss e accuracy do treinamento."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["train_loss"], label="Treino")
    ax1.plot(history["val_loss"], label="Validação")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss por Época")
    ax1.legend()

    ax2.plot(history["train_acc"], label="Treino")
    ax2.plot(history["val_acc"], label="Validação")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy por Época")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Histórico de treinamento salvo em: {save_path}")


def save_class_names(class_names, path):
    """Salva a lista de classes em JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)


def load_class_names(path):
    """Carrega a lista de classes de um JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
