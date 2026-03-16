"""Script de treinamento do modelo de detecção de doenças em plantas."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from tqdm import tqdm

import config
from src.dataset import load_dataset
from src.model import build_model
from src.utils import (
    EarlyStopping, compute_metrics, plot_confusion_matrix,
    plot_training_history, save_class_names,
)


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Executa uma época de treinamento."""
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="  Treino", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, (correct / total) * 100


def validate(model, loader, criterion, device):
    """Executa validação."""
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="  Valid.", leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, (correct / total) * 100


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    # Carregar dados
    print("Carregando dataset...")
    train_loader, val_loader, test_loader, class_names = load_dataset()
    num_classes = len(class_names)
    print(f"Classes encontradas: {num_classes}")

    # Salvar nomes das classes
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_class_names(class_names, config.MODEL_DIR / "class_names.json")

    # Construir modelo
    model = build_model(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=config.LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    early_stopping = EarlyStopping(patience=config.EARLY_STOPPING_PATIENCE)

    # Treinamento
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")

    print(f"\nIniciando treinamento ({config.NUM_EPOCHS} épocas)...\n")

    for epoch in range(1, config.NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"Época {epoch:02d}/{config.NUM_EPOCHS} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}%")

        # Salvar melhor modelo
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), config.MODEL_PATH)
            print(f"  [OK] Melhor modelo salvo (val_loss={val_loss:.4f})")

        if early_stopping(val_loss):
            print(f"\n[!] Early stopping na epoca {epoch}")
            break

    # Avaliação final no conjunto de teste
    print("\n--- Avaliação no conjunto de teste ---")
    model.load_state_dict(torch.load(config.MODEL_PATH, weights_only=True))
    metrics = compute_metrics(model, test_loader, device, class_names)

    print(f"Accuracy: {metrics['accuracy']:.2f}%")
    print(f"F1-Score (macro): {metrics['f1_macro']:.2f}%")
    print(f"\n{metrics['report']}")

    # Salvar gráficos
    plot_training_history(history, str(config.MODEL_DIR / "training_history.png"))
    plot_confusion_matrix(metrics["confusion_matrix"], class_names, str(config.MODEL_DIR / "confusion_matrix.png"))

    print("\n[OK] Treinamento concluido!")


if __name__ == "__main__":
    main()
