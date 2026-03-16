"""Predição de doença em uma imagem de planta."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import argparse
import torch
from PIL import Image

import config
from src.model import build_model
from src.dataset import get_val_transforms
from src.utils import load_class_names


def predict(image_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class_names = load_class_names(config.MODEL_DIR / "class_names.json")
    model = build_model(len(class_names)).to(device)
    model.load_state_dict(torch.load(config.MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    image = Image.open(image_path).convert("RGB")
    tensor = get_val_transforms()(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)

    class_name = class_names[predicted.item()]
    conf = confidence.item() * 100
    metadata = config.DISEASE_METADATA.get(class_name, config.DEFAULT_METADATA)

    print(f"\n{'='*50}")
    print(f"Imagem: {image_path}")
    print(f"Classe: {class_name}")
    print(f"Confianca: {conf:.1f}%")
    print(f"{'='*50}")
    print(f"Planta:     {metadata['planta']}")
    print(f"Doenca:     {metadata['doenca']}")
    print(f"Patogeno:   {metadata['patogeno']}")
    if metadata["sintomas"]:
        print(f"Sintomas:   {', '.join(metadata['sintomas'])}")
    print(f"Tratamento: {metadata['tratamento']}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predizer doenca em imagem de planta")
    parser.add_argument("image", nargs="+", help="Caminho para a imagem")
    args = parser.parse_args()
    predict(" ".join(args.image))
