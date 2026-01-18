#!/usr/bin/env python3
# predict.py
# Usage:
#   python predict.py <image_path> [--model "<path/to/resnet18_faces.pt>"]
#
# Example:
#   python predict.py "C:\Fake news detection\deepfake\data_faces\val\fake\id9_id3_0005_4.jpg" \
#       --model "C:\Fake news detection\deepfake\models\resnet18_faces.pt"

import argparse
import os
import sys
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms, models
from torch import nn

LABELS = ["fake", "real"]

def load_state_safe(path, map_location):
    """
    Try to load model safely. Newer torch versions support weights_only argument;
    if not available, fall back to basic torch.load.
    """
    try:
        # try new API (may not exist in older torch)
        state = torch.load(path, map_location=map_location, weights_only=True)
        return state
    except TypeError:
        # older torch: weights_only not supported
        return torch.load(path, map_location=map_location)
    except Exception as e:
        raise

def build_model(device):
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Linear(m.fc.in_features, 2)
    m.to(device)
    return m

def main():
    p = argparse.ArgumentParser(description="Predict single image (deepfake detection).")
    p.add_argument("image", type=str, help="Path to image file to test.")
    p.add_argument("--model", type=str, default="deepfake/models/resnet18_faces.pt",
                   help="Path to model .pt file (state_dict).")
    args = p.parse_args()

    img_path = args.image
    model_path = args.model

    # Basic validations
    if not os.path.isfile(img_path):
        print(f"[ERROR] image not found → {img_path}")
        sys.exit(2)
    if not os.path.isfile(model_path):
        print(f"[ERROR] model not found → {model_path}")
        sys.exit(3)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Loading model: {model_path}")

    # Build model architecture and load weights
    model = build_model(device)
    try:
        state = load_state_safe(model_path, map_location=device)
        # If user saved only state_dict, this will work; if entire checkpoint saved, try to get state_dict field.
        if isinstance(state, dict) and "state_dict" in state:
            sd = state["state_dict"]
        else:
            sd = state
        # If saved with module prefix, try to clean keys (common issue when saving DataParallel)
        # But attempt direct load first.
        try:
            model.load_state_dict(sd)
        except RuntimeError:
            # try removing "module." prefix
            new_sd = {}
            for k,v in sd.items():
                new_k = k.replace("module.", "") if k.startswith("module.") else k
                new_sd[new_k] = v
            model.load_state_dict(new_sd)
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        sys.exit(4)

    model.eval()
    model.to(device)

    # Preprocess
    tfm = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
    ])

    # Load image
    try:
        img = Image.open(img_path).convert("RGB")
    except UnidentifiedImageError:
        print(f"[ERROR] Cannot identify image file: {img_path}")
        sys.exit(5)
    except Exception as e:
        print(f"[ERROR] Failed to open image: {e}")
        sys.exit(6)

    x = tfm(img).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        logits = model(x)
        probs = logits.softmax(dim=1)[0].cpu().tolist()

    # Get highest class and probability
    top_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    pred_class = LABELS[top_idx]
    pred_prob = round(probs[top_idx] * 100, 2)

    print(f"Prediction: {pred_class.upper()} | Confidence: {pred_prob}%")
    # also print full probs
    print(f"Details: {dict(zip(LABELS, [round(p*100,2) for p in probs]))}")

if __name__ == "__main__":
    main()
