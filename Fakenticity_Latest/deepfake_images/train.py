# train.py
import os
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm

def get_data_loaders(data_dir, batch_size, workers):
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    train_ds = datasets.ImageFolder(os.path.join(data_dir,"train"), transform=transform)
    val_ds   = datasets.ImageFolder(os.path.join(data_dir,"val"), transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    return train_loader, val_loader, train_ds.classes

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for imgs, labels in tqdm(loader, desc="Train", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(out,1)
        correct += (preds==labels).sum().item()
        total += labels.size(0)
    return running_loss/len(loader), correct/total

def eval_model(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            running_loss += loss.item()
            _, preds = torch.max(out,1)
            correct += (preds==labels).sum().item()
            total += labels.size(0)
    return running_loss/len(loader), correct/total

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="deepfake/data_faces")
    parser.add_argument("--out_model", default="deepfake/models/resnet18_faces.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--bs", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)  # Windows safe
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    Path("deepfake/models").mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, classes = get_data_loaders(args.data_root, args.bs, args.workers)
    print("Classes:", classes)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0
    for epoch in range(1, args.epochs+1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = eval_model(model, val_loader, criterion, device)
        dt = time.time()-t0
        print(f"Epoch {epoch}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
              f"Time: {dt:.1f}s")

        # save best
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), args.out_model)
            print(">> Saved best model:", args.out_model)

    print("Training done. Best Val Acc:", best_acc)

if __name__ == "__main__":
    main()
