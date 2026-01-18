# train_resnet.py
"""
Usage example:
    python train_resnet.py --data_dir deepfake/data_faces --save deepfake/models/resnet18_faces.pt --epochs 5 --batch 32 --lr 1e-3 --workers 4
"""

import os
import argparse
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

try:
    # PyTorch >= 2.0 style amp
    from torch.amp import autocast, GradScaler
    AMP_KW = dict(device_type="cuda")
except Exception:
    # fallback
    from torch.cuda.amp import autocast, GradScaler
    AMP_KW = dict()

def parse_args():
    p = argparse.ArgumentParser(description="Train ResNet18 on face images")
    p.add_argument("--data_dir", type=str, default="deepfake/data_faces", help="root data dir (has train/ val/ subfolders)")
    p.add_argument("--save", type=str, default="deepfake/models/resnet18_faces.pt", help="where to save best model (.pt)")
    p.add_argument("--batch", type=int, default=32, help="batch size")
    p.add_argument("--epochs", type=int, default=5, help="number of epochs")
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    p.add_argument("--workers", type=int, default=0, help="dataloader num_workers")
    p.add_argument("--seed", type=int, default=42, help="random seed")
    return p.parse_args()

def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    DATA_DIR = args.data_dir
    SAVE = args.save
    BATCH = args.batch
    EPOCHS = args.epochs
    LR = args.lr
    NUM_WORKERS = args.workers

    # transforms
    tfm_tr = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.1,0.1,0.1,0.05),
        transforms.ToTensor(),
    ])
    tfm_va = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
    ])

    train_path = os.path.join(DATA_DIR, "train")
    val_path   = os.path.join(DATA_DIR, "val")

    # datasets / loaders
    train_ds = datasets.ImageFolder(train_path, transform=tfm_tr)
    val_ds   = datasets.ImageFolder(val_path, transform=tfm_va)
    train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=True)
    val_ld   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    # model
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(DEVICE)

    opt  = optim.Adam(model.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()
    scaler = GradScaler(enabled=(DEVICE.type=="cuda"))

    print(f"Device: {DEVICE} | train: {len(train_ds)} val: {len(val_ds)}")
    best = 0.0

    for ep in range(1, EPOCHS+1):
        model.train()
        total_loss = 0.0
        batches = 0
        for i,(x,y) in enumerate(train_ld):
            x,y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=(DEVICE.type=="cuda"), **AMP_KW):
                logits = model(x)
                loss = crit(logits, y)
            total_loss += loss.item()
            batches += 1
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if i % 200 == 0:
                print(f"Epoch {ep}/{EPOCHS} | batch {i}/{len(train_ld)} | curr_loss {loss.item():.4f}")
        avg_train_loss = total_loss / max(1, batches)
        print(f"Epoch {ep}/{EPOCHS} | Train Loss: {avg_train_loss:.4f}")

        # validation
        model.eval()
        cor = 0
        n = 0
        with torch.no_grad():
            for x,y in val_ld:
                x,y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                pred = model(x).argmax(1)
                cor += (pred==y).sum().item()
                n += y.size(0)
        acc = cor / max(1,n)
        print(f"Epoch {ep}/{EPOCHS} | Val Acc: {acc:.4f}")

        # save best
        if acc > best:
            best = acc
            try:
                os.makedirs(os.path.dirname(SAVE) or ".", exist_ok=True)
                # save only state_dict (safer & portable)
                torch.save(model.state_dict(), SAVE)
                # avoid special/unprintable characters to prevent encoding errors on Windows consoles
                print("Saved best ->", SAVE)
            except Exception as e:
                print("ERROR saving model:", e)

    print("Training finished. Best Val Acc:", best)

if __name__ == "__main__":
    main()
