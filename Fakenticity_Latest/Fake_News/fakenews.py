# ---------------- Console encoding (Windows safe) ----------------
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------- Env knobs: force PyTorch backend ---------------
import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TORCH"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ---------------- Imports ---------------------------------------
import time
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from torch.cuda.amp import autocast, GradScaler

# ---------------- Config (edit paths if needed) ------------------
PATH_FAKE = r"C:\Fake news detection\Fake.csv"
PATH_TRUE = r"C:\Fake news detection\True.csv"

MODEL_NAME = "distilbert-base-uncased"   # lighter & fast; swap to "bert-base-uncased" if you want heavier model
MAX_ROWS  = None       # None = full dataset (~45k). For quick debug set e.g. 2000
MAX_LEN   = 192        # 192 is VRAM-safe on 4GB; try 256 if VRAM allows
BATCH     = 8          # if OOM, reduce to 6 or 4
EPOCHS    = 2          # GPU pe 2 kaafi; baad me 3 bhi kar sakte ho
LR        = 5e-5
VAL_SIZE  = 0.2        # 20% test split
SAVE_DIR  = "models"
SAVE_NAME = "distilbert_full_fake_news.pt"
ACC_STEPS = 1          # >1 to simulate bigger batch (e.g., 2)

# ---------------- Device & AMP setup -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(">>> Using device:", device)
if device.type == "cuda":
    print(">>> GPU:", torch.cuda.get_device_name(0))
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
scaler = GradScaler(enabled=(device.type == "cuda"))

# ---------------- Load data -------------------------------------
t0 = time.time()
fake = pd.read_csv(PATH_FAKE)
true = pd.read_csv(PATH_TRUE)
fake["label"] = 0
true["label"] = 1

df = pd.concat([fake, true]).sample(frac=1, random_state=42).reset_index(drop=True)
if MAX_ROWS is not None:
    df = df.head(MAX_ROWS)

texts = df["text"].fillna("").astype(str).tolist()
labels = df["label"].tolist()
print(f">>> Rows: {len(texts)}  | load time: {time.time()-t0:.1f}s")

# ---------------- Tokenizer & split ------------------------------
tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
X_train, X_val, y_train, y_val = train_test_split(
    texts, labels, test_size=VAL_SIZE, random_state=42, stratify=labels
)

t1 = time.time()
train_enc = tokenizer(X_train, truncation=True, padding=True, max_length=MAX_LEN)
val_enc   = tokenizer(X_val,   truncation=True, padding=True, max_length=MAX_LEN)
print(f">>> Tokenized in {time.time()-t1:.1f}s (max_len={MAX_LEN})")

class NewsDS(Dataset):
    def __init__(self, enc, y):
        self.enc = enc; self.y = y
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.y[i])
        return item

train_ds = NewsDS(train_enc, y_train)
val_ds   = NewsDS(val_enc,   y_val)

# Windows: keep num_workers=0 for stability
train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=0)
val_ld   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=0)

# ---------------- Model & Optimizer ------------------------------
model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)
optim = torch.optim.AdamW(model.parameters(), lr=LR)

# ---------------- Training loop ---------------------------------
print(">>> Training...")
best_acc = -1.0
ttrain = time.time()

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    optim.zero_grad(set_to_none=True)

    for i, batch in enumerate(train_ld):
        if i % 200 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} | Batch {i}/{len(train_ld)}")

        input_ids = batch["input_ids"].to(device)
        attn      = batch["attention_mask"].to(device)
        y         = batch["labels"].to(device)

        with autocast(enabled=(device.type == "cuda")):
            out  = model(input_ids, attention_mask=attn, labels=y)
            loss = out.loss / ACC_STEPS

        total_loss += loss.item() * ACC_STEPS  # track real loss
        scaler.scale(loss).backward()

        if (i + 1) % ACC_STEPS == 0:
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)

    avg_loss = total_loss / max(1, len(train_ld))
    print(f"Epoch {epoch+1} done | avg loss: {avg_loss:.4f}")

    # ---------- quick validation ----------
    model.eval()
    preds, gold = [], []
    with torch.no_grad():
        for batch in val_ld:
            input_ids = batch["input_ids"].to(device)
            attn      = batch["attention_mask"].to(device)
            logits    = model(input_ids, attention_mask=attn).logits
            preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
            gold.extend(batch["labels"].tolist())

    acc = accuracy_score(gold, preds)
    print(f"Epoch {epoch+1} | val accuracy: {acc:.4f}")

    if acc > best_acc:
        best_acc = acc
        os.makedirs(SAVE_DIR, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, SAVE_NAME))
        print(f">>> Saved best so far ({best_acc:.4f}) → {os.path.join(SAVE_DIR, SAVE_NAME)}")

print(f">>> Total train time: {time.time()-ttrain:.1f}s")

# ---------------- Final evaluation & report ----------------------
print(">>> Final evaluation on validation split:")
model.eval()
preds, gold = [], []
with torch.no_grad():
    for batch in val_ld:
        input_ids = batch["input_ids"].to(device)
        attn      = batch["attention_mask"].to(device)
        logits    = model(input_ids, attention_mask=attn).logits
        preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
        gold.extend(batch["labels"].tolist())

acc = accuracy_score(gold, preds)
print("Accuracy:", acc)
print(classification_report(gold, preds, digits=4))
print(f">>> Best weights saved at: {os.path.join(SAVE_DIR, SAVE_NAME)}")

# ---------------- Save tokenizer (one-time) ----------------------
# so you can load it later for inference/dashboard
tokenizer.save_pretrained(os.path.join(SAVE_DIR, "tokenizer_distilbert"))
print(">>> Saved tokenizer to:", os.path.join(SAVE_DIR, "tokenizer_distilbert"))
