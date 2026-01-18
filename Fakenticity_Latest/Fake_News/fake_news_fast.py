# --------- Console encoding fix (Windows safe) ----------
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# --------- Env knobs (disable TF; use PyTorch) ----------
import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TORCH"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ----------------- Imports -----------------
import time
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ---------------- Settings ------------------
# ABSOLUTE PATHS (change if your files are elsewhere)
PATH_FAKE = r"C:\Fake news detection\Fake.csv"
PATH_TRUE = r"C:\Fake news detection\True.csv"

MAX_ROWS = 2000      # quick test; None for full dataset
MAX_LEN  = 128       # shorter = faster (try 256 for better accuracy)
BATCH    = 4         # increase to 8/16 if GPU RAM allows
EPOCHS   = 1         # quick test; try 2-3 later
SAVE_DIR = "models"  # where to save weights
MODEL_NAME = "distilbert-base-uncased"  # fast model
# --------------------------------------------

print(">>> Starting quick test")

# --------------- Device ---------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(">>> Using device:", device)
if device.type == "cuda":
    print(">>> GPU:", torch.cuda.get_device_name(0))
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

# --------------- Load data ------------------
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
print(f">>> Rows used: {len(texts)}  | load time: {time.time()-t0:.1f}s")

# ------- Tokenizer & Model ------------------
tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)

train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts, labels, test_size=0.2, random_state=42
)

t1 = time.time()
train_enc = tokenizer(train_texts, truncation=True, padding=True, max_length=MAX_LEN)
test_enc  = tokenizer(test_texts,  truncation=True, padding=True, max_length=MAX_LEN)
print(f">>> Tokenized in {time.time()-t1:.1f}s")

# ------------- Dataset/Dataloader ----------
class NewsDS(Dataset):
    def __init__(self, enc, y):
        self.enc = enc; self.y = y
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.y[i])
        return item

train_ds = NewsDS(train_enc, train_labels)
test_ds  = NewsDS(test_enc,  test_labels)
train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
test_ld  = DataLoader(test_ds,  batch_size=BATCH, shuffle=False, num_workers=0)

# ---------------- Train --------------------
optim = torch.optim.AdamW(model.parameters(), lr=5e-5)

print(">>> Training...")
tt = time.time()
model.train()
for epoch in range(EPOCHS):
    total = 0.0
    for i, batch in enumerate(train_ld):
        if i % 100 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} | Batch {i}/{len(train_ld)}")
        optim.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        y = batch["labels"].to(device)
        out = model(input_ids, attention_mask=attn, labels=y)
        loss = out.loss
        total += loss.item()
        loss.backward()
        optim.step()
    print(f"Epoch {epoch+1} done | avg loss: {total/len(train_ld):.4f}")
print(f">>> Train time: {time.time()-tt:.1f}s")

# --------------- Evaluate -------------------
print(">>> Evaluation:")
model.eval()
preds, gold = [], []
with torch.no_grad():
    for batch in test_ld:
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        logits = model(input_ids, attention_mask=attn).logits
        preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
        gold.extend(batch["labels"].tolist())

acc = accuracy_score(gold, preds)
print("Accuracy:", acc)
print(classification_report(gold, preds, digits=4))

# --------------- Save -----------------------
os.makedirs(SAVE_DIR, exist_ok=True)
save_path = os.path.join(SAVE_DIR, "distilbert_fake_news.pt")
torch.save(model.state_dict(), save_path)
print(f">>> Saved weights to: {save_path}")
