import os
import cv2
import torch
import argparse
from torchvision import transforms, models
from torch import nn
from PIL import Image

# ------------------------
# Argument parsing
# ------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--folder", required=True, help="Path to folder containing videos")
parser.add_argument("--frameskip", type=int, default=10, help="Skip frames to speed up inference")
parser.add_argument("--max_frames", type=int, default=300, help="Max frames per video")
parser.add_argument("--model", type=str, default="models/resnet18_faces.pt", help="Path to trained model")
args = parser.parse_args()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS = ["fake", "real"]

# ------------------------
# Load model
# ------------------------
print(f"[INFO] Using device: {DEVICE}")
print(f"[INFO] Loading model: {args.model}")

m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
m.fc = nn.Linear(m.fc.in_features, 2)
state = torch.load(args.model, map_location=DEVICE)
m.load_state_dict(state)
m.to(DEVICE).eval()

# ------------------------
# Preprocessing
# ------------------------
tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ------------------------
# Function to process video
# ------------------------
def infer_video(path):
    cap = cv2.VideoCapture(path)
    frame_count = 0
    probs = []

    while cap.isOpened() and frame_count < args.max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % args.frameskip == 0:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img = tfm(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                p = m(img).softmax(1)[0].tolist()
            probs.append(p)
        frame_count += 1
    cap.release()

    if not probs:
        return None

    avg_probs = torch.tensor(probs).mean(0).tolist()
    pred_class = LABELS[avg_probs.index(max(avg_probs))]
    pred_prob = round(max(avg_probs) * 100, 2)
    return pred_class, pred_prob, dict(zip(LABELS, [round(x*100, 2) for x in avg_probs]))

# ------------------------
# Main loop
# ------------------------
for fname in os.listdir(args.folder):
    if not fname.lower().endswith((".mp4", ".avi", ".mov")):
        continue
    fpath = os.path.join(args.folder, fname)
    res = infer_video(fpath)
    if res is None:
        print(f"[WARN] Could not read video → {fname}")
    else:
        pred_class, pred_prob, details = res
        print(f"[RESULT] {fname} → {pred_class.upper()} | {pred_prob}% | {details}")
