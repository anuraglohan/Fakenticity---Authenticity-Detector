import os, cv2, torch, numpy as np, argparse
from torchvision import transforms, models
from torch import nn
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "deepfake/models/resnet18_faces.pt"
LABELS = ["fake","real"]  # index 0=fake, 1=real

def load_model():
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Linear(m.fc.in_features, 2)
    m.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    m.to(DEVICE).eval()
    return m

def get_face(frame, cascade, size=(224,224)):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.3, 3)
    if len(faces)==0: return None
    x,y,w,h = faces[0]
    face = cv2.resize(frame[y:y+h, x:x+w], size)
    return Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))

def predict_video(path, frameskip=10, max_frames=200):
    model = load_model()
    tfm = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])
    cas = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    cap = cv2.VideoCapture(path)
    probs = []
    f = 0
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok or len(probs)>=max_frames: break
            if f % frameskip == 0:
                face = get_face(frame, cas)
                if face is not None:
                    x = tfm(face).unsqueeze(0).to(DEVICE)
                    p = model(x).softmax(1)[0].cpu().numpy()  # [fake, real]
                    probs.append(p)
            f += 1
    cap.release()

    if len(probs)==0:
        return {"video": os.path.basename(path), "label":"unknown", "conf":0.0, "frames":0}

    probs = np.stack(probs)  # Nx2
    mean_p = probs.mean(axis=0)
    pred_idx = int(mean_p.argmax())
    return {
        "video": os.path.basename(path),
        "label": LABELS[pred_idx],
        "conf": float(mean_p[pred_idx]*100),
        "frames": int(len(probs))
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--frameskip", type=int, default=10)
    ap.add_argument("--max_frames", type=int, default=200)
    args = ap.parse_args()
    print(predict_video(args.video, args.frameskip, args.max_frames))
