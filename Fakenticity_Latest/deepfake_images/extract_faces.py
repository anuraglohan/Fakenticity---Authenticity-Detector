import os, cv2
from pathlib import Path
from tqdm import tqdm

SRC = "deepfake/videos"        # videos/real, videos/fake
DST = "deepfake/data_faces"    # will write train/val/real|fake
CASCADE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
FRAMESKIP = 10                 # take every Nth frame
SPLIT = 0.8                    # 80% train / 20% val
SIZE = (224,224)

def ensure(p): os.makedirs(p, exist_ok=True)

def write_face(frame, out_dir, stem, idx):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cv2.CascadeClassifier(CASCADE).detectMultiScale(gray, 1.3, 3)
    for (x,y,w,h) in faces[:1]:
        face = cv2.resize(frame[y:y+h, x:x+w], SIZE)
        cv2.imwrite(os.path.join(out_dir, f"{stem}_{idx}.jpg"), face)

def process(cls):
    vids = list(Path(SRC, cls).glob("*.mp4")) + list(Path(SRC, cls).glob("*.avi"))
    cut = int(len(vids)*SPLIT)
    for split, vlist in [("train", vids[:cut]), ("val", vids[cut:])]:
        out = Path(DST, split, cls); ensure(out)
        for v in tqdm(vlist, desc=f"{cls}-{split}"):
            cap = cv2.VideoCapture(str(v)); f=0; idx=0
            while True:
                ok, frame = cap.read()
                if not ok: break
                if f % FRAMESKIP == 0:
                    write_face(frame, str(out), v.stem, idx); idx += 1
                f += 1
            cap.release()

if __name__ == "__main__":
    for c in ["real","fake"]:
        process(c)
    print("Done. Faces at:", DST)
