# Deepfake (Video Route) — Quick Guide

## 0) Install
pip install -r deepfake/requirements_video.txt

## 1) Put videos
deepfake/
  videos/
    real/   *.mp4|*.avi
    fake/   *.mp4|*.avi

## 2) Extract face crops (fast baseline)
python deepfake/extract_faces.py
# writes: deepfake/data_faces/train|val/real|fake

## 3) Train image classifier (ResNet18)
python deepfake/train_resnet.py
# best model: deepfake/models/resnet18_faces.pt

## 4) Validate single image (sanity)
python deepfake/predict_image.py deepfake/data_faces/val/fake/any.jpg

## 5) Predict a whole video (aggregate across frames)
python deepfake/video_predict.py deepfake/videos/fake/your_video.mp4 --frameskip 10 --max_frames 200

## 6) Batch infer a folder of videos
python deepfake/batch_video_infer.py --folder deepfake/videos/fake --frameskip 10 --max_frames 200
# results -> deepfake/video_results.json

Tips:
- Increase --max_frames for higher fidelity; decrease for speed.
- If face detection misses, reduce FRAMESKIP in extractor/predictor and ensure faces are large.
- Upgrade to better detectors (MTCNN/RetinaFace) for higher accuracy if needed.
