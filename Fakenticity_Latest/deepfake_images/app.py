# app.py
import os
import tempfile
import io
import time
from typing import Dict, List
import numpy as np
import pandas as pd
from PIL import Image
import cv2
import torch
from torch import nn
from torchvision import transforms, models
import streamlit as st
import matplotlib.pyplot as plt

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(page_title="Deepfake Detection — Ultra Pro UI", layout="wide")

# ---------------------------
# USER CONFIG
# ---------------------------
MODEL_PATH = r"C:\Fake news detection\deepfake\models\resnet18_faces.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS = ["fake", "real"]

# ---------------------------
# Custom CSS for Ultra Pro Max UI
# ---------------------------
st.markdown("""
    <style>
    body {
        background: linear-gradient(135deg, #0f172a, #1e293b);
        color: #e2e8f0;
        font-family: 'Segoe UI', sans-serif;
    }
    .stButton>button {
        border-radius: 12px;
        background: linear-gradient(90deg, #2563eb, #9333ea);
        color: white;
        font-weight: bold;
        padding: 0.6em 1.2em;
        border: none;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #1d4ed8, #7e22ce);
        transform: scale(1.05);
    }
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 20px;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------
# Preprocessing
# ---------------------------
tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
def pil_to_tensor(pil_img: Image.Image) -> torch.Tensor:
    return tfm(pil_img).unsqueeze(0)

# ---------------------------
# Model Load
# ---------------------------
@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Linear(m.fc.in_features, 2)
    state = torch.load(model_path, map_location=DEVICE)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    m.load_state_dict(state)
    m.to(DEVICE).eval()
    return m

model = load_model(MODEL_PATH)

# ---------------------------
# Face Detection
# ---------------------------
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)
def detect_and_crop_faces_rgb(frame_rgb: np.ndarray, min_size=50) -> List[Image.Image]:
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_size, min_size))
    crops = []
    for (x, y, w, h) in faces:
        x0, y0, x1, y1 = x, y, x+w, y+h
        crop = frame_rgb[y0:y1, x0:x1]
        crops.append(Image.fromarray(crop))
    return crops

# ---------------------------
# Prediction Helper
# ---------------------------
def predict_tensor(model: nn.Module, t: torch.Tensor) -> Dict[str,float]:
    t = t.to(DEVICE)
    with torch.no_grad():
        logits = model(t)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return {LABELS[i]: float(probs[i] * 100.0) for i in range(len(LABELS))}

# ---------------------------
# Grad-CAM
# ---------------------------
class GradCAM:
    def __init__(self, model: nn.Module, target_layer):
        self.model = model
        self.device = next(model.parameters()).device
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.hook_handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out): self.activations = out.detach()
        def backward_hook(module, grad_in, grad_out): self.gradients = grad_out[0].detach()
        self.hook_handles.append(self.target_layer.register_forward_hook(forward_hook))
        self.hook_handles.append(self.target_layer.register_backward_hook(backward_hook))

    def __call__(self, input_tensor: torch.Tensor, class_idx: int = None) -> np.ndarray:
        self.model.zero_grad()
        out = self.model(input_tensor.to(self.device))
        if class_idx is None:
            class_idx = int(out.softmax(1)[0].argmax())
        out[0, class_idx].backward(retain_graph=True)
        grads, acts = self.gradients, self.activations
        weights = grads.mean(dim=(2,3), keepdim=True)
        gcam = (weights * acts).sum(dim=1, keepdim=True)
        gcam = torch.relu(gcam).squeeze().cpu().numpy()
        gcam -= gcam.min()
        gcam /= gcam.max() if gcam.max() > 0 else 1
        return gcam

def make_heatmap_on_image(pil_img: Image.Image, cam_map: np.ndarray) -> Image.Image:
    img = np.array(pil_img.convert("RGB"))
    h, w = img.shape[:2]
    cam_resized = cv2.resize((cam_map * 255).astype("uint8"), (w,h))
    colored = cv2.applyColorMap(cam_resized, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(colored, 0.4, img[..., ::-1], 0.6, 0)[..., ::-1]
    return Image.fromarray(overlay)

# ---------------------------
# Layout
# ---------------------------
st.markdown("<h1 style='text-align:center; color:#38bdf8;'>Deep Fake Detection System</h1>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🖼 Image Analysis", "🎥 Video Analysis", "📊 Reports"])

# ---------------------------
# Tab 1: Image
# ---------------------------
with tab1:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    uploaded_image = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])
    if uploaded_image:
        img = Image.open(uploaded_image).convert("RGB")
        st.image(img, caption="Uploaded Image", use_column_width=True)
        if st.button("Analyze Image"):
            crops = detect_and_crop_faces_rgb(np.array(img))
            if crops:
                t = pil_to_tensor(crops[0])
                probs = predict_tensor(model, t)
                pred_label = max(probs, key=probs.get)
                st.success(f"Prediction: {pred_label.upper()} ({probs[pred_label]:.2f}%)")
                # Chart
                fig, ax = plt.subplots()
                ax.pie(list(probs.values()), labels=list(probs.keys()), autopct='%1.1f%%')
                st.pyplot(fig)
                # GradCAM
                try:
                    gcam = GradCAM(model, model.layer4[-1].conv2)
                    cam_map = gcam(t.to(DEVICE))
                    heat_img = make_heatmap_on_image(crops[0], cam_map)
                    st.image(heat_img, caption="Grad-CAM Heatmap", use_column_width=True)
                except Exception as e:
                    st.warning(f"GradCAM failed: {e}")
            else:
                st.error("No face detected.")
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------
# Tab 2: Video
# ---------------------------
with tab2:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    uploaded_video = st.file_uploader("Upload a Video", type=["mp4","avi","mov","mkv"])
    if uploaded_video:
        st.video(uploaded_video)
        if st.button("Analyze Video"):
            st.info("Video analysis not fully implemented in demo mode.")
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------
# Tab 3: Reports
# ---------------------------
with tab3:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.write("📥 Download Reports (Demo)")
    st.download_button("Download CSV", data="demo", file_name="report.csv")
    st.download_button("Download PDF", data="demo", file_name="report.pdf")
    st.markdown("</div>", unsafe_allow_html=True)
