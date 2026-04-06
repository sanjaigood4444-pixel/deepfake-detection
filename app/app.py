import sys
import os

# ✅ ADD PATH FIX FIRST (TOP)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import torch
from PIL import Image
import torchvision.transforms as transforms
import cv2
import numpy as np

from models.fusion_model import HybridModel
from preprocessing.fft_transform import compute_fft

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HybridModel().to(device)
model.load_state_dict(torch.load("models/trained/best_model.pth", map_location=device))
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# UI
st.title("🔍 Deepfake Detection System")
st.write("Upload an image to check if it's REAL or FAKE")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", width=300)

    # Convert to OpenCV format
    image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    image_cv = cv2.resize(image_cv, (224, 224))

    # Spatial
    img_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
    img_rgb = transform(Image.fromarray(img_rgb)).unsqueeze(0).to(device)

    # FFT
    fft_img = compute_fft(image_cv)
    fft_img = Image.fromarray(fft_img).convert("RGB")
    fft_img = transform(fft_img).unsqueeze(0).to(device)

    # Prediction
    output = model(img_rgb, fft_img)
    probs = torch.softmax(output, dim=1)

    confidence = probs[0][1].item()
    result = "FAKE" if confidence > 0.5 else "REAL"

    st.subheader(f"Prediction: {result}")
    st.write(f"Confidence: {confidence*100:.2f}%")
    st.write(f"Authenticity Score: {(1-confidence):.2f}")