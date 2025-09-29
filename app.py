import streamlit as st
import torch
from PIL import Image
import numpy as np
from model import build_model
from gradcam import GradCAM
from torchvision import transforms
import cv2

# -------------------------------
# Device & Model
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model(num_classes=3).to(device)
model.load_state_dict(
    torch.load(r"D:\DP learning\Breast Cancer Detection\outputs\breast_cancer_model.pth", map_location=device)
)
model.eval()

# -------------------------------
# Transform
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# -------------------------------
# Streamlit UI - Header & Styling
# -------------------------------
st.markdown("""
    <h1 style='text-align: center; color: #d32f2f; font-family: Arial Black;'>
    🩺 Breast Cancer Detection
    </h1>
""", unsafe_allow_html=True)

st.markdown("""
    <p style='text-align: center; font-size:16px;'>
    Upload an ultrasound image to classify as <b>Normal / Benign / Malignant</b> with Grad-CAM visualization.
    </p>
""", unsafe_allow_html=True)

st.markdown("---")  # horizontal line

# -------------------------------
# File Uploader
# -------------------------------
uploaded_file = st.file_uploader("Choose an ultrasound image...", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    # Open image
    image = Image.open(uploaded_file).convert("RGB")
    
    # Preprocess for model
    img_tensor = transform(image).unsqueeze(0).to(device)
    
    # Prediction
    with torch.no_grad():
        output = model(img_tensor)
        _, pred = torch.max(output, 1)
        label_map = {0: "Normal", 1: "Benign", 2: "Malignant"}
        label = label_map[pred.item()]
    
    # Color-coded prediction
    color = "green" if label=="Normal" else "orange" if label=="Benign" else "red"
    st.markdown(f"<h2 style='text-align:center; color:{color};'>Prediction: {label}</h2>", unsafe_allow_html=True)
    
    # Grad-CAM
    grad_cam = GradCAM(model, model.layer4[1].conv2)  # last conv layer of ResNet18
    heatmap = grad_cam.generate(img_tensor)
    
    # Overlay heatmap
    orig_np = np.array(image.resize((224,224)))
    heatmap_color = cv2.applyColorMap(np.uint8(255*heatmap), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(orig_np, 0.6, heatmap_color, 0.4, 0)
    
    # -------------------------------
    # Display Images Side-by-Side
    # -------------------------------
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)
    with col2:
        st.image(overlay, caption="Grad-CAM Heatmap", use_container_width=True)
    
    st.markdown("---")
    st.markdown("<p style='text-align:center; font-size:14px;'>🔹 Heatmap shows the regions influencing the model's prediction.</p>", unsafe_allow_html=True)
