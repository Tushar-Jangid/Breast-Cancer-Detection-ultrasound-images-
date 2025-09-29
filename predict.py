import torch
from torchvision import transforms
from PIL import Image
import os
from model import build_model

# Paths
MODEL_PATH = r"outputs/breast_cancer_model.pth"
FOLDER_PATH = r"D:\DP learning\Breast Cancer Detection\Dataset_BUSI_with_GT"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model (same num_classes as training!)
model = build_model(num_classes=3).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# Image transform (same as training preprocessing)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Prediction function
def predict(img_path):
    image = Image.open(img_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        _, pred = torch.max(outputs, 1)

    # Map prediction index to label
    label_map = {0: "Normal", 1: "Benign", 2: "Malignant"}
    return label_map[pred.item()]

# Loop through all images in folder
for file_name in os.listdir(FOLDER_PATH):
    if file_name.lower().endswith((".png", ".jpg", ".jpeg")):
        img_path = os.path.join(FOLDER_PATH, file_name)
        try:
            result = predict(img_path)
            print(f"{file_name} -> {result}")
        except Exception as e:
            print(f"Error processing {file_name}: {e}")
