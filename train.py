import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import pandas as pd
from dataset import BreastCancerDataset
from model import build_model
import os

# Paths
CSV_FILE = r"D:\DP learning\Breast Cancer Detection\dataset.csv"
IMG_DIR = r"D:\DP learning\Breast Cancer Detection\Dataset_BUSI_with_GT"
SAVE_DIR = "outputs/"
os.makedirs(SAVE_DIR, exist_ok=True)  # Automatically create outputs folder

# Split dataset
df = pd.read_csv(CSV_FILE)
print("Unique labels in dataset:", df['label'].unique())  # Debug

train_df, val_df = train_test_split(
    df, test_size=0.2, stratify=df['label'], random_state=42
)
train_df.to_csv("train.csv", index=False)
val_df.to_csv("val.csv", index=False)

# Datasets
train_dataset = BreastCancerDataset("train.csv", IMG_DIR)
val_dataset = BreastCancerDataset("val.csv", IMG_DIR)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=16, shuffle=False)

# Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model(num_classes=3).to(device)  # 3 classes

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Training
EPOCHS = 10
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        if labels.max() >= outputs.size(1):
            raise ValueError(f"Invalid label {labels.max().item()} for {outputs.size(1)} classes")
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(train_loader):.4f}")

# Validation
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for imgs, labels in val_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
print(f"Validation Accuracy: {100*correct/total:.2f}%")

# Save model
torch.save(model.state_dict(), os.path.join(SAVE_DIR, "breast_cancer_model.pth"))
print("Model saved to outputs/breast_cancer_model.pth ✅")
