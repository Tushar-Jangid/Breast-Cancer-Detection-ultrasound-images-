Breast Cancer Detection using Deep Learning
A deep learning-based system for classifying breast ultrasound images into three categories: Normal, Benign, and Malignant. This project uses ResNet18 with transfer learning and includes Grad-CAM visualization for model interpretability.

📁 Project Structure
text
Breast-Cancer-Detection/
├── app.py                 # Streamlit web application
├── train.py              # Model training script
├── predict.py            # Batch prediction on folder of images
├── model.py              # Model architecture (ResNet18)
├── dataset.py            # Custom Dataset class
├── gradcam.py            # Grad-CAM implementation
├── make_csv.py           # Dataset preprocessing script
├── outputs/              # Directory for saved models
│   └── breast_cancer_model.pth
└── README.md
🚀 Features
Multi-class Classification: Classifies ultrasound images into Normal, Benign, or Malignant

Model Interpretability: Grad-CAM heatmaps to visualize regions influencing predictions

Web Interface: User-friendly Streamlit app for easy inference

Batch Processing: Script for predicting on multiple images at once

Transfer Learning: Uses pre-trained ResNet18 for better performance

🛠️ Installation
Prerequisites
Python 3.7+

PyTorch

torchvision

Streamlit

OpenCV

PIL

scikit-learn

pandas

Install Dependencies
bash
pip install torch torchvision streamlit opencv-python pillow scikit-learn pandas matplotlib
📊 Dataset
The project uses the BUSI (Breast Ultrasound Images) dataset containing:

Normal cases

Benign tumors

Malignant tumors

Dataset Preparation
Organize dataset in the following structure:

text
Dataset_BUSI_with_GT/
├── benign/
├── malignant/
└── normal/
Generate CSV file:

bash
python make_csv.py
🏋️ Training
Train the Model
bash
python train.py
Training Details:

Model: ResNet18 with pre-trained weights

Epochs: 10

Batch Size: 16

Optimizer: Adam (lr=1e-4)

Loss Function: CrossEntropyLoss

Validation Split: 80/20 with stratification

Expected Output:
text
Unique labels in dataset: [0 1 2]
Epoch 1/10, Loss: 0.XXXX
...
Validation Accuracy: XX.XX%
Model saved to outputs/breast_cancer_model.pth ✅
🔍 Prediction
Single Image Prediction (Web App)
bash
streamlit run app.py
Batch Prediction
bash
python predict.py
Output Format:

text
image_001.png -> Normal
image_002.png -> Benign
image_003.png -> Malignant
🌐 Web Application
Run the Streamlit app:

bash
streamlit run app.py
Features:

Upload ultrasound images (JPG, JPEG, PNG)

Real-time classification

Color-coded predictions (Green: Normal, Orange: Benign, Red: Malignant)

Grad-CAM heatmap visualization

Side-by-side comparison of original and heatmap images

🧠 Model Architecture
Base Model: ResNet18 (pre-trained on ImageNet)

Custom Classifier: Fully connected layer with 3 output units

Input Size: 224×224×3

Output: 3-class probabilities (Normal, Benign, Malignant)

📈 Grad-CAM Visualization
The project includes Grad-CAM implementation to highlight regions that most influence the model's predictions, providing interpretability and building trust in the AI system.

⚙️ Configuration
Key Parameters in Code:
IMG_DIR: Path to dataset directory

MODEL_PATH: Path to saved model weights

num_classes: Set to 3 for this classification task

transform: Image preprocessing (resize, normalize)

🎯 Usage Examples
Clinical Use: Upload ultrasound images via web interface for instant classification

Research: Batch process multiple images for analysis

Model Development: Extend with different architectures or datasets

📝 File Descriptions
app.py: Streamlit web interface with Grad-CAM

train.py: Complete training pipeline with validation

predict.py: Batch prediction script

model.py: ResNet18 model definition

dataset.py: Custom dataset loader with transforms

gradcam.py: Grad-CAM implementation for visualization

make_csv.py: Dataset preprocessing utility

⚠️ Important Notes
Ensure all file paths are correctly set for your environment

The model expects 3-class classification (modify num_classes if different)

Images are automatically resized to 224×224 and normalized

GPU is automatically used if available, falls back to CPU

🔮 Future Enhancements
Integration with DICOM format

Confidence scores for predictions

Multi-model ensemble

Deployment as REST API

Mobile application version
