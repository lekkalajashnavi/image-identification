import streamlit as st
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image

# Device
device = torch.device("cpu")

# Load pretrained model (1000 classes)
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.to(device)
model.eval()

# Get ImageNet class labels
weights = models.ResNet18_Weights.IMAGENET1K_V1
class_names = weights.meta["categories"]

# Image transform (ImageNet standard)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def predict_image(image):
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    return class_names[predicted.item()], confidence.item() * 100

# Streamlit UI
st.title("🌍 Universal Image Identifier")

uploaded_file = st.file_uploader(
    "Upload any image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_column_width=True
    )

    label, confidence = predict_image(image)

    st.success(f"Prediction: **{label}**")
    st.info(f"Confidence: **{confidence:.2f}%**")
